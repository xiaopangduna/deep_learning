# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   图像分类的验证可视化、增强落盘、测试评估和预测落盘。
"""

from __future__ import annotations

import logging
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torchvision.utils import make_grid

from .common import (
    SaveDirCallback,
    add_image_to_loggers,
    finite_batch_count,
    is_rank_zero,
    skip_rank_or_sanity,
)
from ..dataset.image_classifier import ImageClassifierDataset
from ..utils.detection_csv import (
    score_map_by_detection_id,
    write_expanded_csvs_by_detection_id,
)
from ..utils.image import convert_img_from_numpy_to_tensor_uint8
from ..utils.io import format_optional_float, path_component, unique_jpg_path
from ..utils.plot import ensure_agg_backend, rgb_from_matplotlib_figure


logger = logging.getLogger(__name__)

_CLASS_PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")


class LogImageClassifierValVisualizationCallback(pl.Callback):
    """把验证集分类样本写入 TensorBoard。

    每个 epoch 抽一个验证 batch，再从中抽 ``max_images`` 张。只有全局
    rank 0 写入。sanity check 不记录。没有支持 ``add_image`` 的 logger 时跳过。

    Methods:
        on_validation_epoch_start: 为本 epoch 的验证抽取一个 batch。
        on_validation_batch_end: 抽中的验证 batch 写入 TensorBoard。

    Attributes:
        max_images: 每个 batch 最多画的张数。
        nrow: 网格每行的张数。

    Note:
        依赖 validation step 返回的 ``metric_preds`` 和 ``net_out``，以及
        collate 后的 ``net_in: tuple[dict]``。TensorBoard tag 是
        ``val/sample_classifications``。
    """

    def __init__(
        self,
        max_images: int = 4,
        nrow: int = 2,
    ) -> None:
        """记下抽样张数和网格列数。

        Args:
            max_images: 每个 batch 最多画的张数。
            nrow: 网格每行的张数。

        Raises:
            ValueError: ``max_images`` 不是正数。
            ValueError: ``nrow`` 不是正数。
        """
        super().__init__()
        if max_images <= 0:
            raise ValueError(f"max_images 须为正数，收到 {max_images}")
        if nrow <= 0:
            raise ValueError(f"nrow 须为正数，收到 {nrow}")
        self.max_images = int(max_images)
        self.nrow = int(nrow)
        self._rng = random.Random()
        self.val_batch_idx: int | None = None

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """为本 epoch 的验证抽取一个 batch。sanity check 不抽。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if getattr(trainer, "sanity_checking", False):
            self.val_batch_idx = None
            return
        count = finite_batch_count(getattr(trainer, "num_val_batches", None))
        self.val_batch_idx = None if count is None else self._rng.randrange(count)

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """抽中的验证 batch 写入 TensorBoard。只处理第一个 dataloader。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。
            dataloader_idx: 当前 dataloader 的下标。
        """
        if dataloader_idx != 0:
            return
        self._try_log_batch(trainer, pl_module, outputs, batch, batch_idx)

    def _try_log_batch(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """rank 0 且为本 epoch 抽中的验证批次时，把分类样本写入 TensorBoard。"""
        if skip_rank_or_sanity(trainer):
            return
        if self.val_batch_idx is None or batch_idx != self.val_batch_idx:
            return
        if outputs is None or not isinstance(outputs, dict):
            return
        datamodule = trainer.datamodule
        if datamodule is None:
            return
        dataset = getattr(datamodule, "val_dataset", None)
        if dataset is None:
            return
        try:
            self._log_sample_classifications_tensorboard(
                trainer, pl_module, batch, outputs, dataset
            )
        except Exception as exc:
            logger.warning(
                "failed to log val classification visualization at step %s, %s",
                pl_module.global_step,
                exc,
            )

    def _log_sample_classifications_tensorboard(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        outputs: dict[str, Any],
        dataset: ImageClassifierDataset,
    ) -> None:
        """绘制抽中的验证样本，并写入 TensorBoard。"""
        metric_preds = outputs.get("metric_preds")
        net_out = outputs.get("net_out")
        if metric_preds is None or net_out is None:
            return

        net_in, _ = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]
        count = min(len(net_in), len(pred_ids), len(net_out["class_id"]))
        take = min(self.max_images, count)
        indices = self._rng.sample(range(count), take) if take > 0 else []
        if not indices:
            return

        panels: list[torch.Tensor] = []
        for index in indices:
            class_id_pred = int(pred_ids[index].item())
            img_np = _draw_classification_sample(
                dataset,
                net_in[index],
                class_name=net_out["class_name"][index],
                class_id=net_out["class_id"][index],
                class_name_pred=dataset.class_name_for_id(class_id_pred),
                class_id_pred=class_id_pred,
                class_id_conf=pred_conf[index].item(),
            )
            panels.append(convert_img_from_numpy_to_tensor_uint8(img_np))

        add_image_to_loggers(
            trainer,
            pl_module,
            "val/sample_classifications",
            make_grid(panels, nrow=self.nrow),
        )


class SaveImageClassifierAugmentDumpCallback(SaveDirCallback):
    """在 ``fit`` 开始时保存训练集增强图和标签。

    固定抽若干训练样本，每张按 ``transform_train`` 重复增强多次。
    只写图和真值，不跑模型。写完后恢复随机状态，避免改变后续训练增强。
    ``save_dir`` 为 ``None`` 时使用 ``trainer.log_dir``。

    Methods:
        on_fit_start: 保存增强图和 ``augment_labels.csv``。

    Attributes:
        max_samples: 最多抽取的训练样本数。
        repeats: 每个样本重复增强的次数。

    Note:
        输出目录是 ``save_dir/augment``。文件名带样本下标和重复序号。
    """

    def __init__(
        self,
        save_dir: str | None = None,
        max_samples: int = 8,
        repeats: int = 8,
        seed: int = 0,
    ) -> None:
        """记下输出目录、抽样数量、重复次数和种子。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
            max_samples: 最多抽取的训练样本数。
            repeats: 每个样本重复增强的次数。
            seed: 抽样和增强的种子。

        Raises:
            ValueError: ``max_samples`` 不是正数。
            ValueError: ``repeats`` 不是正数。
        """
        super().__init__(save_dir)
        if max_samples <= 0:
            raise ValueError(f"max_samples 须为正数，收到 {max_samples}")
        if repeats <= 0:
            raise ValueError(f"repeats 须为正数，收到 {repeats}")
        self.max_samples = int(max_samples)
        self.repeats = int(repeats)
        self._seed = int(seed)

    def on_fit_start(self, trainer, pl_module) -> None:
        """保存增强图和标签。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer):
            return
        dataset = getattr(getattr(trainer, "datamodule", None), "train_dataset", None)
        directory = self._prepare_subdir(trainer, "augment")
        if dataset is None or len(dataset) == 0:
            logger.warning("训练集不可用，跳过增强落盘")
            return
        if directory is None:
            logger.warning("输出目录不可用，跳过增强落盘")
            return
        try:
            rows = self._dump_dataset(dataset, directory)
        except Exception as exc:
            logger.warning("增强落盘失败，%s", exc)
            return
        _write_rows_csv(directory / "augment_labels.csv", rows, "增强样本已保存到: %s")

    def _dump_dataset(self, dataset, directory: Path) -> list[dict[str, Any]]:
        """抽出训练样本并重复增强，返回标签行。"""
        indices = _sample_indices(len(dataset), self.max_samples, self._seed)
        rows: list[dict[str, Any]] = []
        with _preserve_rng():
            _seed_rng(self._seed)
            for sample_index in indices:
                rows.extend(self._dump_sample(dataset, directory, sample_index))
        return rows

    def _dump_sample(self, dataset, directory: Path, sample_index: int) -> list[dict[str, Any]]:
        """把一个训练样本重复增强并落盘。"""
        rows: list[dict[str, Any]] = []
        for repeat in range(self.repeats):
            net_in, net_out = dataset[sample_index]
            class_id = net_out.get("class_id")
            class_name = net_out.get("class_name")
            img_np = _draw_classification_sample(
                dataset,
                net_in,
                class_name=class_name,
                class_id=class_id,
            )
            stem = f"{sample_index:04d}_r{repeat:02d}_{Path(net_in['img_path']).stem}"
            save_path = unique_jpg_path(directory, stem)
            cv2.imwrite(str(save_path), img_np)
            rows.append(
                {
                    "sample_index": sample_index,
                    "repeat": repeat,
                    "img_path": str(net_in["img_path"]),
                    "class_id": class_id,
                    "class_name": class_name,
                    "save_path": str(save_path),
                }
            )
        return rows


def error_pair_dirname(class_name: str, class_name_pred: str) -> str:
    """返回错分目录名 ``{真值类名}__{预测类名}``。

    Args:
        class_name: 真值类名。
        class_name_pred: 预测类名。

    Returns:
        去掉路径分隔符后的目录名。
    """
    return f"{path_component(class_name)}__{path_component(class_name_pred)}"


def error_pair_bgr(class_id: int, class_id_pred: int) -> tuple[int, int, int]:
    """同一 ``(真值 id, 预测 id)`` 始终得到同一 BGR 边框色。

    Args:
        class_id: 真值类别编号。
        class_id_pred: 预测类别编号。

    Returns:
        三个 0 到 255 的 BGR 分量。
    """
    hue = int((int(class_id) * 47 + int(class_id_pred) * 97) * 17) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_error_pair_border(
    img: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 4,
) -> np.ndarray:
    """在图的四周画错分边框。

    Args:
        img: 要画边框的 BGR 图。会原地修改。
        color: 边框的 BGR 颜色。
        thickness: 边框宽度。过宽时收到图的一半以内。

    Returns:
        画好边框的同一张图。
    """
    height, width = img.shape[:2]
    thickness = max(1, min(int(thickness), max(1, height // 2), max(1, width // 2)))
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), color, thickness)
    return img


def class_names_for_ids(
    mapping: dict[int, str],
    target_ids: list[int],
    pred_ids: list[int],
) -> list[str]:
    """按最大类别编号补齐类名表。

    Args:
        mapping: 类别编号到类名。
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。

    Returns:
        从 0 到最大编号的类名。映射里没有的编号用编号本身。
    """
    ids = [int(item) for item in [*target_ids, *pred_ids, *mapping.keys()]]
    if not ids:
        return []
    count = max(ids) + 1
    return [str(mapping.get(index, index)) for index in range(count)]


def confusion_counts(
    target_ids: list[int],
    pred_ids: list[int],
    num_classes: int,
) -> np.ndarray:
    """返回行是真值、列是预测的样本数矩阵。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        num_classes: 类别数。

    Returns:
        形状为 ``(num_classes, num_classes)`` 的整数矩阵。
    """
    from torchmetrics.classification import MulticlassConfusionMatrix

    return (
        MulticlassConfusionMatrix(num_classes=num_classes)(
            torch.tensor(pred_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )
        .detach()
        .cpu()
        .to(torch.int64)
        .numpy()
    )


def _rate(numerator: int, denominator: int) -> float | None:
    """分母为正时返回比率，否则返回空。"""
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _f1(precision: float | None, recall: float | None) -> float | None:
    """由精确率和召回率计算 F1，任一项为空时返回空。"""
    if precision is None or recall is None:
        return None
    total = precision + recall
    if total <= 0:
        return 0.0
    return 2.0 * precision * recall / total


def _round_rate(value: float | None) -> float | None:
    """把有限比率留到小数点后四位，空值和非有限值返回空。"""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), 4)


def _macro_mean(values: list[float | None]) -> float | None:
    """对有限比率做宏平均，没有有限值时返回空。"""
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return None
    return round(float(np.mean(finite)), 4)


def classification_tables(
    target_ids: list[int],
    pred_ids: list[int],
    class_names: list[str],
    counts: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算逐类精确率、召回率、F1，以及全体准确率和宏平均。

    某类分母为 0 时该项留空，并且不进入宏平均。``support`` 是该类真值数，
    ``predicted`` 是预测成该类的样本数。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        class_names: 与类别编号对齐的类名。
        counts: 已经算好的混淆矩阵。为空时现算。

    Returns:
        逐类表和一行汇总表。
    """
    if counts is None:
        counts = confusion_counts(target_ids, pred_ids, len(class_names))
    rows: list[dict[str, Any]] = []
    precisions: list[float | None] = []
    recalls: list[float | None] = []
    f1_scores: list[float | None] = []
    for index, name in enumerate(class_names):
        support = int(counts[index].sum())
        predicted = int(counts[:, index].sum())
        true_positive = int(counts[index, index])
        precision = _rate(true_positive, predicted)
        recall = _rate(true_positive, support)
        f1 = _f1(precision, recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        rows.append(
            {
                "class_id": index,
                "class_name": name,
                "precision": _round_rate(precision),
                "recall": _round_rate(recall),
                "f1": _round_rate(f1),
                "support": support,
                "predicted": predicted,
            }
        )
    total = len(target_ids)
    correct = int(np.trace(counts))
    summary = pd.DataFrame(
        [
            {
                "accuracy": None if total <= 0 else round(correct / total, 4),
                "macro_precision": _macro_mean(precisions),
                "macro_recall": _macro_mean(recalls),
                "macro_f1": _macro_mean(f1_scores),
                "count": total,
            }
        ]
    )
    return pd.DataFrame(rows), summary


def render_confusion_matrix_rgb(
    counts: np.ndarray,
    class_names: list[str],
) -> np.ndarray:
    """把混淆矩阵画成 RGB 图。行是真值，列是预测。

    Args:
        counts: 行是真值、列是预测的样本数矩阵。
        class_names: 坐标轴上的类名。

    Returns:
        HWC 排列的 RGB uint8 图。
    """
    ensure_agg_backend()
    import matplotlib.pyplot as plt
    import seaborn as sns

    num_classes = len(class_names)
    fig, ax = plt.subplots(
        figsize=(max(6.0, 0.9 * num_classes + 2), max(5.0, 0.9 * num_classes + 2))
    )
    sns.heatmap(
        counts,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    return rgb_from_matplotlib_figure(fig)


def write_confusion_matrix_png(
    target_ids: list[int],
    pred_ids: list[int],
    class_names: list[str],
    path: Path,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """把混淆矩阵写成 PNG。行是真值，列是预测。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        class_names: 坐标轴上的类名。
        path: 输出文件路径。
        counts: 已经算好的混淆矩阵。为空时现算。

    Returns:
        写入文件的 RGB 图。
    """
    if counts is None:
        counts = confusion_counts(target_ids, pred_ids, len(class_names))
    image_rgb = render_confusion_matrix_rgb(counts, class_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return image_rgb


def _draw_classification_sample(
    dataset: ImageClassifierDataset,
    sample: dict[str, Any],
    *,
    class_name: str | None = None,
    class_id: int | None = None,
    class_name_pred: str | None = None,
    class_id_pred: int | None = None,
    class_id_conf: float | None = None,
) -> np.ndarray:
    """把一个分类样本还原成图，并写下真值或预测标签。"""
    img_np = dataset.convert_img_from_tensor_to_numpy(sample["img_tv_transformed"])
    return dataset.draw_target_and_predict_label_on_numpy(
        img_np,
        class_name=class_name,
        class_id=class_id,
        class_name_pred=class_name_pred,
        class_id_pred=class_id_pred,
        class_id_conf=class_id_conf,
    )


def _write_rows_csv(path: Path, rows: list[dict[str, Any]], message: str) -> None:
    """把结果行写成 CSV，并记下保存路径。"""
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info(message, path)


def _sample_indices(count: int, max_samples: int, seed: int) -> list[int]:
    """用独立随机源从训练集里无放回抽取样本下标。"""
    take = min(int(max_samples), int(count))
    if take <= 0:
        return []
    return random.Random(int(seed)).sample(range(int(count)), take)


def _seed_rng(seed: int) -> None:
    """把增强落盘用到的随机源设成同一个种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def _preserve_rng():
    """保存并在结束后恢复 Python、NumPy 和 Torch 的随机状态。"""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class SaveImageClassifierTestEvaluationCallback(SaveDirCallback):
    """测试时写错分图、混淆矩阵、逐类指标和框级分类预测表。

    ``save_dir`` 为 ``None`` 时使用 ``trainer.log_dir``。错分图按
    ``{真值}__{预测}`` 分目录，并带按类别对固定的边框色。逐图 CSV 和
    指标表覆盖全部测试样本。

    Methods:
        on_test_epoch_start: 清空本轮累计的预测和落盘计数。
        on_test_batch_end: 累计真值和预测，并按配置保存样本图。
        on_test_end: 写混淆矩阵、指标表、逐图 CSV 和框级预测表。

    Attributes:
        test_only_save_mistake: 为真时只保存预测错误的样本图。
        max_per_pair: 每个真值-预测目录最多保存的图片数。为空时不限制。
        save_dir_test: 测试图片目录。尚未准备时为 ``None``。
        csv_table_test: 逐图测试结果。

    Note:
        框级测试表带 ``detection_id`` 时，另按原表复制一份，追加
        ``pred_class_id``、``pred_class_name``、``pred_confidence``。
        没跑到的框这三列留空。原表不改。整图分类没有 ``detection_id``，
        不写这份表。
    """

    def __init__(
        self,
        save_dir: str | None = None,
        test_only_save_mistake: bool = True,
        max_per_pair: int | None = None,
    ):
        """记下输出目录和错分图的保存范围。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
            test_only_save_mistake: 测试时是否只保存预测错误的样本图。
            max_per_pair: 每个真值-预测目录最多保存的图片数。为 ``None`` 时不限制。

        Raises:
            ValueError: ``max_per_pair`` 为负数。
        """
        super().__init__(save_dir)
        if max_per_pair is not None and int(max_per_pair) < 0:
            raise ValueError(f"max_per_pair 不能为负，收到 {max_per_pair}")
        self.test_only_save_mistake = test_only_save_mistake
        self.max_per_pair = None if max_per_pair is None else int(max_per_pair)
        self.save_dir_test: Path | None = None
        self.csv_table_test: list[dict[str, Any]] = []
        self._class_score_rows: list[tuple[str, str, str]] = []
        self._test_target_ids: list[int] = []
        self._test_pred_ids: list[int] = []
        self._saved_pairs: dict[tuple[str, str], int] = {}

    def on_test_epoch_start(self, trainer, pl_module):
        """清空本轮累计的预测、结果表和落盘计数。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self.csv_table_test = []
        self._test_target_ids = []
        self._test_pred_ids = []
        self._saved_pairs = {}
        self._class_score_rows = []
        return super().on_test_epoch_start(trainer, pl_module)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """累计本 batch 的真值和预测，并按配置保存样本图。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只有 0 号写入框级预测行。
        """
        if not is_rank_zero(trainer) or outputs is None or not self._prepare_output_dirs(trainer):
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ImageClassifierDataset = trainer.test_dataloaders.dataset
        net_in, net_out = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]
        for index in range(len(net_in)):
            self._record_test_sample(
                dataset,
                net_in[index],
                net_out,
                pred_ids,
                pred_conf,
                index,
                dataloader_idx,
            )

    def on_test_end(self, trainer, pl_module):
        """写混淆矩阵、逐类指标、逐图 CSV 和框级预测表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        if not is_rank_zero(trainer):
            return
        if self._test_target_ids and self._prepare_output_dirs(trainer):
            self._write_test_metrics(trainer, pl_module)
        if self.csv_table_test and self.save_dir is not None:
            _write_rows_csv(
                self.save_dir / "test_results.csv",
                self.csv_table_test,
                "预测结果已保存到: %s",
            )
        if self._prepare_output_dirs(trainer) and self._class_score_rows:
            dataset = getattr(getattr(trainer, "test_dataloaders", None), "dataset", None)
            _write_expanded_class_prediction_csvs(self.save_dir, dataset, self._class_score_rows)

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备测试图片目录，没有输出根目录时返回假。"""
        path = self._prepare_subdir(trainer, "test")
        if path is None:
            return False
        self.save_dir_test = path
        return True

    def _record_test_sample(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        net_out: dict[str, Any],
        pred_ids: torch.Tensor,
        pred_conf: torch.Tensor,
        index: int,
        dataloader_idx: int,
    ) -> None:
        """记录一个测试样本的预测，并按配置保存画好标签的图。"""
        img_path = Path(sample["img_path"])
        class_id = int(net_out["class_id"][index].item())
        class_name = net_out["class_name"][index]
        class_id_pred = int(pred_ids[index].item())
        class_name_pred = dataset.class_name_for_id(class_id_pred)
        confidence_pred = pred_conf[index].item()
        is_correct = class_id == class_id_pred
        self._test_target_ids.append(class_id)
        self._test_pred_ids.append(class_id_pred)

        img_np = _draw_classification_sample(
            dataset,
            sample,
            class_name=class_name,
            class_id=class_id,
            class_name_pred=class_name_pred,
            class_id_pred=class_id_pred,
            class_id_conf=confidence_pred,
        )
        if not is_correct:
            img_np = draw_error_pair_border(img_np, error_pair_bgr(class_id, class_id_pred))

        save_path = self._maybe_save_test_image(
            img_path, img_np, class_name, class_name_pred, is_correct
        )
        self._append_test_row(
            img_path,
            class_id,
            class_name,
            class_id_pred,
            class_name_pred,
            confidence_pred,
            save_path,
            dataloader_idx,
        )

    def _maybe_save_test_image(
        self,
        img_path: Path,
        img_np: np.ndarray,
        class_name: str,
        class_name_pred: str,
        is_correct: bool,
    ) -> str:
        """按错分开关和每对上限保存一张测试图，未保存时返回空字符串。"""
        pair_key = (class_name, class_name_pred)
        saved = self._saved_pairs.get(pair_key, 0)
        under_cap = self.max_per_pair is None or saved < self.max_per_pair
        if (self.test_only_save_mistake and is_correct) or not under_cap:
            return ""
        pair_dir = self.save_dir_test / error_pair_dirname(class_name, class_name_pred)
        save_path = str(unique_jpg_path(pair_dir, img_path.stem))
        cv2.imwrite(save_path, img_np)
        self._saved_pairs[pair_key] = saved + 1
        return save_path

    def _append_test_row(
        self,
        img_path: Path,
        class_id: int,
        class_name: str,
        class_id_pred: int,
        class_name_pred: str,
        confidence_pred: float,
        save_path: str,
        dataloader_idx: int,
    ) -> None:
        """追加一行逐图测试结果，并在 0 号 dataloader 上记下扩表预测。"""
        self.csv_table_test.append(
            {
                "img_path": str(img_path),
                "class_id": class_id,
                "class_id_pred": class_id_pred,
                "class_name_pred": class_name_pred,
                "class_name": class_name,
                "confidence_pred": confidence_pred,
                "save_path": save_path,
            }
        )
        if dataloader_idx == 0:
            self._class_score_rows.append(
                (
                    str(class_id_pred),
                    str(class_name_pred),
                    format_optional_float(confidence_pred),
                )
            )

    def _write_test_metrics(self, trainer, pl_module) -> None:
        """写混淆矩阵、逐类指标和测试汇总，并把矩阵送到 TensorBoard。"""
        dataset: ImageClassifierDataset = trainer.test_dataloaders.dataset
        class_names = class_names_for_ids(
            dataset.map_class_id_to_class_name,
            self._test_target_ids,
            self._test_pred_ids,
        )
        counts = confusion_counts(
            self._test_target_ids, self._test_pred_ids, len(class_names)
        )
        matrix_path = self.save_dir / "confusion_matrix.png"
        image_rgb = write_confusion_matrix_png(
            self._test_target_ids,
            self._test_pred_ids,
            class_names,
            matrix_path,
            counts=counts,
        )
        add_image_to_loggers(trainer, pl_module, "test/confusion_matrix", image_rgb)
        detail, summary = classification_tables(
            self._test_target_ids,
            self._test_pred_ids,
            class_names,
            counts=counts,
        )
        detail_path = self.save_dir / "per_class_metrics.csv"
        summary_path = self.save_dir / "test_metric_summary.csv"
        detail.to_csv(detail_path, index=False)
        summary.to_csv(summary_path, index=False)
        logger.info("混淆矩阵已保存到: %s", matrix_path)
        logger.info("逐类指标已保存到: %s", detail_path)
        logger.info("测试汇总已保存到: %s", summary_path)
        logger.info("测试图片已保存到: %s", self.save_dir_test)


class SaveImageClassifierPredictVisualizationCallback(SaveDirCallback):
    """预测时写图片和 ``prediction_results.csv``。

    预测没有真值，只画预测标签。``save_dir`` 为 ``None`` 时使用
    ``trainer.log_dir``。不进 TensorBoard。

    Methods:
        on_predict_epoch_start: 清空本轮预测表。
        on_predict_batch_end: 保存本 batch 的预测图并记下结果。
        on_predict_end: 写出 ``prediction_results.csv``。

    Attributes:
        save_dir_pred: 预测图片目录。尚未准备时为 ``None``。
        csv_table_pred: 逐图预测结果。
    """

    def __init__(self, save_dir: str | None = None) -> None:
        """记下输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
        """
        super().__init__(save_dir)
        self.save_dir_pred: Path | None = None
        self.csv_table_pred: list[dict[str, Any]] = []

    def on_predict_epoch_start(self, trainer, pl_module):
        """清空本轮预测表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self.csv_table_pred = []
        return super().on_predict_epoch_start(trainer, pl_module)

    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        """保存本 batch 的预测图，并记下预测结果。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if (
            dataloader_idx != 0
            or not is_rank_zero(trainer)
            or outputs is None
            or not self._prepare_output_dirs(trainer)
        ):
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ImageClassifierDataset = trainer.predict_dataloaders.dataset
        net_in, _net_out = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]
        for index in range(len(net_in)):
            self._save_predict_sample(dataset, net_in[index], pred_ids, pred_conf, index)

    def on_predict_end(self, trainer, pl_module):
        """写出 ``prediction_results.csv``。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer):
            return
        if not self.csv_table_pred or not self._prepare_output_dirs(trainer):
            return
        _write_rows_csv(
            self.save_dir / "prediction_results.csv",
            self.csv_table_pred,
            "预测结果已保存到: %s",
        )

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备预测图片目录，没有输出根目录时返回假。"""
        path = self._prepare_subdir(trainer, "predict")
        if path is None:
            return False
        self.save_dir_pred = path
        return True

    def _save_predict_sample(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        pred_ids: torch.Tensor,
        pred_conf: torch.Tensor,
        index: int,
    ) -> None:
        """画一张预测图并追加一行预测结果。"""
        img_path = Path(sample["img_path"])
        class_id_pred = pred_ids[index].item()
        class_name_pred = dataset.class_name_for_id(class_id_pred)
        confidence_pred = pred_conf[index].item()
        img_np = _draw_classification_sample(
            dataset,
            sample,
            class_name_pred=class_name_pred,
            class_id_pred=class_id_pred,
            class_id_conf=confidence_pred,
        )
        save_path = unique_jpg_path(self.save_dir_pred, img_path.stem)
        cv2.imwrite(str(save_path), img_np)
        self.csv_table_pred.append(
            {
                "img_path": str(img_path),
                "class_id_pred": class_id_pred,
                "class_name_pred": class_name_pred,
                "confidence_pred": confidence_pred,
                "save_path": str(save_path),
            }
        )


def _write_expanded_class_prediction_csvs(
    root: Path,
    dataset,
    score_rows: list[tuple[str, str, str]],
) -> None:
    """按原测试表复制一份并追加独占类别预测，原表不改。"""
    table = getattr(dataset, "sample_path_table", None)
    csv_paths = [Path(path) for path in (getattr(dataset, "csv_paths", []) or [])]
    if table is None or not csv_paths:
        return
    scored = score_map_by_detection_id(table, score_rows, log_label="分类预测表")
    if scored is None:
        return

    def fill_row(row: dict[str, str], scores: tuple[str, str, str] | None) -> None:
        """把一类预测写进扩表行，没有预测时留空。"""
        for index, column in enumerate(_CLASS_PRED_COLUMNS):
            row[column] = "" if scores is None else scores[index]

    write_expanded_csvs_by_detection_id(
        root,
        csv_paths,
        scored,
        _CLASS_PRED_COLUMNS,
        fill_row,
        log_label="分类预测表",
    )
