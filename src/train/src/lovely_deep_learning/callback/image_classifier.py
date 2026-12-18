# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   图像分类的训练可视化、测试评估和预测落盘。
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import cv2
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torchvision.utils import make_grid

from .sample_batch import TrainValSamplePicker
from ..dataset.image_classifier import ImageClassifierDataset
from ..utils.image import convert_img_from_numpy_to_tensor_uint8


logger = logging.getLogger(__name__)

_CLASS_PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")


class LogImageClassifierTrainValVisualizationCallback(pl.Callback):
    """把训练和验证的分类样本写入 TensorBoard。

    每个 epoch 抽一个 batch，再抽 ``max_images`` 张。只有全局 rank 0 写入。
    sanity check 不记录。没有支持 ``add_image`` 的 logger 时跳过。

    Methods:
        on_train_epoch_start: 为本 epoch 的训练抽取一个 batch。
        on_validation_epoch_start: 为本 epoch 的验证抽取一个 batch。
        on_train_batch_end: 抽中的训练 batch 写入 TensorBoard。
        on_validation_batch_end: 抽中的验证 batch 写入 TensorBoard。

    Attributes:
        max_images: 每个 batch 最多画的张数。
        nrow: 网格每行的张数。

    Note:
        依赖 step 返回的 ``metric_preds`` 和 ``net_out``，以及 collate 后的
        ``net_in: tuple[dict]``。TensorBoard tag 是
        ``train/sample_classifications`` 和 ``val/sample_classifications``。
    """

    def __init__(
        self,
        max_images: int = 4,
        nrow: int = 2,
        seed: int = 0,
    ) -> None:
        """记下抽样张数、网格列数和随机种子。

        Args:
            max_images: 每个 batch 最多画的张数。
            nrow: 网格每行的张数。
            seed: 抽样种子。
        """
        super().__init__()
        self.max_images = int(max_images)
        self.nrow = int(nrow)
        self._samples = TrainValSamplePicker(seed)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """为本 epoch 的训练抽取一个 batch。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._samples.choose_train_batch(getattr(trainer, "num_training_batches", None))

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """为本 epoch 的验证抽取一个 batch。sanity check 不抽。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if getattr(trainer, "sanity_checking", False):
            self._samples.val_batch_idx = None
            return
        self._samples.choose_val_batch(getattr(trainer, "num_val_batches", None))

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """抽中的训练 batch 写入 TensorBoard。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。
            dataloader_idx: 当前 dataloader 的下标。本回调不读取它。
        """
        self._try_log_batch(
            trainer,
            pl_module,
            outputs,
            batch,
            batch_idx,
            "train_dataset",
            "train/sample_classifications",
            "train",
            self._samples.train_batch_idx,
        )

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
        self._try_log_batch(
            trainer,
            pl_module,
            outputs,
            batch,
            batch_idx,
            "val_dataset",
            "val/sample_classifications",
            "val",
            self._samples.val_batch_idx,
        )

    def _try_log_batch(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataset_name: str,
        tb_tag: str,
        phase_label: str,
        chosen_batch_idx: int | None,
    ) -> None:
        """rank 0 且为本 epoch 抽中的批次时，把分类样本写入 TensorBoard。"""
        if getattr(trainer, "sanity_checking", False):
            return
        if not trainer.is_global_zero or chosen_batch_idx is None or batch_idx != chosen_batch_idx:
            return
        if outputs is None or not isinstance(outputs, dict):
            return
        datamodule = trainer.datamodule
        if datamodule is None:
            return
        dataset = getattr(datamodule, dataset_name, None)
        if dataset is None:
            return
        try:
            self._log_sample_classifications_tensorboard(
                pl_module, batch, outputs, dataset, tb_tag
            )
        except Exception as exc:
            logger.warning(
                "failed to log %s classification visualization at step %s, %s",
                phase_label,
                pl_module.global_step,
                exc,
            )

    def _log_sample_classifications_tensorboard(
        self,
        pl_module: pl.LightningModule,
        batch: Any,
        outputs: dict[str, Any],
        dataset: ImageClassifierDataset,
        tb_tag: str,
    ) -> None:
        """绘制抽中的分类样本，并写入 TensorBoard。"""
        metric_preds = outputs.get("metric_preds")
        net_out = outputs.get("net_out")
        if metric_preds is None or net_out is None:
            return
        if getattr(pl_module, "logger", None) is None:
            return
        try:
            experiment = pl_module.logger.experiment
        except Exception:
            return
        if not hasattr(experiment, "add_image"):
            return

        net_in, _ = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]
        indices = self._samples.image_indices(len(net_in), self.max_images)
        if not indices:
            return

        panels: list[torch.Tensor] = []
        for index in indices:
            class_name = net_out["class_name"][index]
            class_id = net_out["class_id"][index]
            class_id_pred = pred_ids[index].item()
            class_name_pred = dataset.class_name_for_id(class_id_pred)
            confidence_pred = pred_conf[index].item()
            img_np = dataset.convert_img_from_tensor_to_numpy(
                net_in[index]["img_tv_transformed"]
            )
            img_np = dataset.draw_target_and_predict_label_on_numpy(
                img_np,
                class_name=class_name,
                class_id=class_id,
                class_name_pred=class_name_pred,
                class_id_pred=class_id_pred,
                class_id_conf=confidence_pred,
            )
            panels.append(convert_img_from_numpy_to_tensor_uint8(img_np))

        experiment.add_image(
            tb_tag,
            make_grid(panels, nrow=self.nrow),
            global_step=pl_module.global_step,
        )


def _path_component(name: str) -> str:
    """把类名收成可以放进路径的一段。"""
    text = str(name).strip() or "unknown"
    return text.replace("/", "_").replace("\\", "_")


def error_pair_dirname(class_name: str, class_name_pred: str) -> str:
    """返回错分目录名 ``{真值类名}__{预测类名}``。

    Args:
        class_name: 真值类名。
        class_name_pred: 预测类名。

    Returns:
        去掉路径分隔符后的目录名。
    """
    return f"{_path_component(class_name)}__{_path_component(class_name_pred)}"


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


def unique_jpg_path(directory: Path, stem: str) -> Path:
    """返回目录里尚未占用的 ``stem.jpg``。

    Args:
        directory: 目标目录。不存在时创建。
        stem: 文件名主干。

    Returns:
        ``stem.jpg``。已存在时依次用 ``stem_1.jpg``、``stem_2.jpg``。
    """
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}.jpg"
    if not candidate.exists():
        return candidate
    index = 1
    while True:
        candidate = directory / f"{stem}_{index}.jpg"
        if not candidate.exists():
            return candidate
        index += 1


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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算逐类精确率、召回率、F1，以及全体准确率和宏平均。

    某类分母为 0 时该项留空，并且不进入宏平均。``support`` 是该类真值数，
    ``predicted`` 是预测成该类的样本数。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        class_names: 与类别编号对齐的类名。

    Returns:
        逐类表和一行汇总表。
    """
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


def write_confusion_matrix_png(
    target_ids: list[int],
    pred_ids: list[int],
    class_names: list[str],
    path: Path,
) -> None:
    """把混淆矩阵写成 PNG。行是真值，列是预测。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        class_names: 坐标轴上的类名。
        path: 输出文件路径。
    """
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import seaborn as sns

    num_classes = len(class_names)
    counts = confusion_counts(target_ids, pred_ids, num_classes)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


class _ImageClassifierDiskCallback(pl.Callback):
    """把图和表写到 ``save_dir``。省略时用 ``trainer.log_dir``。

    Attributes:
        save_dir: 已经解析出的输出目录。尚未解析时为 ``None``。
    """

    def __init__(self, save_dir: str | None = None) -> None:
        """记下配置的输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时稍后用本次运行的日志目录。
        """
        super().__init__()
        self._configured_save_dir = Path(save_dir) if save_dir else None
        self.save_dir: Path | None = None
        self._dirs_ready = False

    def _root(self, trainer) -> Path | None:
        """解析并创建输出根目录，找不到目录时返回空。"""
        if self._dirs_ready:
            return self.save_dir
        root = self._configured_save_dir
        if root is None:
            root = getattr(trainer, "log_dir", None)
            if not root:
                trainer_logger = getattr(trainer, "logger", None)
                root = getattr(trainer_logger, "log_dir", None) if trainer_logger is not None else None
        self.save_dir = Path(root) if root else None
        self._dirs_ready = True
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        return self.save_dir


class SaveImageClassifierTestEvaluationCallback(_ImageClassifierDiskCallback):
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
        if outputs is None or not self._prepare_output_dirs(trainer):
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
                trainer,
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
        if self._test_target_ids and self._prepare_output_dirs(trainer):
            self._write_test_metrics(trainer, pl_module)
        if self.csv_table_test and self.save_dir is not None:
            csv_save_path = self.save_dir / "test_results.csv"
            pd.DataFrame(self.csv_table_test).to_csv(csv_save_path, index=False)
            logger.info("预测结果已保存到: %s", csv_save_path)
        if _is_rank_zero(trainer) and self._prepare_output_dirs(trainer) and self._class_score_rows:
            dataset = getattr(getattr(trainer, "test_dataloaders", None), "dataset", None)
            _write_expanded_class_prediction_csvs(self.save_dir, dataset, self._class_score_rows)

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备测试图片目录，没有输出根目录时返回假。"""
        root = self._root(trainer)
        if root is None:
            return False
        if self.save_dir_test is None:
            self.save_dir_test = root / "test"
            self.save_dir_test.mkdir(parents=True, exist_ok=True)
        return True

    def _record_test_sample(
        self,
        trainer,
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

        img_np = dataset.convert_img_from_tensor_to_numpy(sample["img_tv_transformed"])
        img_np = dataset.draw_target_and_predict_label_on_numpy(
            img_np,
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
        if dataloader_idx == 0 and _is_rank_zero(trainer):
            self._class_score_rows.append(
                (
                    str(class_id_pred),
                    str(class_name_pred),
                    _format_confidence(confidence_pred),
                )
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


    def _write_test_metrics(self, trainer, pl_module) -> None:
        """写混淆矩阵、逐类指标和测试汇总，并把矩阵送到 TensorBoard。"""
        dataset: ImageClassifierDataset = trainer.test_dataloaders.dataset
        class_names = class_names_for_ids(
            dataset.map_class_id_to_class_name,
            self._test_target_ids,
            self._test_pred_ids,
        )
        matrix_path = self.save_dir / "confusion_matrix.png"
        write_confusion_matrix_png(
            self._test_target_ids,
            self._test_pred_ids,
            class_names,
            matrix_path,
        )
        matrix_bgr = cv2.imread(str(matrix_path), cv2.IMREAD_COLOR)
        if matrix_bgr is not None:
            self._log_confusion_matrix(
                trainer,
                pl_module,
                cv2.cvtColor(matrix_bgr, cv2.COLOR_BGR2RGB),
            )
        detail, summary = classification_tables(
            self._test_target_ids,
            self._test_pred_ids,
            class_names,
        )
        detail_path = self.save_dir / "per_class_metrics.csv"
        summary_path = self.save_dir / "test_metric_summary.csv"
        detail.to_csv(detail_path, index=False)
        summary.to_csv(summary_path, index=False)
        logger.info("混淆矩阵已保存到: %s", matrix_path)
        logger.info("逐类指标已保存到: %s", detail_path)
        logger.info("测试汇总已保存到: %s", summary_path)
        logger.info("测试图片已保存到: %s", self.save_dir_test)

    def _log_confusion_matrix(self, trainer, pl_module, image_rgb: np.ndarray) -> None:
        """把混淆矩阵写入支持 ``add_image`` 的 logger。"""
        tensor = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1)
        loggers = list(getattr(trainer, "loggers", None) or [])
        if not loggers and getattr(trainer, "logger", None) is not None:
            loggers = [trainer.logger]
        step = int(getattr(pl_module, "global_step", 0))
        for tb_logger in loggers:
            experiment = getattr(tb_logger, "experiment", None)
            if experiment is None or not hasattr(experiment, "add_image"):
                continue
            try:
                experiment.add_image("test/confusion_matrix", tensor, global_step=step)
            except Exception as exc:
                logger.warning("failed to log confusion matrix to TensorBoard: %s", exc)


class SaveImageClassifierPredictVisualizationCallback(_ImageClassifierDiskCallback):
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
        if dataloader_idx != 0 or outputs is None or not self._prepare_output_dirs(trainer):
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
        if not self.csv_table_pred or not self._prepare_output_dirs(trainer):
            return
        csv_save_path = self.save_dir / "prediction_results.csv"
        pd.DataFrame(self.csv_table_pred).to_csv(csv_save_path, index=False)
        logger.info("预测结果已保存到: %s", csv_save_path)

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备预测图片目录，没有输出根目录时返回假。"""
        root = self._root(trainer)
        if root is None:
            return False
        if self.save_dir_pred is None:
            self.save_dir_pred = root / "predict"
            self.save_dir_pred.mkdir(parents=True, exist_ok=True)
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
        img_np = dataset.convert_img_from_tensor_to_numpy(sample["img_tv_transformed"])
        img_np = dataset.draw_target_and_predict_label_on_numpy(
            img_np,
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


def _is_rank_zero(trainer) -> bool:
    """当前进程是全局 rank 0，训练器没有该属性时按 rank 0 处理。"""
    return bool(getattr(trainer, "is_global_zero", True))


def _format_confidence(value: float) -> str:
    """把有限置信度收成文本，缺失或非有限时返回空字符串。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return format(number, ".6f").rstrip("0").rstrip(".")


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
    if "detection_id" not in getattr(table, "columns", []):
        logger.warning("测试表没有 detection_id，跳过分类预测表")
        return
    if len(table) != len(score_rows):
        logger.warning(
            "预测行数 %s 与筛后框数 %s 不一致，跳过分类预测表",
            len(score_rows),
            len(table),
        )
        return
    scored: dict[str, tuple[str, str, str]] = {}
    duplicated: set[str] = set()
    for detection_id, scores in zip(table["detection_id"].astype(str), score_rows):
        if detection_id in duplicated:
            continue
        if detection_id in scored:
            logger.warning("detection_id 重复，该框不写预测: %s", detection_id)
            duplicated.add(detection_id)
            del scored[detection_id]
            continue
        scored[detection_id] = scores
    used_names: set[str] = set()
    for csv_path in csv_paths:
        _write_one_expanded_class_csv(root, csv_path, scored, used_names)


def _write_one_expanded_class_csv(
    root: Path,
    csv_path: Path,
    scored: dict[str, tuple[str, str, str]],
    used_names: set[str],
) -> None:
    """写出一张扩列后的测试表副本，路径与原表相同时拒绝覆盖。"""
    if not csv_path.is_file():
        logger.warning("测试表不存在，跳过分类预测表: %s", csv_path)
        return
    out_name = csv_path.name
    if out_name in used_names:
        out_name = f"{csv_path.parent.name}_{csv_path.name}"
    used_names.add(out_name)
    out_path = root / out_name
    if out_path.resolve() == csv_path.resolve():
        logger.warning("分类预测表与原表路径相同，拒绝覆盖: %s", csv_path)
        return
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        source_rows = list(reader)
    if "detection_id" not in fieldnames:
        logger.warning("测试表没有 detection_id，跳过分类预测表: %s", csv_path)
        return
    collision = [name for name in _CLASS_PRED_COLUMNS if name in fieldnames]
    if collision:
        logger.warning("测试表已有预测列，跳过: %s", ", ".join(collision))
        return
    for row in source_rows:
        detection_id = (row.get("detection_id") or "").strip()
        scores = scored.get(detection_id)
        for index, column in enumerate(_CLASS_PRED_COLUMNS):
            row[column] = "" if scores is None else scores[index]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fieldnames, *_CLASS_PRED_COLUMNS])
        writer.writeheader()
        writer.writerows(source_rows)
    logger.info("分类预测表已保存到: %s", out_path)
