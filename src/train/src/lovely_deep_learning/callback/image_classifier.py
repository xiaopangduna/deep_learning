"""图像分类 Lightning 回调。

- ``LogImageClassifierTrainValVisualizationCallback``：train / val → TensorBoard 图像
- ``SaveImageClassifierTestEvaluationCallback``：测试错分图、指标，以及框级预测表
- ``SaveImageClassifierPredictVisualizationCallback``：预测图和 ``prediction_results.csv``

这些 Callback 依赖 :class:`~lovely_deep_learning.module.base.BaseModule` 的 step 返回值
（``metric_preds`` / ``net_out``）及 collate 后的 ``net_in: tuple[dict]``。
"""

from __future__ import annotations

import csv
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


class LogImageClassifierTrainValVisualizationCallback(pl.Callback):
    """train / val 阶段将分类可视化写入 TensorBoard（不落盘）。

    **触发时机**

    - :meth:`on_train_batch_end` / :meth:`on_validation_batch_end`（val 仅 ``dataloader_idx==0``）
    - 每个 epoch 抽一个 batch，再抽 ``max_images`` 张；仅 ``trainer.is_global_zero`` 写入。sanity check 不记录
    - TensorBoard tag：``train/sample_classifications``、``val/sample_classifications``

    **调用链**

    ``on_*_batch_end`` → :meth:`_try_log_batch` → :meth:`_log_sample_classifications_tensorboard`

    **数据契约**

    Module（:class:`~lovely_deep_learning.module.image_classifier.ImageClassifierModule`，
    继承 :class:`~lovely_deep_learning.module.base.BaseModule`）：

    - ``training_step`` → ``{"loss", "metric_preds", "net_out"}``
    - ``validation_step`` → ``{"metric_preds", "net_out"}``
    - ``metric_preds["pred_ids"]`` / ``["pred_conf"]``：postprocess 的 batch 级预测
    - ``net_out["class_id"]`` / ``["class_name"]``：collate 后的 GT（batched dict）

    Batch（:class:`ImageClassifierDataset` collate）：``(net_in, net_out)``；
    ``net_in`` 为 ``tuple[dict]``，绘制时取 ``net_in[i]["img_tv_transformed"]``。

    Datamodule：``trainer.datamodule.train_dataset`` / ``val_dataset``（:class:`ImageClassifierDataset`），
    提供 ``map_class_id_to_class_name`` 及 tensor ↔ numpy 绘制工具。

    Logger：``pl_module.logger.experiment`` 须支持 ``add_image``（如 TensorBoardLogger）；
    无 logger 或不支持时静默跳过。

    **参数**

    ``max_images``（默认 4）、``nrow``（默认 2）：经 :func:`~torchvision.utils.make_grid` 拼成网格后写入。
    """

    def __init__(
        self,
        max_images: int = 4,
        nrow: int = 2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.max_images = int(max_images)
        self.nrow = int(nrow)
        self._samples = TrainValSamplePicker(seed)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._samples.choose_train_batch(getattr(trainer, "num_training_batches", None))

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "sanity_checking", False):
            self._samples.val_batch_idx = None
            return
        self._samples.choose_val_batch(getattr(trainer, "num_val_batches", None))

    def _log_sample_classifications_tensorboard(
        self,
        pl_module: pl.LightningModule,
        batch: Any,
        outputs: dict[str, Any],
        dataset: ImageClassifierDataset,
        tb_tag: str,
    ) -> None:
        """绘制单 batch 样本面板并 ``experiment.add_image``。

        数据契约见 :class:`LogImageClassifierTrainValVisualizationCallback`。
        ``dataset`` 由 :meth:`_try_log_batch` 从 datamodule 注入，使用：

        - :meth:`~lovely_deep_learning.dataset.image_classifier.ImageClassifierDataset.convert_img_from_tensor_to_numpy`
        - :meth:`~lovely_deep_learning.dataset.image_classifier.ImageClassifierDataset.draw_target_and_predict_label_on_numpy`
        - :func:`~lovely_deep_learning.utils.image.convert_img_from_numpy_to_tensor_uint8`
        """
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
        for i in indices:
            class_name = net_out["class_name"][i]
            class_id = net_out["class_id"][i]
            class_id_pred = pred_ids[i].item()
            class_name_pred = dataset.class_name_for_id(class_id_pred)
            confidence_pred = pred_conf[i].item()

            img_np = dataset.convert_img_from_tensor_to_numpy(
                net_in[i]["img_tv_transformed"]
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

        img_grid = make_grid(panels, nrow=self.nrow)
        experiment.add_image(
            tb_tag,
            img_grid,
            global_step=pl_module.global_step,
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
        """rank0 且为本 epoch 抽中的批次时，调用 :meth:`_log_sample_classifications_tensorboard`。

        数据契约见 :class:`LogImageClassifierTrainValVisualizationCallback`。
        ``dataset_name`` 为 ``"train_dataset"`` 或 ``"val_dataset"``。
        """
        if getattr(trainer, "sanity_checking", False):
            return
        if not trainer.is_global_zero or chosen_batch_idx is None or batch_idx != chosen_batch_idx:
            return
        if outputs is None or not isinstance(outputs, dict):
            return
        dm = trainer.datamodule
        if dm is None:
            return
        dataset = getattr(dm, dataset_name, None)
        if dataset is None:
            return
        try:
            self._log_sample_classifications_tensorboard(
                pl_module, batch, outputs, dataset, tb_tag
            )
        except Exception as e:
            print(
                f"Warning: failed to log {phase_label} classification visualization at step "
                f"{pl_module.global_step}, {e}"
            )

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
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


def _path_component(name: str) -> str:
    text = str(name).strip() or "unknown"
    return text.replace("/", "_").replace("\\", "_")


def error_pair_dirname(class_name: str, class_name_pred: str) -> str:
    """错分目录名：``{真值类名}__{预测类名}``。"""
    return f"{_path_component(class_name)}__{_path_component(class_name_pred)}"


def error_pair_bgr(class_id: int, class_id_pred: int) -> tuple[int, int, int]:
    """同一 ``(真值 id, 预测 id)`` 始终得到同一 BGR 边框色。"""
    hue = int((int(class_id) * 47 + int(class_id_pred) * 97) * 17) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_error_pair_border(
    img: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 4,
) -> np.ndarray:
    h, w = img.shape[:2]
    t = max(1, min(int(thickness), max(1, h // 2), max(1, w // 2)))
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, t)
    return img


def unique_jpg_path(directory: Path, stem: str) -> Path:
    """``stem.jpg``；已存在时用 ``stem_1.jpg``、``stem_2.jpg``。"""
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
    ids = [int(i) for i in [*target_ids, *pred_ids, *mapping.keys()]]
    if not ids:
        return []
    count = max(ids) + 1
    return [str(mapping.get(i, i)) for i in range(count)]


def confusion_counts(
    target_ids: list[int],
    pred_ids: list[int],
    num_classes: int,
) -> np.ndarray:
    """行是真值、列是预测，单元格为样本数。"""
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
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    total = precision + recall
    if total <= 0:
        return 0.0
    return 2.0 * precision * recall / total


def _round_rate(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), 4)


def _macro_mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return None
    return round(float(np.mean(finite)), 4)


def classification_tables(
    target_ids: list[int],
    pred_ids: list[int],
    class_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐类精确率、召回率、F1，以及全体准确率和宏平均。

    某类分母为 0 时该项留空，并且不进入宏平均。``support`` 是该类真值数，
    ``predicted`` 是预测成该类的样本数。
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
    """行是真值、列是预测，单元格为样本数。"""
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
    """把图和表写到 ``save_dir``，省略时用 ``trainer.log_dir``。"""

    def __init__(self, save_dir: str | None = None) -> None:
        super().__init__()
        self._configured_save_dir = Path(save_dir) if save_dir else None
        self.save_dir: Path | None = None
        self._dirs_ready = False

    def _root(self, trainer) -> Path | None:
        if self._dirs_ready:
            return self.save_dir
        root = self._configured_save_dir
        if root is None:
            root = getattr(trainer, "log_dir", None)
            if not root:
                logger = getattr(trainer, "logger", None)
                root = getattr(logger, "log_dir", None) if logger is not None else None
        self.save_dir = Path(root) if root else None
        self._dirs_ready = True
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        return self.save_dir


class SaveImageClassifierTestEvaluationCallback(_ImageClassifierDiskCallback):
    """测试写错分图、混淆矩阵、逐类指标，以及框级分类预测表。

    与 :class:`LogImageClassifierTrainValVisualizationCallback` 分工：后者仅 train/val → TensorBoard。
    ``save_dir`` 为 ``None`` 时使用 ``trainer.log_dir``。

    **触发时机**

    - :meth:`on_test_batch_end`：累计真值 / 预测 id；错分样本按 ``{真值}__{预测}`` 写图
    - :meth:`on_test_end`：写混淆矩阵、逐类指标和汇总表，并把混淆矩阵 ``add_image`` 到 TensorBoard

    **数据契约**

    Module（:class:`~lovely_deep_learning.module.base.BaseModule`）：

    - ``test_step`` → ``{"metric_preds", "net_out"}``
    - ``metric_preds["pred_ids"]`` / ``["pred_conf"]``：batch 级张量

    Batch（:class:`ImageClassifierDataset` collate）：``(net_in, net_out)``；
    ``net_in[i]["img_path"]`` / ``["img_tv_transformed"]`` 用于读图与绘制；
    GT 来自 ``net_out["class_id"]`` / ``["class_name"]``。

    Dataloader dataset：``trainer.test_dataloaders.dataset``
    （:class:`ImageClassifierDataset`），供类名映射与绘制工具。

    **目录结构**（根目录为 ``save_dir``，缺省为 ``trainer.log_dir``）::

        {root}/confusion_matrix.png
        {root}/per_class_metrics.csv
        {root}/test_metric_summary.csv
        {root}/test/{gt}__{pred}/*.jpg
        {root}/test_results.csv
        {root}/<原测试表文件名>.csv

    框级测试表带 ``detection_id`` 时，另按原表复制一份，追加
    ``pred_class_id``、``pred_class_name``、``pred_confidence``。
    没跑到的框这三列留空。原表不改。整图分类没有 ``detection_id``，不写这份表。

    **参数**

    ``test_only_save_mistake=True`` 时仅保存预测错误样本图。
    ``max_per_pair`` 限制每个 ``(真值, 预测)`` 目录的图片张数；省略时不限制。
    逐图 CSV 和指标表始终覆盖全部测试样本。
    错分图带按 ``(class_id, class_id_pred)`` 固定的边框色。
    """

    def __init__(
        self,
        save_dir: str | None = None,
        test_only_save_mistake: bool = True,
        max_per_pair: int | None = None,
    ):
        """
        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
            test_only_save_mistake: 测试时是否仅保存预测错误样本图。
            max_per_pair: 每个真值-预测目录最多保存的图片数。为 ``None`` 时不限制。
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

    def _prepare_output_dirs(self, trainer) -> bool:
        root = self._root(trainer)
        if root is None:
            return False
        if self.save_dir_test is None:
            self.save_dir_test = root / "test"
            self.save_dir_test.mkdir(parents=True, exist_ok=True)
        return True

    def _log_confusion_matrix(self, trainer, pl_module, image_rgb: np.ndarray) -> None:
        tensor = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1)
        loggers = list(getattr(trainer, "loggers", None) or [])
        if not loggers and getattr(trainer, "logger", None) is not None:
            loggers = [trainer.logger]
        step = int(getattr(pl_module, "global_step", 0))
        for logger in loggers:
            experiment = getattr(logger, "experiment", None)
            if experiment is None or not hasattr(experiment, "add_image"):
                continue
            try:
                experiment.add_image("test/confusion_matrix", tensor, global_step=step)
            except Exception as exc:
                print(f"Warning: failed to log confusion matrix to TensorBoard: {exc}")

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """逐样本绘制 GT + 预测标签。错分样本写入 ``{真值}__{预测}/`` 并加上该错分对的边框。"""
        if outputs is None or not self._prepare_output_dirs(trainer):
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ImageClassifierDataset = trainer.test_dataloaders.dataset

        net_in, net_out = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]

        for i in range(len(net_in)):
            img_path = Path(net_in[i]["img_path"])
            img = net_in[i]["img_tv_transformed"]

            cur_class_id = int(net_out["class_id"][i].item())
            cur_class_name = net_out["class_name"][i]

            cur_class_id_pred = int(pred_ids[i].item())
            cur_class_name_pred = dataset.class_name_for_id(cur_class_id_pred)
            cur_confidence_pred = pred_conf[i].item()
            is_correct = cur_class_id == cur_class_id_pred

            self._test_target_ids.append(cur_class_id)
            self._test_pred_ids.append(cur_class_id_pred)

            img_np = dataset.convert_img_from_tensor_to_numpy(img)
            img_np = dataset.draw_target_and_predict_label_on_numpy(
                img_np,
                class_name=cur_class_name,
                class_id=cur_class_id,
                class_name_pred=cur_class_name_pred,
                class_id_pred=cur_class_id_pred,
                class_id_conf=cur_confidence_pred,
            )
            if not is_correct:
                img_np = draw_error_pair_border(
                    img_np,
                    error_pair_bgr(cur_class_id, cur_class_id_pred),
                )

            save_path = ""
            pair_key = (cur_class_name, cur_class_name_pred)
            saved = self._saved_pairs.get(pair_key, 0)
            under_cap = self.max_per_pair is None or saved < self.max_per_pair
            if not (self.test_only_save_mistake and is_correct) and under_cap:
                pair_dir = self.save_dir_test / error_pair_dirname(
                    cur_class_name, cur_class_name_pred
                )
                save_path = str(unique_jpg_path(pair_dir, img_path.stem))
                cv2.imwrite(save_path, img_np)
                self._saved_pairs[pair_key] = saved + 1

            self.csv_table_test.append(
                {
                    "img_path": str(img_path),
                    "class_id": cur_class_id,
                    "class_id_pred": cur_class_id_pred,
                    "class_name_pred": cur_class_name_pred,
                    "class_name": cur_class_name,
                    "confidence_pred": cur_confidence_pred,
                    "save_path": save_path,
                }
            )
            if dataloader_idx == 0 and _is_rank_zero(trainer):
                self._class_score_rows.append(
                    (
                        str(cur_class_id_pred),
                        str(cur_class_name_pred),
                        _format_confidence(cur_confidence_pred),
                    )
                )

    def on_test_epoch_start(self, trainer, pl_module):
        self.csv_table_test = []
        self._test_target_ids = []
        self._test_pred_ids = []
        self._saved_pairs = {}
        self._class_score_rows = []
        return super().on_test_epoch_start(trainer, pl_module)

    def on_test_end(self, trainer, pl_module):
        if self._test_target_ids and self._prepare_output_dirs(trainer):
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
            print(f"混淆矩阵已保存到: {matrix_path}")
            print(f"逐类指标已保存到: {detail_path}")
            print(f"测试汇总已保存到: {summary_path}")
            print(f"测试图片已保存到: {self.save_dir_test}")
        if self.csv_table_test and self.save_dir is not None:
            df = pd.DataFrame(self.csv_table_test)
            csv_save_path = self.save_dir / "test_results.csv"
            df.to_csv(csv_save_path, index=False)
            print(f"预测结果已保存到: {csv_save_path}")
        if _is_rank_zero(trainer) and self._prepare_output_dirs(trainer) and self._class_score_rows:
            dataset = getattr(getattr(trainer, "test_dataloaders", None), "dataset", None)
            _write_expanded_class_prediction_csvs(self.save_dir, dataset, self._class_score_rows)


class SaveImageClassifierPredictVisualizationCallback(_ImageClassifierDiskCallback):
    """预测写图片和 ``prediction_results.csv``。没有真值，只画预测标签。

    ``save_dir`` 为 ``None`` 时使用 ``trainer.log_dir``。不进 TensorBoard。

    **目录结构**::

        {root}/predict/*.jpg
        {root}/prediction_results.csv
    """

    def __init__(self, save_dir: str | None = None) -> None:
        super().__init__(save_dir)
        self.save_dir_pred: Path | None = None
        self.csv_table_pred: list[dict[str, Any]] = []

    def _prepare_output_dirs(self, trainer) -> bool:
        root = self._root(trainer)
        if root is None:
            return False
        if self.save_dir_pred is None:
            self.save_dir_pred = root / "predict"
            self.save_dir_pred.mkdir(parents=True, exist_ok=True)
        return True

    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        """预测阶段无 GT，仅绘制预测标签并写入 ``predict/``。"""
        if dataloader_idx != 0 or outputs is None or not self._prepare_output_dirs(trainer):
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ImageClassifierDataset = trainer.predict_dataloaders.dataset

        net_in, _net_out = batch
        pred_ids = metric_preds["pred_ids"]
        pred_conf = metric_preds["pred_conf"]

        for i in range(len(net_in)):
            img_path = Path(net_in[i]["img_path"])
            img = net_in[i]["img_tv_transformed"]
            cur_class_id_pred = pred_ids[i].item()
            cur_class_name_pred = dataset.class_name_for_id(cur_class_id_pred)
            cur_confidence_pred = pred_conf[i].item()

            img_np = dataset.convert_img_from_tensor_to_numpy(img)
            img_np = dataset.draw_target_and_predict_label_on_numpy(
                img_np, class_name_pred=cur_class_name_pred, class_id_pred=cur_class_id_pred, class_id_conf=cur_confidence_pred
            )

            save_path = unique_jpg_path(self.save_dir_pred, img_path.stem)
            cv2.imwrite(str(save_path), img_np)

            self.csv_table_pred.append(
                {
                    "img_path": str(img_path),
                    "class_id_pred": cur_class_id_pred,
                    "class_name_pred": cur_class_name_pred,
                    "confidence_pred": cur_confidence_pred,
                    "save_path": str(save_path),
                }
            )

    def on_predict_epoch_start(self, trainer, pl_module):
        self.csv_table_pred = []
        return super().on_predict_epoch_start(trainer, pl_module)

    def on_predict_end(self, trainer, pl_module):
        if not self.csv_table_pred or not self._prepare_output_dirs(trainer):
            return
        df = pd.DataFrame(self.csv_table_pred)
        csv_save_path = self.save_dir / "prediction_results.csv"
        df.to_csv(csv_save_path, index=False)
        print(f"预测结果已保存到: {csv_save_path}")


_CLASS_PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")


def _is_rank_zero(trainer) -> bool:
    return bool(getattr(trainer, "is_global_zero", True))


def _format_confidence(value: float) -> str:
    """Format a finite confidence. Empty when the value is missing."""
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
    """Copy each source test CSV and append the exclusive class prediction.

    Rows the model did not score keep empty prediction cells. Source files are
    not modified. A dataset without ``detection_id`` is a whole-image classifier
    and is left unchanged.
    """
    table = getattr(dataset, "sample_path_table", None)
    csv_paths = [Path(path) for path in (getattr(dataset, "csv_paths", []) or [])]
    if table is None or not csv_paths:
        return
    if "detection_id" not in getattr(table, "columns", []):
        print("Warning: 测试表没有 detection_id，跳过分类预测表")
        return
    if len(table) != len(score_rows):
        print(f"Warning: 预测行数 {len(score_rows)} 与筛后框数 {len(table)} 不一致，跳过分类预测表")
        return
    scored: dict[str, tuple[str, str, str]] = {}
    duplicated: set[str] = set()
    for detection_id, scores in zip(table["detection_id"].astype(str), score_rows):
        if detection_id in duplicated:
            continue
        if detection_id in scored:
            print(f"Warning: detection_id 重复，该框不写预测: {detection_id}")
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
    """Write one expanded copy. Refuse to replace the source file."""
    if not csv_path.is_file():
        print(f"Warning: 测试表不存在，跳过分类预测表: {csv_path}")
        return
    out_name = csv_path.name
    if out_name in used_names:
        out_name = f"{csv_path.parent.name}_{csv_path.name}"
    used_names.add(out_name)
    out_path = root / out_name
    if out_path.resolve() == csv_path.resolve():
        print(f"Warning: 分类预测表与原表路径相同，拒绝覆盖: {csv_path}")
        return
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        source_rows = list(reader)
    if "detection_id" not in fieldnames:
        print(f"Warning: 测试表没有 detection_id，跳过分类预测表: {csv_path}")
        return
    collision = [name for name in _CLASS_PRED_COLUMNS if name in fieldnames]
    if collision:
        print(f"Warning: 测试表已有预测列，跳过: {', '.join(collision)}")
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
    print(f"分类预测表已保存到: {out_path}")
