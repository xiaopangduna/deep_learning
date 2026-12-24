# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   目标检测的训练可视化、测试评估和预测落盘。
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Mapping

import cv2
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torchvision.utils import make_grid
from ultralytics.utils.metrics import DetMetrics, box_iou

from .common import SaveDirCallback, finite_batch_count, is_rank_zero
from ..dataset.base import BaseDataset
from ..dataset.object_detect import ObjectDetectDataset
from ..metric.object_detect import _match_predictions
from ..transforms.letterbox import LetterBox, letterbox_resize_and_pad
from ..utils.batch import (
    batch_image_count,
    net_in_sample,
)
from ..utils.box import (
    boxes_layout_to_xyxy_numpy,
    greedy_match_pred_gt_iou,
    iou_xyxy_pair,
    metric_pred_item_to_xyxy_cls_score_numpy,
)
from ..utils.image import convert_img_from_numpy_to_tensor_uint8
from ..utils.io import (
    instances_to_json_str,
    path_component,
    unique_jpg_path,
)
from ..utils.plot import ensure_agg_backend, rgb_from_matplotlib_figure


logger = logging.getLogger(__name__)


def _net_out_sample(net_out: tuple[dict[str, Any], ...], index: int) -> dict[str, Any]:
    """取出 collate 后 ``net_out`` 中第 ``index`` 个样本。"""
    return net_out[index]


def _gt_xyxy_cls_numpy(gt: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """把单样本真值收成 xyxy 框和类别编号。"""
    if not gt or "bboxes_xyxy_abs_tv_transformed" not in gt:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    boxes = gt["bboxes_xyxy_abs_tv_transformed"]
    classes = gt["cls_tv_transformed"]
    if torch.is_tensor(boxes):
        boxes = boxes.detach().cpu().float().numpy()
    if torch.is_tensor(classes):
        classes = classes.detach().cpu().numpy().astype(np.int64).reshape(-1)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(classes).reshape(-1).astype(np.int64)
    return boxes, classes


def _map_pred_box_format(pl_module: pl.LightningModule) -> str:
    """读取后处理的预测框格式，没有配置时按 ``xyxy``。"""
    post = getattr(pl_module, "postprocess", None)
    if post is not None and hasattr(post, "map_pred_box_format"):
        return str(post.map_pred_box_format)
    return "xyxy"


def _loader_dataset(loader):
    """取出 dataloader 上的 dataset，列表时取第一个。"""
    if loader is None:
        return None
    if isinstance(loader, (list, tuple)):
        loader = loader[0] if loader else None
    return getattr(loader, "dataset", None)


def _as_net_out_list(net_out: Any, count: int) -> list[dict[str, Any]]:
    """把 collate 后的标注收成逐图字典。"""
    if isinstance(net_out, dict):
        if not net_out:
            return [{} for _ in range(count)]
        return [{key: net_out[key][index] for key in net_out} for index in range(count)]
    return list(net_out)


def _class_name(names: Mapping[Any, str] | None, class_id: int) -> str:
    """有映射时返回类名，否则返回类别编号。"""
    if names:
        name = names.get(class_id, names.get(str(class_id)))
        if name is not None:
            return str(name)
    return str(class_id)


def _metric_names(dataset, extra_ids: list[int] | None = None) -> dict[int, str]:
    """建成从 0 起连续的类别名，供 DetMetrics 使用。"""
    raw = getattr(dataset, "map_class_id_to_class_name", None) or {}
    names = {int(key): str(value) for key, value in dict(raw).items()}
    ids = list(names) + list(extra_ids or [])
    max_id = max(ids) if ids else 0
    for class_id in range(max_id + 1):
        names.setdefault(class_id, str(class_id))
    return names


def _pred_xyxy_cls_score(pred: Mapping[str, Any], box_fmt: str):
    """取出一张图的全部预测框、类别和分数。"""
    return metric_pred_item_to_xyxy_cls_score_numpy(pred, box_fmt, None)


def _update_map_stats(
    metric: DetMetrics,
    pred: Mapping[str, Any],
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    box_fmt: str,
) -> None:
    """把一张图的全部预测写入 mAP 统计。"""
    pred_xyxy, pred_cls, pred_conf = _pred_xyxy_cls_score(pred, box_fmt)
    pred_xyxy_t = torch.from_numpy(np.asarray(pred_xyxy, dtype=np.float32).reshape(-1, 4))
    pred_cls_t = torch.from_numpy(np.asarray(pred_cls, dtype=np.int64).reshape(-1))
    gt_xyxy_t = torch.from_numpy(np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4))
    gt_cls_t = torch.from_numpy(np.asarray(gt_cls, dtype=np.int64).reshape(-1))
    n_pred = int(pred_cls_t.numel())
    n_gt = int(gt_cls_t.numel())
    iouv = torch.linspace(0.5, 0.95, 10)
    if n_pred == 0 or n_gt == 0:
        tp = np.zeros((n_pred, 10), dtype=bool)
    else:
        iou = box_iou(gt_xyxy_t, pred_xyxy_t)
        tp = _match_predictions(pred_cls_t, gt_cls_t, iou, iouv)
    metric.update_stats(
        {
            "tp": tp,
            "conf": np.asarray(pred_conf, dtype=np.float32).reshape(-1),
            "pred_cls": np.asarray(pred_cls, dtype=np.int64).reshape(-1),
            "target_cls": np.asarray(gt_cls, dtype=np.int64).reshape(-1),
            "target_img": np.unique(gt_cls) if n_gt else np.zeros((0,), dtype=np.int64),
        }
    )


def _best_f1_confidence(metric: DetMetrics) -> float | None:
    """从 F1 曲线取出平均 F1 最大的置信度。"""
    if not metric.stats["tp"]:
        return None
    metric.process(plot=False)
    curve = np.asarray(metric.box.f1_curve, dtype=np.float64)
    axis = np.asarray(metric.box.px, dtype=np.float64)
    if curve.size == 0 or axis.size == 0:
        return None
    mean_f1 = curve.mean(0) if curve.ndim == 2 else curve
    return float(axis[int(np.argmax(mean_f1))])


def _read_detect_csv(csv_path: str | Path, key_map: Mapping[str, str] | None) -> pd.DataFrame:
    """读一张检测 CSV，并把相对路径补成绝对路径。"""
    path = Path(csv_path).expanduser().resolve()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    BaseDataset.resolve_relative_path_columns_if_needed(frame, path.parent, list(frame.columns))
    mapping = dict(key_map or {"img_path": "path_img", "object_label_path": "path_label_detect_yolo"})
    rename = {csv_col: inner for inner, csv_col in mapping.items() if csv_col in frame.columns}
    return frame.rename(columns=rename)


def _sample_id_at(dataset, index: int) -> str:
    """取出测试表里这一行的 ``sample_id``。没有该列时返回空字符串。"""
    table = getattr(dataset, "sample_path_table", None)
    if table is None or "sample_id" not in getattr(table, "columns", []):
        return ""
    if index < 0 or index >= len(table):
        return ""
    return str(table["sample_id"].iloc[index]).strip()


def _orig_hw(sample: Mapping[str, Any]) -> tuple[int, int] | None:
    """读取原图高和宽。``img_shape`` 缺失时返回空。"""
    shape = sample.get("img_shape")
    if shape is None:
        return None
    if torch.is_tensor(shape):
        shape = shape.detach().cpu().tolist()
    values = list(shape)
    if len(values) < 2:
        return None
    return int(values[0]), int(values[1])


def _canvas_hw(sample: Mapping[str, Any]) -> tuple[int, int] | None:
    """读取变换后画布的高和宽。"""
    image = sample.get("img_tv_transformed", sample.get("img"))
    if image is None:
        return None
    if hasattr(image, "shape") and len(image.shape) >= 2:
        return int(image.shape[-2]), int(image.shape[-1])
    return None


def _find_letterbox(transform) -> LetterBox | None:
    """从验证变换里找出 LetterBox。没有时返回空。"""
    if transform is None:
        return None
    if isinstance(transform, LetterBox):
        return transform
    for child in getattr(transform, "transforms", []) or []:
        found = _find_letterbox(child)
        if found is not None:
            return found
    return None


def _orig_gt_yolo(gt: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """取出原图上的 YOLO 真值框和类别。缺字段时返回空。"""
    if not gt or "bboxes_cxcywh_rel_np" not in gt or "cls_np" not in gt:
        return None
    boxes = np.asarray(gt["bboxes_cxcywh_rel_np"], dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(gt["cls_np"]).reshape(-1).astype(np.int64)
    if boxes.shape[0] != classes.shape[0]:
        return None
    return boxes, classes


def _xyxy_to_orig_yolo(
    boxes: np.ndarray,
    orig_hw: tuple[int, int],
    canvas_hw: tuple[int, int] | None,
    letterbox: LetterBox | None,
) -> np.ndarray:
    """把变换后的像素 XYXY 还原成原图归一化中心宽高。"""
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if xyxy.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    orig_h, orig_w = orig_hw
    restored = xyxy.copy()
    if letterbox is not None:
        dst_h, dst_w = letterbox.size
        resize_h, resize_w, left, top, _right, _bottom = letterbox_resize_and_pad(
            orig_h,
            orig_w,
            dst_h,
            dst_w,
            scaleup=letterbox.scaleup,
            center=letterbox.center,
        )
        restored[:, [0, 2]] = (restored[:, [0, 2]] - left) * (orig_w / float(resize_w))
        restored[:, [1, 3]] = (restored[:, [1, 3]] - top) * (orig_h / float(resize_h))
    elif canvas_hw is not None and canvas_hw != orig_hw:
        canvas_h, canvas_w = canvas_hw
        restored[:, [0, 2]] *= orig_w / float(canvas_w)
        restored[:, [1, 3]] *= orig_h / float(canvas_h)
    restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0.0, float(orig_w))
    restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0.0, float(orig_h))
    x1, y1, x2, y2 = restored[:, 0], restored[:, 1], restored[:, 2], restored[:, 3]
    width = np.maximum(x2 - x1, 0.0)
    height = np.maximum(y2 - y1, 0.0)
    return np.stack(
        (
            (x1 + x2) * 0.5 / float(orig_w),
            (y1 + y2) * 0.5 / float(orig_h),
            width / float(orig_w),
            height / float(orig_h),
        ),
        axis=1,
    ).astype(np.float32)


def _best_same_class_iou(
    box: np.ndarray,
    class_id: int,
    other_boxes: np.ndarray,
    other_cls: np.ndarray,
) -> float | None:
    """返回同类框里的最大 IoU。没有同类框时返回空。"""
    best = None
    for other, other_id in zip(other_boxes, other_cls.tolist()):
        if int(other_id) != int(class_id):
            continue
        iou = float(iou_xyxy_pair(box, other))
        best = iou if best is None else max(best, iou)
    return best


def _render_class_metric_chart(rows: list[dict[str, Any]]) -> np.ndarray:
    """画出各类 AP、精确率和召回率。"""
    ensure_agg_backend()
    import matplotlib.pyplot as plt

    labels = [str(row["class_name"]) for row in rows]
    ap = np.asarray([row["ap"] if row["ap"] is not None else 0.0 for row in rows], dtype=np.float64)
    precision = np.asarray(
        [row["precision"] if row["precision"] is not None else 0.0 for row in rows],
        dtype=np.float64,
    )
    recall = np.asarray(
        [row["recall"] if row["recall"] is not None else 0.0 for row in rows],
        dtype=np.float64,
    )
    y = np.arange(len(labels))
    height = 0.25
    fig, axis = plt.subplots(figsize=(8.0, max(4.8, 0.32 * len(labels) + 1.2)))
    axis.barh(y - height, ap, height, label="AP", color="#4C78A8")
    axis.barh(y, precision, height, label="precision", color="#F58518")
    axis.barh(y + height, recall, height, label="recall", color="#54A24B")
    axis.set_xlim(0.0, 1.0)
    axis.set_yticks(y)
    axis.set_yticklabels(labels, fontsize=8)
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return rgb_from_matplotlib_figure(fig)


class LogObjectDetectTrainValVisualizationCallback(pl.Callback):
    """把训练和验证的检测样本写入 TensorBoard。

    每个 epoch 在训练和验证各抽一个 batch，再抽 ``max_images`` 张。
    sanity check 不记录。没有支持 ``add_image`` 的 logger 时跳过。

    Methods:
        on_train_epoch_start: 为本 epoch 的训练抽取一个 batch。
        on_validation_epoch_start: 为本 epoch 的验证抽取一个 batch。
        on_train_batch_end: 抽中的训练 batch 写入 TensorBoard。
        on_validation_batch_end: 抽中的验证 batch 写入 TensorBoard。

    Attributes:
        max_images: 每个 batch 最多画的张数。
        nrow: 网格每行的张数。
        match_iou_thres: 真值框和预测框配色使用的 IoU 阈值。

    Note:
        TensorBoard tag 是 ``train/sample_detections`` 和
        ``val/sample_detections``。``metric_preds`` 是每图一个 dict 的列表。
    """

    def __init__(
        self,
        max_images: int = 4,
        nrow: int = 2,
        match_iou_thres: float = 0.5,
    ) -> None:
        """记下抽样张数、网格列数和 IoU 阈值。

        Args:
            max_images: 每个 batch 最多画的张数。
            nrow: 网格每行的张数。
            match_iou_thres: 真值框和预测框配色使用的 IoU 阈值。
        """
        super().__init__()
        self.max_images = int(max_images)
        self.nrow = int(nrow)
        self.match_iou_thres = float(match_iou_thres)
        self._rng = random.Random()
        self.train_batch_idx: int | None = None
        self.val_batch_idx: int | None = None

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """为本 epoch 的训练抽取一个 batch。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self.train_batch_idx = self._choose_batch(getattr(trainer, "num_training_batches", None))

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """为本 epoch 的验证抽取一个 batch。sanity check 不抽。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if getattr(trainer, "sanity_checking", False):
            self.val_batch_idx = None
            return
        self.val_batch_idx = self._choose_batch(getattr(trainer, "num_val_batches", None))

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
            "train/sample_detections",
            "train",
            self.train_batch_idx,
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
            "val/sample_detections",
            "val",
            self.val_batch_idx,
        )

    def _choose_batch(self, num_batches) -> int | None:
        """在有效的 batch 数里随机取一个下标。"""
        count = finite_batch_count(num_batches)
        if count is None:
            return None
        return self._rng.randrange(count)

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
        """rank 0 且为本 epoch 抽中的批次时，把检测样本写入 TensorBoard。"""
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
            self._log_sample_detections_tensorboard(
                pl_module, batch, outputs, dataset, tb_tag
            )
        except Exception as exc:
            logger.warning(
                "failed to log %s detection visualization at step %s, %s",
                phase_label,
                pl_module.global_step,
                exc,
            )

    def _log_sample_detections_tensorboard(
        self,
        pl_module: pl.LightningModule,
        batch: Any,
        outputs: dict[str, Any],
        dataset: ObjectDetectDataset,
        tb_tag: str,
    ) -> None:
        """绘制抽中的检测样本，并写入 TensorBoard。"""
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
        count = min(len(metric_preds), batch_image_count(net_in))
        take = min(self.max_images, count)
        indices = self._rng.sample(range(count), take) if take > 0 else []
        if not indices:
            return
        panels = self._detection_panels(
            pl_module, dataset, net_in, net_out, metric_preds, indices
        )
        experiment.add_image(
            tb_tag,
            make_grid(panels, nrow=self.nrow),
            global_step=pl_module.global_step,
        )

    def _detection_panels(
        self,
        pl_module: pl.LightningModule,
        dataset: ObjectDetectDataset,
        net_in: Any,
        net_out: Any,
        metric_preds: Any,
        indices: list[int],
    ) -> list[torch.Tensor]:
        """把抽中的检测样本画成真值加预测面板。"""
        box_fmt = _map_pred_box_format(pl_module)
        panels: list[torch.Tensor] = []
        for index in indices:
            sample = net_in_sample(net_in, index)
            img_np = dataset.convert_img_from_tensor_to_numpy(sample["img_tv_transformed"])
            pred = metric_preds[index]
            pred_boxes = pred["boxes"].detach().cpu().float().numpy()
            pred_scores = pred["scores"].detach().cpu().float().numpy()
            pred_labels = pred["labels"].detach().cpu().numpy().astype(np.int64)
            pred_xyxy = boxes_layout_to_xyxy_numpy(pred_boxes, box_fmt)
            gt_boxes, gt_labels = _gt_xyxy_cls_numpy(_net_out_sample(net_out, index))
            panel = ObjectDetectDataset.draw_target_and_predict_label_on_numpy(
                img_np,
                bboxes_pred=pred_xyxy,
                classes_pred=pred_labels,
                bboxes_gt=gt_boxes,
                classes_gt=gt_labels,
                class_names=dataset.map_class_id_to_class_name,
                pred_scores=pred_scores,
                match_by_iou=True,
                iou_match_threshold=self.match_iou_thres,
            )
            panels.append(convert_img_from_numpy_to_tensor_uint8(panel))
        return panels


class SaveObjectDetectPredictVisualizationCallback(SaveDirCallback):
    """预测时写检测框图和逐图结果表。

    没有真值，只画高于 ``conf_thres`` 的预测框。全部保存。
    ``save_dir`` 为 ``None`` 时优先跟随本地 checkpoint，否则使用日志目录。
    不进 TensorBoard。

    Methods:
        on_predict_epoch_start: 清空本轮预测结果。
        on_predict_batch_end: 保存本 batch 的预测图并记下结果。
        on_predict_end: 写出 ``prediction_results.csv``。

    Attributes:
        conf_thres: 可视化和 CSV 保留预测的置信度阈值。
        save_dir_pred: 预测图片目录。尚未准备时为 ``None``。

    Note:
        只处理 rank 0 和 0 号预测 dataloader。
        画图或写盘失败时记下日志，继续处理后续样本和表格。
        全部产物只写本地。
    """

    _checkpoint_stage = "predict"

    def __init__(self, save_dir: str | None = None, conf_thres: float = 0.25) -> None:
        """记下输出目录和置信度阈值。

        Args:
            save_dir: 显式输出目录。为 ``None`` 时优先跟随本地 checkpoint。
            conf_thres: 可视化和 CSV 中保留预测的置信度阈值。

        Raises:
            ValueError: ``conf_thres`` 不在 0 到 1 之间。
        """
        super().__init__(save_dir)
        if not 0.0 <= float(conf_thres) <= 1.0:
            raise ValueError(f"conf_thres 须在 0 到 1 之间，收到 {conf_thres}")
        self.conf_thres = float(conf_thres)
        self.save_dir_pred: Path | None = None
        self._rows: list[dict[str, Any]] = []

    def on_predict_epoch_start(self, trainer, pl_module) -> None:
        """清空本轮预测结果和落盘状态。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        self._rows = []
        self.save_dir_pred = None
        self._reset_root()

    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
    ) -> None:
        """保存本 batch 的预测图，并记下预测结果。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if dataloader_idx != 0 or not is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        if not self._prepare_output_dirs(trainer):
            return
        parsed = self._parse_predict_batch(trainer, pl_module, outputs, batch)
        if parsed is None:
            return
        dataset, net_in, metric_preds, box_fmt = parsed
        for index, pred in enumerate(metric_preds):
            self._record_predict_sample(dataset, net_in_sample(net_in, index), pred, box_fmt)

    def on_predict_end(self, trainer, pl_module) -> None:
        """写出 ``prediction_results.csv``。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer) or not self._prepare_output_dirs(trainer):
            return
        self._write_predict_outputs()

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备预测图片目录，没有输出根目录时返回假。"""
        path = self._prepare_subdir(trainer, "predict")
        if path is None:
            return False
        self.save_dir_pred = path
        return True

    def _parse_predict_batch(self, trainer, pl_module, outputs: dict[str, Any], batch: Any):
        """取出本 batch 的数据集、输入和预测。缺字段时返回空。"""
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            logger.warning("预测输出缺少 metric_preds，跳过本 batch")
            return None
        dataset = _loader_dataset(getattr(trainer, "predict_dataloaders", None))
        if dataset is None:
            logger.warning("预测集不可用，跳过本 batch")
            return None
        net_in, _net_out = batch
        return dataset, net_in, metric_preds, _map_pred_box_format(pl_module)

    def _record_predict_sample(
        self,
        dataset: ObjectDetectDataset,
        sample: Mapping[str, Any],
        metric_pred: dict[str, Any],
        box_fmt: str,
    ) -> None:
        """画一张预测框图，并追加一行预测结果。"""
        try:
            img_path = Path(str(sample.get("img_path", "sample")))
            pred_xyxy, pred_cls, pred_score = metric_pred_item_to_xyxy_cls_score_numpy(
                metric_pred, box_fmt, self.conf_thres
            )
            names = dataset.map_class_id_to_class_name or None
            save_path = self._save_predict_image(
                dataset, sample, img_path, pred_xyxy, pred_cls, names
            )
            self._rows.append(
                {
                    "img_path": str(img_path),
                    "predictions": instances_to_json_str(
                        pred_xyxy, pred_cls, names, scores=pred_score
                    ),
                    "num_pred": int(pred_xyxy.shape[0]),
                    "save_path": save_path,
                }
            )
        except Exception as exc:
            logger.warning("预测样本记录失败，%s", exc)

    def _save_predict_image(
        self,
        dataset: ObjectDetectDataset,
        sample: Mapping[str, Any],
        img_path: Path,
        pred_xyxy,
        pred_cls,
        names,
    ) -> str:
        """画一张预测图并写入预测目录。失败时返回空字符串。"""
        try:
            image = sample["img_tv_transformed"]
            img_np = dataset.convert_img_from_tensor_to_numpy(image)
            img_out = ObjectDetectDataset.draw_label_on_numpy(
                img_np.copy(),
                pred_xyxy,
                pred_cls,
                class_names=names,
                colors=[(0, 0, 255)],
            )
            save_path = str(unique_jpg_path(self.save_dir_pred, img_path.stem))
            if not cv2.imwrite(save_path, img_out):
                logger.warning("预测图写入失败: %s", save_path)
                return ""
            return save_path
        except Exception as exc:
            logger.warning("预测图保存失败，%s", exc)
            return ""

    def _write_predict_outputs(self) -> None:
        """写出逐图预测结果。空表时跳过。"""
        if not self._rows or self.save_dir is None:
            return
        try:
            pd.DataFrame(self._rows).to_csv(self.save_dir / "prediction_results.csv", index=False)
            logger.info("逐图预测结果已保存到: %s", self.save_dir / "prediction_results.csv")
        except Exception as exc:
            logger.warning("逐图预测结果写入失败，%s", exc)
        if self.save_dir_pred is not None:
            logger.info("预测图片已保存到: %s", self.save_dir_pred)


class SaveObjectDetectTestEvaluationCallback(SaveDirCallback):
    """测试时写误检和漏检图、逐图结果表、框级复核表、逐类指标和训练集对照表。

    每个类别的误检、漏检各自最多 ``max_per_bucket`` 张，按 dataloader
    顺序取前面的。逐图 CSV 覆盖全部测试图。框级 CSV 一行一个真值框或
    预测框，坐标是原图归一化中心宽高。置信度在测试集上按 F1 选取。
    mAP 使用后处理留下的全部低分框。不进 TensorBoard。

    Methods:
        on_test_epoch_start: 清空本轮累计结果。
        on_test_batch_end: 累计本 batch 的低分框和标注。
        on_test_end: 在测试集上选置信度，再写结果表、指标和错误图。

    Attributes:
        max_per_bucket: 每个类别的误检或漏检最多保存的张数。
        match_iou_thres: 工作点匹配使用的 IoU 阈值。
        conf_thres: 测试集选不出阈值时使用的置信度。

    Note:
        ``save_dir`` 为空时优先跟随本地 checkpoint，否则使用日志目录。
        只处理 rank 0 和 0 号测试 dataloader。
        全部产物只写本地。框级表给 FiftyOne 写回用，文件是
        ``test_detect_boxes.csv``。
    """

    _checkpoint_stage = "test"

    def __init__(
        self,
        save_dir: str | None = None,
        max_per_bucket: int = 8,
        match_iou_thres: float = 0.5,
        conf_thres: float = 0.25,
    ) -> None:
        """记下输出目录、错误图上限和匹配阈值。

        Args:
            save_dir: 显式输出目录。为 ``None`` 时优先跟随本地 checkpoint。
            max_per_bucket: 每个类别的误检或漏检最多保存的张数。
            match_iou_thres: 工作点上预测框与真值框匹配的 IoU 阈值。
            conf_thres: 测试集选不出阈值时使用的置信度。

        Raises:
            ValueError: ``max_per_bucket`` 为负数。
            ValueError: ``match_iou_thres`` 不在 0 到 1 之间。
            ValueError: ``conf_thres`` 不在 0 到 1 之间。
        """
        super().__init__(save_dir)
        if max_per_bucket < 0:
            raise ValueError(f"max_per_bucket 不能为负，收到 {max_per_bucket}")
        if not 0.0 <= float(match_iou_thres) <= 1.0:
            raise ValueError(f"match_iou_thres 须在 0 到 1 之间，收到 {match_iou_thres}")
        if not 0.0 <= float(conf_thres) <= 1.0:
            raise ValueError(f"conf_thres 须在 0 到 1 之间，收到 {conf_thres}")
        self.max_per_bucket = int(max_per_bucket)
        self.match_iou_thres = float(match_iou_thres)
        self.conf_thres = float(conf_thres)
        self._selected_conf: float | None = None
        self._reset_run_state()

    def on_test_epoch_start(self, trainer, pl_module) -> None:
        """清空本轮累计的结果、计数和落盘记录。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        self._reset_run_state()

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx: int = 0
    ) -> None:
        """累计本 batch 的低分框和标注。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if dataloader_idx != 0 or not is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        parsed = self._parse_test_batch(trainer, pl_module, outputs, batch)
        if parsed is None:
            return
        dataset, net_in, net_out_list, metric_preds, box_fmt, _names = parsed
        for index, pred in enumerate(metric_preds):
            self._collect_test_sample(
                dataset,
                net_in_sample(net_in, index),
                net_out_list[index],
                pred,
                box_fmt,
            )

    def on_test_end(self, trainer, pl_module) -> None:
        """在测试集上选置信度，再写结果表、指标、错误图和对照表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer):
            return
        root = self._root(trainer)
        if root is None or not self._samples:
            return
        self._select_test_confidence()
        self._score_test_samples(trainer, root)
        self._write_test_outputs(trainer, root)

    def _reset_run_state(self) -> None:
        """清空本轮测试累计，并允许重新解析输出目录。"""
        self._rows: list[dict[str, Any]] = []
        self._box_rows: list[dict[str, Any]] = []
        self._samples: list[dict[str, Any]] = []
        self._seen = 0
        self._counts: dict[int, dict[str, int]] = {}
        self._saved: dict[tuple[int, str], int] = {}
        self._map_metric: DetMetrics | None = None
        self._names: dict[int, str] = {}
        self._reset_root()


    def _parse_test_batch(self, trainer, pl_module, outputs, batch):
        """取出本 batch 的数据集、输入、标注和预测。缺字段时返回空。"""
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            logger.warning("测试输出缺少 metric_preds，跳过本 batch")
            return None
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        if dataset is None:
            logger.warning("测试集不可用，跳过本 batch")
            return None
        net_in, net_out = batch
        net_out_list = _as_net_out_list(net_out, len(metric_preds))
        if self._map_metric is None:
            self._names = _metric_names(dataset)
            self._map_metric = DetMetrics(names=self._names)
        return dataset, net_in, net_out_list, metric_preds, _map_pred_box_format(pl_module), self._names

    def _collect_test_sample(
        self,
        dataset,
        sample: Mapping[str, Any],
        gt: Mapping[str, Any],
        pred: Mapping[str, Any],
        box_fmt: str,
    ) -> None:
        """记下这一张图的全部低分框，并写入 mAP 统计。"""
        sample_index = self._seen
        self._seen += 1
        try:
            image_path = Path(str(sample.get("img_path", "sample")))
            gt_boxes, gt_cls = _gt_xyxy_cls_numpy(gt)
            pred_xyxy, pred_cls, pred_score = _pred_xyxy_cls_score(pred, box_fmt)
            _update_map_stats(self._map_metric, pred, gt_boxes, gt_cls, box_fmt)
            orig_gt = _orig_gt_yolo(gt)
            self._samples.append(
                {
                    "index": sample_index,
                    "img_path": image_path,
                    "sample_id": _sample_id_at(dataset, sample_index),
                    "orig_hw": _orig_hw(sample),
                    "canvas_hw": _canvas_hw(sample),
                    "letterbox": _find_letterbox(getattr(dataset, "transform", None)),
                    "gt_boxes": gt_boxes,
                    "gt_cls": gt_cls,
                    "gt_yolo": None if orig_gt is None else orig_gt[0],
                    "pred_xyxy": pred_xyxy,
                    "pred_cls": pred_cls,
                    "pred_score": pred_score,
                }
            )
        except Exception as exc:
            logger.warning("测试样本记录失败，%s", exc)


    def _select_test_confidence(self) -> None:
        """用测试集 F1 曲线选出工作点置信度。选不出时用配置值。"""
        selected = None if self._map_metric is None else _best_f1_confidence(self._map_metric)
        if selected is None:
            logger.warning("测试集没有可用的 F1 曲线，改用配置置信度")
        self._selected_conf = self.conf_thres if selected is None else selected
        logger.info("测试工作点置信度: %.4f", self._selected_conf)

    def _score_test_samples(self, trainer, root: Path) -> None:
        """按选出的置信度匹配全部测试图，并保存误检和漏检图。"""
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        self._rows = []
        self._counts = {}
        self._saved = {}
        for sample in self._samples:
            self._score_one_sample(dataset, sample, root)

    def _score_one_sample(self, dataset, sample: Mapping[str, Any], root: Path) -> None:
        """按工作点匹配一张图，写入结果行，需要时保存错误图。"""
        try:
            pred_score = sample["pred_score"]
            kept = pred_score >= float(self._selected_conf or self.conf_thres)
            pred_xyxy = sample["pred_xyxy"][kept]
            pred_cls = sample["pred_cls"][kept]
            pred_score = pred_score[kept]
            gt_boxes = sample["gt_boxes"]
            gt_cls = sample["gt_cls"]
            match = self._operating_match(pred_xyxy, pred_cls, pred_score, gt_boxes, gt_cls)
            self._accumulate_counts(match, pred_cls, gt_cls)
            self._rows.append(
                self._result_row(
                    sample["img_path"], gt_boxes, gt_cls, pred_xyxy, pred_cls, pred_score, match, self._names
                )
            )
            self._box_rows.extend(
                self._review_box_rows(sample, pred_xyxy, pred_cls, pred_score, gt_boxes, gt_cls, match)
            )
            needed = self._open_error_buckets(match, pred_cls, gt_cls)
            if needed:
                self._save_error_image(
                    dataset,
                    int(sample["index"]),
                    sample["img_path"],
                    pred_xyxy,
                    pred_cls,
                    pred_score,
                    gt_boxes,
                    gt_cls,
                    needed,
                    root,
                )
        except Exception as exc:
            logger.warning("测试样本计分失败，%s", exc)

    def _operating_match(self, pred_xyxy, pred_cls, pred_score, gt_boxes, gt_cls):
        """在工作点置信度和 IoU 上匹配预测框与真值框。"""
        pred_order = np.argsort(-pred_score) if pred_xyxy.shape[0] else None
        return greedy_match_pred_gt_iou(
            pred_xyxy.astype(np.float32),
            pred_cls.astype(np.int32),
            gt_boxes.astype(np.float32),
            gt_cls.astype(np.int32),
            float(self.match_iou_thres),
            pred_order=pred_order,
        )

    def _accumulate_counts(self, match, pred_cls, gt_cls) -> None:
        """按类别累加工作点上的 TP、FP 和 FN。"""
        pred_ok, gt_ok = match
        for class_id, matched in zip(pred_cls.tolist(), pred_ok.tolist()):
            bucket = self._class_counts(int(class_id))
            bucket["tp" if matched else "fp"] += 1
        for class_id, matched in zip(gt_cls.tolist(), gt_ok.tolist()):
            if not matched:
                self._class_counts(int(class_id))["fn"] += 1

    def _class_counts(self, class_id: int) -> dict[str, int]:
        """返回某个类别的计数桶，没有时新建。"""
        if class_id not in self._counts:
            self._counts[class_id] = {"tp": 0, "fp": 0, "fn": 0}
        return self._counts[class_id]

    def _result_row(self, image_path, gt_boxes, gt_cls, pred_xyxy, pred_cls, pred_score, match, names):
        """收成逐图结果表的一行。"""
        pred_ok, gt_ok = match
        num_fp = int((~pred_ok).sum()) if pred_ok.size else 0
        num_fn = int((~gt_ok).sum()) if gt_ok.size else 0
        return {
            "img_path": str(image_path),
            "ground_truth": instances_to_json_str(gt_boxes, gt_cls, names, scores=None),
            "predictions": instances_to_json_str(pred_xyxy, pred_cls, names, scores=pred_score),
            "num_gt": int(gt_boxes.shape[0]),
            "num_pred": int(pred_xyxy.shape[0]),
            "num_fp": num_fp,
            "num_fn": num_fn,
            "match_ok": bool(num_fp == 0 and num_fn == 0),
        }

    def _review_box_rows(
        self,
        sample: Mapping[str, Any],
        pred_xyxy,
        pred_cls,
        pred_score,
        gt_boxes,
        gt_cls,
        match,
    ) -> list[dict[str, Any]]:
        """把一张图的真值框和预测框收成复核表行。坐标还原到原图。"""
        orig_hw = sample.get("orig_hw")
        if orig_hw is None:
            logger.warning("缺少原图尺寸，跳过框级复核行: %s", sample.get("img_path"))
            return []
        pred_yolo = _xyxy_to_orig_yolo(
            pred_xyxy, orig_hw, sample.get("canvas_hw"), sample.get("letterbox")
        )
        gt_yolo = sample.get("gt_yolo")
        if gt_yolo is None or len(gt_yolo) != len(gt_cls):
            gt_yolo = _xyxy_to_orig_yolo(
                gt_boxes, orig_hw, sample.get("canvas_hw"), sample.get("letterbox")
            )
        pred_ok, gt_ok = match
        rows = []
        for index, class_id in enumerate(gt_cls.tolist()):
            rows.append(
                self._review_box_row(
                    sample,
                    "tp" if bool(gt_ok[index]) else "fn",
                    "gt",
                    int(class_id),
                    gt_yolo[index],
                    None,
                    _best_same_class_iou(gt_boxes[index], int(class_id), pred_xyxy, pred_cls),
                    orig_hw,
                )
            )
        for index, class_id in enumerate(pred_cls.tolist()):
            rows.append(
                self._review_box_row(
                    sample,
                    "tp" if bool(pred_ok[index]) else "fp",
                    "pred",
                    int(class_id),
                    pred_yolo[index],
                    float(pred_score[index]),
                    _best_same_class_iou(pred_xyxy[index], int(class_id), gt_boxes, gt_cls),
                    orig_hw,
                )
            )
        return rows

    def _review_box_row(
        self,
        sample: Mapping[str, Any],
        kind: str,
        source: str,
        class_id: int,
        box_yolo,
        confidence: float | None,
        iou: float | None,
        orig_hw: tuple[int, int],
    ) -> dict[str, Any]:
        """收成框级复核表的一行。"""
        orig_h, orig_w = orig_hw
        cx, cy, width, height = (float(box_yolo[i]) for i in range(4))
        return {
            "sample_id": str(sample.get("sample_id") or ""),
            "kind": kind,
            "source": source,
            "class_id": class_id,
            "class_name": _class_name(self._names, class_id),
            "cx": cx,
            "cy": cy,
            "w": width,
            "h": height,
            "confidence": confidence,
            "iou": iou,
            "img_w": orig_w,
            "img_h": orig_h,
        }

    def _open_error_buckets(self, match, pred_cls, gt_cls) -> list[tuple[int, str]]:
        """返回这张图还需要落盘的误检和漏检类别。"""
        pred_ok, gt_ok = match
        needed: list[tuple[int, str]] = []
        seen: set[tuple[int, str]] = set()
        for class_id, matched in zip(pred_cls.tolist(), pred_ok.tolist()):
            key = (int(class_id), "fp")
            if matched or key in seen:
                continue
            if self._saved.get(key, 0) < self.max_per_bucket:
                needed.append(key)
                seen.add(key)
        for class_id, matched in zip(gt_cls.tolist(), gt_ok.tolist()):
            key = (int(class_id), "fn")
            if matched or key in seen:
                continue
            if self._saved.get(key, 0) < self.max_per_bucket:
                needed.append(key)
                seen.add(key)
        return needed

    def _save_error_image(
        self,
        dataset,
        sample_index: int,
        image_path: Path,
        pred_xyxy,
        pred_cls,
        pred_score,
        gt_boxes,
        gt_cls,
        needed: list[tuple[int, str]],
        root: Path,
    ) -> None:
        """画一张对比图，并写入仍有空位的错误桶。"""
        try:
            sample = self._reload_sample(dataset, sample_index)
            image = sample["img_tv_transformed"]
            img_np = dataset.convert_img_from_tensor_to_numpy(image)
            panel = ObjectDetectDataset.draw_target_and_predict_label_on_numpy(
                img_np,
                pred_xyxy.astype(np.float32),
                pred_cls.astype(np.int32),
                gt_boxes.astype(np.float32),
                gt_cls.astype(np.int32),
                class_names=self._names,
                pred_scores=pred_score,
                match_by_iou=True,
                iou_match_threshold=float(self.match_iou_thres),
            )
            for class_id, kind in needed:
                directory = root / "test" / path_component(_class_name(self._names, class_id), replace_space=True) / kind
                cv2.imwrite(str(unique_jpg_path(directory, image_path.stem)), panel)
                self._saved[(class_id, kind)] = self._saved.get((class_id, kind), 0) + 1
        except Exception as exc:
            logger.warning("测试错误图保存失败，%s", exc)

    def _reload_sample(self, dataset, sample_index: int) -> Mapping[str, Any]:
        """按测试集下标重新读出变换后的单张图。"""
        if dataset is None:
            raise RuntimeError("测试集不可用，无法重读错误图")
        net_in, _net_out = dataset[sample_index]
        return net_in


    def _write_test_outputs(self, trainer, root: Path) -> None:
        """分别写出逐图表、指标表、对照表和指标图。一项失败不影响其余项。"""
        try:
            pd.DataFrame(self._rows).to_csv(root / "test_detect_results.csv", index=False)
            logger.info("逐图检测结果已保存到: %s", root / "test_detect_results.csv")
        except Exception as exc:
            logger.warning("逐图检测结果写入失败，%s", exc)
        try:
            pd.DataFrame(self._box_rows).to_csv(root / "test_detect_boxes.csv", index=False)
            logger.info("框级检测结果已保存到: %s", root / "test_detect_boxes.csv")
        except Exception as exc:
            logger.warning("框级检测结果写入失败，%s", exc)
        rows = []
        try:
            rows = self._class_metric_rows()
            pd.DataFrame(rows).to_csv(root / "per_class_metrics.csv", index=False)
            pd.DataFrame([self._summary_row(rows)]).to_csv(root / "test_metric_summary.csv", index=False)
            logger.info("逐类检测指标已保存到: %s", root / "per_class_metrics.csv")
        except Exception as exc:
            logger.warning("检测指标表写入失败，%s", exc)
        try:
            self._write_review_table(trainer, root, rows)
        except Exception as exc:
            logger.warning("检测对照表写入失败，%s", exc)
        try:
            if rows:
                chart = _render_class_metric_chart(rows)
                cv2.imwrite(str(root / "per_class_metrics.png"), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))
        except Exception as exc:
            logger.warning("检测指标图写入失败，%s", exc)

    def _class_metric_rows(self) -> list[dict[str, Any]]:
        """按 AP 降序生成逐类指标行。"""
        ap_by_class, ap50_by_class, map_scores = self._map_by_class()
        class_ids = sorted(set(self._names) | set(self._counts) | set(ap_by_class))
        rows = []
        for class_id in class_ids:
            counts = self._counts.get(class_id, {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            precision = None if tp + fp == 0 else tp / (tp + fp)
            recall = None if tp + fn == 0 else tp / (tp + fn)
            rows.append(
                {
                    "class_id": class_id,
                    "class_name": _class_name(self._names, class_id),
                    "ap": ap_by_class.get(class_id),
                    "ap50": ap50_by_class.get(class_id),
                    "precision": precision,
                    "recall": recall,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
            )
        rows.sort(key=lambda row: (-1.0 if row["ap"] is None else -float(row["ap"]), row["class_name"]))
        self._map_scores = map_scores
        return rows

    def _map_by_class(self) -> tuple[dict[int, float], dict[int, float], dict[str, float]]:
        """从累计的 mAP 统计取出逐类 AP 和整体分数。"""
        empty = {"map": 0.0, "map50": 0.0, "map75": 0.0}
        if self._map_metric is None or not self._map_metric.stats["tp"]:
            return {}, {}, empty
        self._map_metric.process(plot=False)
        ap_by_class: dict[int, float] = {}
        ap50_by_class: dict[int, float] = {}
        for index, class_id in enumerate(self._map_metric.ap_class_index):
            _p, _r, ap50, ap = self._map_metric.class_result(index)
            ap_by_class[int(class_id)] = float(ap)
            ap50_by_class[int(class_id)] = float(ap50)
        scores = {
            "map": float(self._map_metric.box.map),
            "map50": float(self._map_metric.box.map50),
            "map75": float(self._map_metric.box.map75),
        }
        return ap_by_class, ap50_by_class, scores

    def _summary_row(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """汇总整体 mAP 和工作点精确率、召回率。"""
        scores = getattr(self, "_map_scores", {"map": 0.0, "map50": 0.0, "map75": 0.0})
        tp = sum(int(row["tp"]) for row in rows)
        fp = sum(int(row["fp"]) for row in rows)
        fn = sum(int(row["fn"]) for row in rows)
        return {
            "map": scores["map"],
            "map50": scores["map50"],
            "map75": scores["map75"],
            "conf_thres": float(self._selected_conf or self.conf_thres),
            "match_iou_thres": float(self.match_iou_thres),
            "precision": None if tp + fp == 0 else tp / (tp + fp),
            "recall": None if tp + fn == 0 else tp / (tp + fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def _write_review_table(self, trainer, root: Path, rows: list[dict[str, Any]]) -> None:
        """用训练集框数写出类别对照表。读不到训练集时跳过。"""
        datamodule = getattr(trainer, "datamodule", None)
        paths = list(getattr(datamodule, "train_csv_paths", None) or [])
        if not paths:
            logger.warning("没有训练集 CSV，跳过检测对照表")
            return
        counts = self._train_box_counts(paths, getattr(datamodule, "key_map", None))
        review = []
        for row in rows:
            class_id = int(row["class_id"])
            review.append(
                {
                    "class_id": class_id,
                    "class_name": row["class_name"],
                    "train_boxes": int(counts.get(class_id, 0)),
                    "test_instances": int(row["tp"]) + int(row["fn"]),
                    "ap": row["ap"],
                    "ap50": row["ap50"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                }
            )
        pd.DataFrame(review).to_csv(root / "test_class_review.csv", index=False)
        logger.info("检测对照表已保存到: %s", root / "test_class_review.csv")

    def _train_box_counts(self, csv_paths, key_map) -> dict[int, int]:
        """统计训练集各类框数。"""
        counts: dict[int, int] = {}
        for csv_path in csv_paths:
            frame = _read_detect_csv(csv_path, key_map)
            if "object_label_path" not in frame.columns:
                continue
            for label_path in frame["object_label_path"].tolist():
                classes, _boxes = ObjectDetectDataset.read_yolo_detection_labels(str(label_path))
                for class_id in classes.tolist():
                    counts[int(class_id)] = counts.get(int(class_id), 0) + 1
        return counts

