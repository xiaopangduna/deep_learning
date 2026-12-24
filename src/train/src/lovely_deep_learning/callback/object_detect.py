# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   目标检测的训练可视化，以及测试和预测落盘。
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Mapping

import cv2
import lightning.pytorch as pl
import numpy as np
import torch
from torchvision.utils import make_grid

from .common import create_checkpoint_archive, finite_batch_count, is_rank_zero
from ..dataset.object_detect import ObjectDetectDataset
from ..utils.batch import batch_image_count, net_in_sample, stack_batch_images
from ..utils.box import (
    boxes_layout_to_xyxy_numpy,
    greedy_match_pred_gt_iou,
    metric_pred_item_to_xyxy_cls_score_numpy,
)
from ..utils.image import convert_img_from_numpy_to_tensor_uint8
from ..utils.io import (
    instances_to_json_str,
    write_row_dicts_to_csv_path_skip_if_empty,
)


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


class SaveObjectDetectTestPredictVisualizationCallback(pl.Callback):
    """把测试和预测的检测图与结果表写到本地。

    ``save_dir`` 为空时默认不写入。启用 `auto_archive` 后跟随本地 checkpoint。
    ``test_only_save_mistake`` 为真时只保存匹配失败的图，CSV 仍记录全部样本。

    Methods:
        on_test_epoch_start: 清空本轮测试结果表。
        on_test_batch_end: 匹配本 batch 的预测和真值，并按配置保存对比图。
        on_test_end: 写出 ``test_results.csv``。
        on_predict_epoch_start: 清空本轮预测结果表。
        on_predict_batch_end: 保存本 batch 的预测框图片。
        on_predict_end: 写出 ``prediction_results.csv``。

    Attributes:
        test_only_save_mistake: 为真时只保存匹配失败的测试图。
        conf_thres: 可视化和 CSV 保留预测的置信度阈值。
        match_iou_thres: 测试阶段 IoU 匹配和配色的阈值。
        save_dir: 输出根目录。为空时不写入。
        save_dir_test: 测试图片目录。
        save_dir_pred: 预测图片目录。
        csv_table_test: 逐图测试结果。
        csv_table_pred: 逐图预测结果。
    """

    def __init__(
        self,
        save_dir: str | None = None,
        test_only_save_mistake: bool = True,
        conf_thres: float = 0.25,
        match_iou_thres: float = 0.5,
        auto_archive: bool = False,
    ):
        """记下输出目录、错分开关和匹配阈值。

        Args:
            save_dir: 显式写入根目录。
            auto_archive: 未指定目录时，按本地 checkpoint 自动归档。
            test_only_save_mistake: 测试时是否只保存预测和真值不完全匹配的样本图。
            conf_thres: 可视化和 CSV 中保留预测的置信度阈值。
            match_iou_thres: 测试阶段 IoU 匹配与配色的阈值。
        """
        super().__init__()
        self.test_only_save_mistake = test_only_save_mistake
        self.conf_thres = conf_thres
        self.match_iou_thres = match_iou_thres
        self.save_dir = Path(save_dir) if save_dir else None
        self._archive_enabled = auto_archive and self.save_dir is None
        self.save_dir_test = None
        self.save_dir_pred = None
        self.csv_table_test: list = []
        self.csv_table_pred: list = []
        if self.save_dir is not None:
            self.save_dir_test = self.save_dir / "test"
            self.save_dir_pred = self.save_dir / "predict"
            os.makedirs(self.save_dir_test, exist_ok=True)
            os.makedirs(self.save_dir_pred, exist_ok=True)

    def _prepare_archive(self, trainer, stage):
        if not self._archive_enabled or not is_rank_zero(trainer):
            return
        self.save_dir = create_checkpoint_archive(trainer, stage)
        self.save_dir_test = None
        self.save_dir_pred = None
        if self.save_dir is not None:
            directory = self.save_dir / stage
            directory.mkdir()
            if stage == "test":
                self.save_dir_test = directory
            else:
                self.save_dir_pred = directory

    def on_test_epoch_start(self, trainer, pl_module):
        """清空本轮测试结果表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self.csv_table_test = []
        self._prepare_archive(trainer, "test")
        return super().on_test_epoch_start(trainer, pl_module)

    def on_test_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        """匹配本 batch 的预测和真值，并按配置保存对比图。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。本回调不读取它。
        """
        if self.save_dir is None or outputs is None:
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ObjectDetectDataset = trainer.test_dataloaders.dataset
        net_in, net_out = batch
        box_fmt = _map_pred_box_format(pl_module)
        images = stack_batch_images(net_in).detach().cpu()
        for index in range(len(metric_preds)):
            self._record_test_sample(
                dataset,
                images[index],
                Path(net_in[index]["img_path"]),
                metric_preds[index],
                _net_out_sample(net_out, index),
                box_fmt,
            )

    def on_test_end(self, trainer, pl_module):
        """写出 ``test_results.csv``。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        if self.save_dir is not None:
            write_row_dicts_to_csv_path_skip_if_empty(
                self.save_dir / "test_results.csv", self.csv_table_test
            )

    def on_predict_epoch_start(self, trainer, pl_module):
        """清空本轮预测结果表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self.csv_table_pred = []
        self._prepare_archive(trainer, "predict")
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
        """保存本 batch 的预测框图片，并记下预测结果。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。本回调不读取它。
        """
        if self.save_dir is None or outputs is None:
            return
        metric_preds = outputs.get("metric_preds")
        if metric_preds is None:
            return
        dataset: ObjectDetectDataset = trainer.predict_dataloaders.dataset
        net_in, _net_out = batch
        box_fmt = _map_pred_box_format(pl_module)
        images = stack_batch_images(net_in).detach().cpu()
        for index in range(len(metric_preds)):
            self._record_predict_sample(
                dataset,
                images[index],
                Path(net_in[index]["img_path"]),
                metric_preds[index],
                box_fmt,
            )

    def on_predict_end(self, trainer, pl_module):
        """写出 ``prediction_results.csv``。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        if self.save_dir is not None:
            write_row_dicts_to_csv_path_skip_if_empty(
                self.save_dir / "prediction_results.csv", self.csv_table_pred
            )

    def _record_test_sample(
        self,
        dataset: ObjectDetectDataset,
        image: torch.Tensor,
        img_path: Path,
        metric_pred: dict[str, Any],
        gt: dict[str, Any],
        box_fmt: str,
    ) -> None:
        """匹配一张图的预测和真值，按配置保存对比图，并追加一行测试结果。"""
        pred_xyxy, pred_cls, pred_score = metric_pred_item_to_xyxy_cls_score_numpy(
            metric_pred, box_fmt, self.conf_thres
        )
        boxes, cls_ids = _gt_xyxy_cls_numpy(gt)
        img_np = dataset.convert_img_from_tensor_to_numpy(image)
        names = dataset.map_class_id_to_class_name or None
        pred_order = np.argsort(-pred_score) if pred_xyxy.shape[0] else None
        pred_ok, gt_ok = greedy_match_pred_gt_iou(
            pred_xyxy.astype(np.float32),
            pred_cls.astype(np.int32),
            boxes.astype(np.float32),
            cls_ids.astype(np.int32),
            float(self.match_iou_thres),
            pred_order=pred_order,
        )
        is_match = bool(np.all(pred_ok) and np.all(gt_ok))
        img_out = ObjectDetectDataset.draw_target_and_predict_label_on_numpy(
            img_np,
            pred_xyxy.astype(np.float32),
            pred_cls.astype(np.int32),
            boxes.astype(np.float32),
            cls_ids.astype(np.int32),
            class_names=names,
            pred_scores=pred_score,
            match_by_iou=True,
            iou_match_threshold=float(self.match_iou_thres),
            cached_match=(pred_ok, gt_ok),
        )
        save_path = self.save_dir_test / (img_path.stem + ".jpg")
        if not (self.test_only_save_mistake and is_match):
            cv2.imwrite(str(save_path), img_out)
        self.csv_table_test.append(
            {
                "img_path": str(img_path),
                "ground_truth": instances_to_json_str(
                    boxes.astype(np.float32),
                    cls_ids.astype(np.int32),
                    names,
                    scores=None,
                ),
                "predictions": instances_to_json_str(
                    pred_xyxy, pred_cls, names, scores=pred_score
                ),
                "num_gt": int(boxes.shape[0]),
                "num_pred": int(pred_xyxy.shape[0]),
                "match_ok": bool(is_match),
                "save_path": str(save_path),
            }
        )

    def _record_predict_sample(
        self,
        dataset: ObjectDetectDataset,
        image: torch.Tensor,
        img_path: Path,
        metric_pred: dict[str, Any],
        box_fmt: str,
    ) -> None:
        """画一张预测框图，并追加一行预测结果。"""
        pred_xyxy, pred_cls, pred_score = metric_pred_item_to_xyxy_cls_score_numpy(
            metric_pred, box_fmt, self.conf_thres
        )
        img_np = dataset.convert_img_from_tensor_to_numpy(image)
        names = dataset.map_class_id_to_class_name or None
        img_out = ObjectDetectDataset.draw_label_on_numpy(
            img_np.copy(),
            pred_xyxy,
            pred_cls,
            class_names=names,
            colors=[(0, 0, 255)],
        )
        save_path = self.save_dir_pred / (img_path.stem + ".jpg")
        cv2.imwrite(str(save_path), img_out)
        self.csv_table_pred.append(
            {
                "img_path": str(img_path),
                "predictions": instances_to_json_str(
                    pred_xyxy, pred_cls, names, scores=pred_score
                ),
                "num_pred": int(pred_xyxy.shape[0]),
                "save_path": str(save_path),
            }
        )
