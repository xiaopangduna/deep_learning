# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   图像分类的样本分布、验证可视化、增强落盘、测试评估和预测落盘。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import cv2
import lightning.pytorch as pl
import numpy as np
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
from ..utils.batch import batch_image_count, net_in_sample
from ..utils.box_crop_distribution import (
    MAX_CHART_CLASSES,
    class_distribution_frame,
    format_distribution_report,
    geometry_summary_frame,
    render_class_distribution_chart,
    split_summary_frame,
    summarize_kept_dataset,
)
from ..utils.classification import (
    class_names_for_ids,
    classification_tables,
    confusion_counts,
)
from ..utils.detection_csv import (
    score_map_by_detection_id,
    score_map_for_sample_table,
    write_expanded_csvs_by_detection_id,
    write_expanded_csvs_for_sample_table,
)
from ..utils.image import convert_img_from_numpy_to_tensor_uint8
from ..utils.io import (
    format_optional_float,
    path_component,
    unique_jpg_path,
    write_rows_csv,
)
from ..utils.plot import (
    draw_error_pair_border,
    error_pair_bgr,
    error_pair_dirname,
    write_confusion_matrix_png,
)
from ..utils.rng import preserve_rng, sample_indices, seed_rng


logger = logging.getLogger(__name__)

_CLASS_PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")
_CLASS_PRED_SAVE_COLUMNS = (*_CLASS_PRED_COLUMNS, "save_path")
_SPLIT_DATASETS = {
    "train": "train_dataset",
    "val": "val_dataset",
    "test": "test_dataset",
    "predict": "pred_dataset",
}


def _loader_dataset(loader):
    """取出 dataloader 上的 dataset，列表时取第一个。"""
    if loader is None:
        return None
    if isinstance(loader, (list, tuple)):
        loader = loader[0] if loader else None
    return getattr(loader, "dataset", None)


def _command_is_fit(trainer) -> bool:
    """根据 ``state.fn`` 判断这次入口是不是 ``fit``。"""
    state = getattr(trainer, "state", None)
    fn = getattr(state, "fn", None)
    if fn is None:
        return False
    return getattr(fn, "value", fn) == "fit"


class SaveImageClassifierDistributionCallback(SaveDirCallback):
    """把筛完后的分类样本分布写到本次日志目录。

    统计已经建好的样本表，不再重跑过滤。``fit`` 写训练集和验证集；
    单独的 ``validate``、``test``、``predict`` 写对应划分。``fit`` 里每个
    epoch 的验证会进 ``on_validation_start``，此时跳过。背景行每个 epoch
    会重抽位置，但类别人数不变，所以只在开始时统计一次。不进 TensorBoard。

    Methods:
        on_fit_start: 训练开始时写训练集和验证集分布。
        on_validation_start: 单独验证开始时写验证集分布。
        on_test_start: 测试开始时写测试集分布。
        on_predict_start: 预测开始时写预测集规模和框几何。

    Note:
        ``save_dir`` 为空时用 ``trainer.log_dir``。文件是
        ``split_summary.csv``、``class_distribution.csv``、``box_geometry.csv``、
        ``class_distribution.png`` 和 ``data_distribution.txt``。
        类别超过 30 时跳过柱状图。预测集没有类别列时不写类别表。
        只在 rank 0 写盘。失败时记下日志，不中断训练。
    """

    def __init__(self, save_dir: str | None = None) -> None:
        """记下输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
        """
        super().__init__(save_dir)

    def on_fit_start(self, trainer, pl_module) -> None:
        """训练开始时写训练集和验证集分布。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._write(trainer, ("train", "val"))

    def on_validation_start(self, trainer, pl_module) -> None:
        """单独验证开始时写验证集分布。``fit`` 里的验证跳过。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if _command_is_fit(trainer):
            return
        self._write(trainer, ("val",))

    def on_test_start(self, trainer, pl_module) -> None:
        """测试开始时写测试集分布。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._write(trainer, ("test",))

    def on_predict_start(self, trainer, pl_module) -> None:
        """预测开始时写预测集规模和框几何。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._write(trainer, ("predict",))

    def _write(self, trainer, splits: tuple[str, ...]) -> None:
        """在 rank 0 上汇总指定划分并落盘。"""
        if not is_rank_zero(trainer):
            return
        root = self._root(trainer)
        if root is None:
            logger.warning("样本分布跳过，没有输出目录")
            return
        try:
            records = self._collect_records(trainer, splits)
            if not records:
                logger.warning("样本分布跳过，没有可用数据集")
                return
            self._write_outputs(root, records)
        except Exception as exc:
            logger.warning("样本分布落盘失败，%s", exc)

    def _collect_records(self, trainer, splits: tuple[str, ...]) -> list[dict[str, Any]]:
        """取出已经建好的划分数据集并汇总。"""
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return []
        records: list[dict[str, Any]] = []
        for split in splits:
            dataset = getattr(datamodule, _SPLIT_DATASETS[split], None)
            if dataset is None or getattr(dataset, "sample_path_table", None) is None:
                continue
            records.append(summarize_kept_dataset(dataset, split))
        return records

    def _write_outputs(self, root: Path, records: list[dict[str, Any]]) -> None:
        """写出总览、类别表、几何表、柱状图和文本报告。一份失败不影响其余。"""
        report = format_distribution_report({"splits": records})
        self._write_csv(
            root / "split_summary.csv",
            split_summary_frame(records),
            "划分总览已保存到: %s",
        )
        class_frame = class_distribution_frame(records)
        if not class_frame.empty:
            self._write_csv(
                root / "class_distribution.csv",
                class_frame,
                "类别分布已保存到: %s",
            )
            self._write_chart(root, class_frame)
        self._write_csv(
            root / "box_geometry.csv",
            geometry_summary_frame(records),
            "框几何已保存到: %s",
        )
        self._write_report(root / "data_distribution.txt", report)

    def _write_csv(self, path: Path, frame, message: str) -> None:
        """写一张 CSV。失败时记下日志。"""
        try:
            frame.to_csv(path, index=False)
            logger.info(message, path)
        except Exception as exc:
            logger.warning("分布表写入失败 %s，%s", path, exc)

    def _write_chart(self, root: Path, frame) -> None:
        """类别不多时写占比柱状图。"""
        if len(frame) > MAX_CHART_CLASSES:
            logger.info("类别数 %s 超过 %s，跳过分布柱状图", len(frame), MAX_CHART_CLASSES)
            return
        try:
            chart = render_class_distribution_chart(frame)
            if chart is None:
                return
            png_path = root / "class_distribution.png"
            if not cv2.imwrite(str(png_path), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR)):
                logger.warning("分布柱状图写入失败: %s", png_path)
                return
            logger.info("类别分布图已保存到: %s", png_path)
        except Exception as exc:
            logger.warning("分布柱状图落盘失败，%s", exc)

    def _write_report(self, path: Path, report: str) -> None:
        """写文本报告并打到日志。"""
        try:
            path.write_text(report + "\n", encoding="utf-8")
            logger.info("样本分布已保存到: %s", path)
            logger.info("\n%s", report)
        except Exception as exc:
            logger.warning("分布报告写入失败 %s，%s", path, exc)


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
        collate 后的分类 ``net_in``：堆叠图像字典，或旧的逐样本序列。
        TensorBoard tag 是 ``val/sample_classifications``。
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
        """为本 epoch 的验证抽取一个 batch。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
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
        count = min(batch_image_count(net_in), len(pred_ids), len(net_out["class_id"]))
        take = min(self.max_images, count)
        indices = self._rng.sample(range(count), take) if take > 0 else []
        if not indices:
            return

        panels: list[torch.Tensor] = []
        for index in indices:
            class_id_pred = int(pred_ids[index].item())
            img_np = _draw_classification_sample(
                dataset,
                net_in_sample(net_in, index),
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
        batch_transform = getattr(pl_module, "batch_transform_train", None)
        try:
            rows = self._dump_dataset(dataset, directory, batch_transform=batch_transform)
        except Exception as exc:
            logger.warning("增强落盘失败，%s", exc)
            return
        write_rows_csv(directory / "augment_labels.csv", rows, "增强样本已保存到: %s")

    def _dump_dataset(
        self,
        dataset,
        directory: Path,
        *,
        batch_transform=None,
    ) -> list[dict[str, Any]]:
        """抽出训练样本并重复增强，返回标签行。"""
        indices = sample_indices(len(dataset), self.max_samples, self._seed)
        rows: list[dict[str, Any]] = []
        with preserve_rng():
            seed_rng(self._seed)
            for sample_index in indices:
                rows.extend(
                    self._dump_sample(
                        dataset, directory, sample_index, batch_transform=batch_transform
                    )
                )
        return rows

    def _dump_sample(
        self,
        dataset,
        directory: Path,
        sample_index: int,
        *,
        batch_transform=None,
    ) -> list[dict[str, Any]]:
        """把一个训练样本重复增强并落盘。"""
        rows: list[dict[str, Any]] = []
        for repeat in range(self.repeats):
            net_in, net_out = dataset[sample_index]
            if batch_transform is not None:
                net_in = dict(net_in)
                with torch.no_grad():
                    net_in["img_tv_transformed"] = batch_transform(net_in["img_tv_transformed"])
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


class SaveImageClassifierTestEvaluationCallback(SaveDirCallback):
    """测试时写错分图、混淆矩阵、逐类指标和框级分类预测表。

    ``save_dir`` 为 ``None`` 时，按本地 checkpoint 创建独立评估目录；
    无本地 checkpoint 时使用 ``trainer.log_dir``。错分图按
    ``{真值}__{预测}`` 分目录，并带按类别对固定的边框色。逐图 CSV 和
    指标表覆盖全部测试样本。

    Methods:
        on_test_epoch_start: 清空本轮累计的预测和落盘计数。
        on_test_batch_end: 累计真值和预测，并按配置保存样本图。
        on_test_end: 写混淆矩阵、指标表、逐图 CSV 和框级预测表。

    Attributes:
        test_only_save_mistake: 为真时只保存预测错误的样本图。
        max_per_pair: 每个真值-预测目录最多保存的图片数。默认 8。为空时不限制。
        save_dir_test: 测试图片目录。尚未准备时为 ``None``。
        csv_table_test: 逐图测试结果。

    Note:
        框级测试表带 ``detection_id`` 时，另按原表复制一份，追加
        ``pred_class_id``、``pred_class_name``、``pred_confidence``。
        没跑到的框这三列留空。原表不改。整图分类没有 ``detection_id``，
        不写这份表。不保存的样本不还原图像，也不画标签。
        全部产物只写本地，不进 TensorBoard。只处理 0 号测试 dataloader。
        画图或写盘失败时记下日志，继续处理后续样本和表格。
        结束落盘时，指标、逐图 CSV 和框级扩表各自失败，互不影响。
    """

    def __init__(
        self,
        save_dir: str | None = None,
        test_only_save_mistake: bool = True,
        max_per_pair: int | None = 8,
    ) -> None:
        """记下输出目录和错分图的保存范围。

        Args:
            save_dir: 显式输出目录。为 ``None`` 时优先跟随本地 checkpoint。
            test_only_save_mistake: 测试时是否只保存预测错误的样本图。
            max_per_pair: 每个真值-预测目录最多保存的图片数。默认 8。为 ``None`` 时不限制。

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
        self._reset_root()
        self.save_dir_test = None
        self.csv_table_test = []
        self._test_target_ids = []
        self._test_pred_ids = []
        self._saved_pairs = {}
        self._class_score_rows = []
        return super().on_test_epoch_start(trainer, pl_module)

    def _root(self, trainer) -> Path | None:
        if self._save_dir_ready or self._configured_save_dir is not None:
            return super()._root(trainer)
        ckpt_path = getattr(trainer, "ckpt_path", None)
        if not ckpt_path or "://" in str(ckpt_path):
            return super()._root(trainer)
        ckpt = Path(ckpt_path).resolve()
        version_dir = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
        evaluations = version_dir / "evaluations" / ckpt.stem
        evaluations.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(timezone.utc)
        prefix = started_at.strftime("run_%Y%m%d_%H%M%SZ_")
        self.save_dir = Path(mkdtemp(prefix=prefix, dir=evaluations))
        self._save_dir_ready = True
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        manifest = {
            "checkpoint_path": str(ckpt),
            "started_at": started_at.isoformat(),
            "test_csv_paths": [
                str(Path(path).resolve()) for path in (getattr(dataset, "csv_paths", None) or ())
            ],
        }
        try:
            with ckpt.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                manifest.update(
                    checkpoint_size_bytes=stat.st_size,
                    checkpoint_mtime_ns=stat.st_mtime_ns,
                    checkpoint_sha256=digest.hexdigest(),
                )
        except OSError as exc:
            logger.warning("无法读取 checkpoint 指纹：%s", exc)
        try:
            (self.save_dir / "evaluation_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            logger.warning("无法写入测试来源记录：%s", exc)
        logger.info("分类测试评估目录：%s", self.save_dir)
        return self.save_dir

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """累计本 batch 的真值和预测，并按配置保存样本图。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if dataloader_idx != 0 or not is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        if not self._prepare_output_dirs(trainer):
            return
        try:
            parsed = self._parse_test_batch(trainer, outputs, batch)
        except Exception as exc:
            logger.warning("测试 batch 解析失败，%s", exc)
            return
        if parsed is None:
            return
        dataset, net_in, net_out, pred_ids, pred_conf = parsed
        try:
            count = self._test_batch_count(net_in, net_out, pred_ids, pred_conf)
        except Exception as exc:
            logger.warning("测试 batch 长度无法对齐，%s", exc)
            return
        for index in range(count):
            self._record_test_sample(
                dataset, net_in_sample(net_in, index), net_out, pred_ids, pred_conf, index
            )

    def on_test_end(self, trainer, pl_module):
        """写混淆矩阵、逐类指标、逐图 CSV 和框级预测表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer) or not self._prepare_output_dirs(trainer):
            return
        self._write_test_outputs(trainer)

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备测试图片目录，没有输出根目录时返回假。"""
        path = self._prepare_subdir(trainer, "test")
        if path is None:
            return False
        self.save_dir_test = path
        return True

    def _parse_test_batch(self, trainer, outputs: dict[str, Any], batch: Any):
        """取出本 batch 的数据集、输入、标注和预测。缺字段时返回空。"""
        metric_preds = outputs.get("metric_preds")
        if not isinstance(metric_preds, dict):
            return None
        if "pred_ids" not in metric_preds or "pred_conf" not in metric_preds:
            logger.warning("测试输出缺少 pred_ids 或 pred_conf，跳过本 batch")
            return None
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        if dataset is None:
            logger.warning("测试集不可用，跳过本 batch")
            return None
        net_in, net_out = batch
        return dataset, net_in, net_out, metric_preds["pred_ids"], metric_preds["pred_conf"]

    def _test_batch_count(self, net_in, net_out, pred_ids, pred_conf) -> int:
        """按输入、标注和预测的最短长度截齐本 batch。"""
        input_count = batch_image_count(net_in)
        count = min(
            input_count,
            len(pred_ids),
            len(pred_conf),
            len(net_out.get("class_id", [])),
            len(net_out.get("class_name", [])),
        )
        if count < input_count:
            logger.warning(
                "测试 batch 长度不一致，按 %s 条记录，输入 %s 条",
                count,
                input_count,
            )
        return count

    def _record_test_sample(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        net_out: dict[str, Any],
        pred_ids: torch.Tensor,
        pred_conf: torch.Tensor,
        index: int,
    ) -> None:
        """记录一个测试样本的预测。需要落盘时才还原图像并画标签。"""
        try:
            img_path = Path(sample["img_path"])
            class_id = int(net_out["class_id"][index].item())
            class_name = net_out["class_name"][index]
            class_id_pred = int(pred_ids[index].item())
            class_name_pred = dataset.class_name_for_id(class_id_pred)
            confidence_pred = pred_conf[index].item()
        except Exception as exc:
            logger.warning("测试样本预测记录失败，%s", exc)
            return
        is_correct = class_id == class_id_pred
        self._test_target_ids.append(class_id)
        self._test_pred_ids.append(class_id_pred)
        save_path = self._save_test_image_if_needed(
            dataset,
            sample,
            img_path,
            class_id,
            class_name,
            class_id_pred,
            class_name_pred,
            confidence_pred,
            is_correct,
        )
        self._append_test_row(
            img_path,
            class_id,
            class_name,
            class_id_pred,
            class_name_pred,
            confidence_pred,
            save_path,
        )

    def _save_test_image_if_needed(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        img_path: Path,
        class_id: int,
        class_name: str,
        class_id_pred: int,
        class_name_pred: str,
        confidence_pred: float,
        is_correct: bool,
    ) -> str:
        """需要落盘时画图并保存。失败时返回空字符串。"""
        if not self._should_save_test_image(class_name, class_name_pred, is_correct):
            return ""
        try:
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
                img_np = draw_error_pair_border(
                    img_np, error_pair_bgr(class_id, class_id_pred)
                )
            return self._save_test_image(img_path, img_np, class_name, class_name_pred)
        except Exception as exc:
            logger.warning("测试图保存失败，%s", exc)
            return ""

    def _should_save_test_image(
        self,
        class_name: str,
        class_name_pred: str,
        is_correct: bool,
    ) -> bool:
        """按错分开关和每对上限判断这张测试图是否需要保存。"""
        if self.test_only_save_mistake and is_correct:
            return False
        saved = self._saved_pairs.get((class_name, class_name_pred), 0)
        return self.max_per_pair is None or saved < self.max_per_pair

    def _save_test_image(
        self,
        img_path: Path,
        img_np: np.ndarray,
        class_name: str,
        class_name_pred: str,
    ) -> str:
        """把一张测试图写入对应的真值-预测目录。写入失败时返回空字符串。"""
        pair_key = (class_name, class_name_pred)
        saved = self._saved_pairs.get(pair_key, 0)
        pair_dir = self.save_dir_test / error_pair_dirname(class_name, class_name_pred)
        save_path = str(unique_jpg_path(pair_dir, img_path.stem))
        if not cv2.imwrite(save_path, img_np):
            logger.warning("测试图写入失败: %s", save_path)
            return ""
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
    ) -> None:
        """追加一行逐图测试结果，并记下扩表预测。"""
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
        self._class_score_rows.append(
            (
                str(class_id_pred),
                str(class_name_pred),
                format_optional_float(confidence_pred),
            )
        )

    def _write_test_outputs(self, trainer) -> None:
        """写出指标、逐图 CSV 和框级预测表。一份失败不影响其余两份。"""
        if self._test_target_ids:
            try:
                self._write_test_metrics(trainer)
            except Exception as exc:
                logger.warning("测试指标落盘失败，%s", exc)
        if self.csv_table_test:
            try:
                write_rows_csv(
                    self.save_dir / "test_results.csv",
                    self.csv_table_test,
                    "预测结果已保存到: %s",
                )
            except Exception as exc:
                logger.warning("逐图测试结果落盘失败，%s", exc)
        if self._class_score_rows:
            try:
                dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
                _write_expanded_class_prediction_csvs(
                    self.save_dir, dataset, self._class_score_rows
                )
            except Exception as exc:
                logger.warning("框级分类预测表落盘失败，%s", exc)

    def _write_test_metrics(self, trainer) -> None:
        """写混淆矩阵、逐类指标和测试汇总。"""
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        if dataset is None:
            logger.warning("测试集不可用，跳过指标落盘")
            return
        class_names = class_names_for_ids(
            dataset.map_class_id_to_class_name,
            self._test_target_ids,
            self._test_pred_ids,
        )
        counts = confusion_counts(
            self._test_target_ids, self._test_pred_ids, len(class_names)
        )
        matrix_path = self.save_dir / "confusion_matrix.png"
        write_confusion_matrix_png(
            self._test_target_ids,
            self._test_pred_ids,
            class_names,
            matrix_path,
            counts=counts,
        )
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
    """预测时写图片，并按原表复制一份后追加预测列。

    预测没有真值，只画预测标签。图片按预测类分目录，全部保存。
    ``save_dir`` 为 ``None`` 时使用 ``trainer.log_dir``。不进 TensorBoard。

    Methods:
        on_predict_epoch_start: 清空本轮预测累计和落盘状态。
        on_predict_batch_end: 保存本 batch 的预测图并记下结果。
        on_predict_end: 按原预测表复制一份并追加预测列。

    Attributes:
        save_dir_pred: 预测图片目录。尚未准备时为 ``None``。

    Note:
        全部产物只写本地。只处理 0 号预测 dataloader。
        画图或写盘失败时记下日志，继续处理后续样本和表格。
        结果表按原 CSV 复制，追加 ``pred_class_id``、``pred_class_name``、
        ``pred_confidence``、``save_path``。没跑到的行这四列留空。原表不改。
        有 ``detection_id`` 时按框对齐，否则按图像路径和框对齐。
    """

    def __init__(self, save_dir: str | None = None) -> None:
        """记下输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
        """
        super().__init__(save_dir)
        self.save_dir_pred: Path | None = None
        self._class_score_rows: list[tuple[str, str, str, str]] = []

    def on_predict_epoch_start(self, trainer, pl_module):
        """清空本轮预测累计和落盘状态。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._class_score_rows = []
        self.save_dir_pred = None
        self._reset_root()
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
        if dataloader_idx != 0 or not is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        if not self._prepare_output_dirs(trainer):
            return
        try:
            parsed = self._parse_predict_batch(trainer, outputs, batch)
        except Exception as exc:
            logger.warning("预测 batch 解析失败，%s", exc)
            return
        if parsed is None:
            return
        dataset, net_in, pred_ids, pred_conf = parsed
        try:
            count = self._predict_batch_count(net_in, pred_ids, pred_conf)
        except Exception as exc:
            logger.warning("预测 batch 长度无法对齐，%s", exc)
            return
        for index in range(count):
            self._record_predict_sample(
                dataset, net_in_sample(net_in, index), pred_ids, pred_conf, index
            )

    def on_predict_end(self, trainer, pl_module):
        """按原预测表复制一份并追加预测列。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not is_rank_zero(trainer) or not self._prepare_output_dirs(trainer):
            return
        self._write_predict_outputs(trainer)

    def _prepare_output_dirs(self, trainer) -> bool:
        """准备预测图片目录，没有输出根目录时返回假。"""
        path = self._prepare_subdir(trainer, "predict")
        if path is None:
            return False
        self.save_dir_pred = path
        return True

    def _parse_predict_batch(self, trainer, outputs: dict[str, Any], batch: Any):
        """取出本 batch 的数据集、输入和预测。缺字段时返回空。"""
        metric_preds = outputs.get("metric_preds")
        if not isinstance(metric_preds, dict):
            return None
        if "pred_ids" not in metric_preds or "pred_conf" not in metric_preds:
            logger.warning("预测输出缺少 pred_ids 或 pred_conf，跳过本 batch")
            return None
        dataset = _loader_dataset(getattr(trainer, "predict_dataloaders", None))
        if dataset is None:
            logger.warning("预测集不可用，跳过本 batch")
            return None
        net_in, _net_out = batch
        return dataset, net_in, metric_preds["pred_ids"], metric_preds["pred_conf"]

    def _predict_batch_count(self, net_in, pred_ids, pred_conf) -> int:
        """按输入和预测的最短长度截齐本 batch。"""
        input_count = batch_image_count(net_in)
        count = min(input_count, len(pred_ids), len(pred_conf))
        if count < input_count:
            logger.warning(
                "预测 batch 长度不一致，按 %s 条记录，输入 %s 条",
                count,
                input_count,
            )
        return count

    def _record_predict_sample(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        pred_ids: torch.Tensor,
        pred_conf: torch.Tensor,
        index: int,
    ) -> None:
        """记录一个预测样本。画图失败时仍记下预测列。"""
        try:
            img_path = Path(sample["img_path"])
            class_id_pred = int(pred_ids[index].item())
            class_name_pred = dataset.class_name_for_id(class_id_pred)
            confidence_pred = pred_conf[index].item()
        except Exception as exc:
            logger.warning("预测样本记录失败，%s", exc)
            self._class_score_rows.append(("", "", "", ""))
            return
        save_path = self._save_predict_image(
            dataset,
            sample,
            img_path,
            class_id_pred,
            class_name_pred,
            confidence_pred,
        )
        self._class_score_rows.append(
            (
                str(class_id_pred),
                str(class_name_pred),
                format_optional_float(confidence_pred),
                save_path,
            )
        )

    def _save_predict_image(
        self,
        dataset: ImageClassifierDataset,
        sample: dict[str, Any],
        img_path: Path,
        class_id_pred: int,
        class_name_pred: str,
        confidence_pred: float,
    ) -> str:
        """画一张预测图并写入预测类目录。失败时返回空字符串。"""
        try:
            img_np = _draw_classification_sample(
                dataset,
                sample,
                class_name_pred=class_name_pred,
                class_id_pred=class_id_pred,
                class_id_conf=confidence_pred,
            )
            directory = self.save_dir_pred / path_component(class_name_pred)
            save_path = str(unique_jpg_path(directory, img_path.stem))
            if not cv2.imwrite(save_path, img_np):
                logger.warning("预测图写入失败: %s", save_path)
                return ""
            return save_path
        except Exception as exc:
            logger.warning("预测图保存失败，%s", exc)
            return ""

    def _write_predict_outputs(self, trainer) -> None:
        """按原预测表复制一份并追加预测列。"""
        if self._class_score_rows:
            try:
                dataset = _loader_dataset(getattr(trainer, "predict_dataloaders", None))
                _write_expanded_predict_csvs(
                    self.save_dir, dataset, self._class_score_rows
                )
            except Exception as exc:
                logger.warning("预测结果表落盘失败，%s", exc)
        if self.save_dir_pred is not None:
            logger.info("预测图片已保存到: %s", self.save_dir_pred)


def _write_expanded_predict_csvs(
    root: Path,
    dataset,
    score_rows: list[tuple[str, str, str, str]],
) -> None:
    """按原预测表复制一份并追加预测列和保存路径，原表不改。"""
    table = getattr(dataset, "sample_path_table", None)
    csv_paths = [Path(path) for path in (getattr(dataset, "csv_paths", []) or [])]
    if table is None or not csv_paths:
        logger.warning("预测集没有原表，跳过预测结果表")
        return
    aligned = score_map_for_sample_table(table, score_rows, log_label="预测结果表")
    if aligned is None:
        return
    match_by, scored = aligned

    def fill_row(row: dict[str, str], scores: tuple[str, str, str, str] | None) -> None:
        """把一类预测和保存路径写进扩表行，没有预测时留空。"""
        for index, column in enumerate(_CLASS_PRED_SAVE_COLUMNS):
            row[column] = "" if scores is None else scores[index]

    write_expanded_csvs_for_sample_table(
        root,
        csv_paths,
        scored,
        _CLASS_PRED_SAVE_COLUMNS,
        fill_row,
        match_by=match_by,
        key_map=getattr(dataset, "key_map", None),
        log_label="预测结果表",
    )


def _write_expanded_class_prediction_csvs(
    root: Path,
    dataset,
    score_rows: list[tuple[str, str, str]],
) -> None:
    """按原表复制一份并追加独占类别预测，原表不改。"""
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
