# -*- coding: utf-8 -*-
"""
@File    :   common.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   回调共用的 rank 判断、batch 数、输出目录和 TensorBoard 写图。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import torch


def is_rank_zero(trainer) -> bool:
    """当前进程是全局 rank 0，训练器没有该属性时按 rank 0 处理。

    Args:
        trainer: 当前训练器。

    Returns:
        是 rank 0 时为真。
    """
    return bool(getattr(trainer, "is_global_zero", True))


def finite_batch_count(num_batches: Any) -> int | None:
    """把 Lightning 的 batch 数收成正整数。

    Args:
        num_batches: Lightning 给出的 batch 数，可能是列表、无穷或空值。

    Returns:
        正整数。0、无穷或空列表时返回 ``None``，表示本 epoch 不记录。
    """
    if isinstance(num_batches, (list, tuple)):
        if not num_batches:
            return None
        num_batches = num_batches[0]
    if isinstance(num_batches, bool) or num_batches is None:
        return None
    if isinstance(num_batches, float) and not math.isfinite(num_batches):
        return None
    if isinstance(num_batches, (int, float)):
        count = int(num_batches)
        return count if count > 0 else None
    return None


def skip_rank_or_sanity(trainer) -> bool:
    """非 rank 0 或正在 sanity check 时跳过记录。

    Args:
        trainer: 当前训练器。

    Returns:
        应当跳过时为真。
    """
    return (not is_rank_zero(trainer)) or bool(getattr(trainer, "sanity_checking", False))


def iter_log_experiments(
    trainer,
    pl_module=None,
    method: str = "add_image",
) -> Iterator[Any]:
    """依次给出训练器上支持指定方法的 experiment。

    Args:
        trainer: 当前训练器。
        pl_module: 当前模块。训练器没有 logger 时再看模块上的 logger。
        method: experiment 需要具备的方法名。

    Yields:
        支持该方法的 experiment。
    """
    loggers = list(getattr(trainer, "loggers", None) or [])
    if not loggers:
        trainer_logger = getattr(trainer, "logger", None)
        if trainer_logger is None and pl_module is not None:
            trainer_logger = getattr(pl_module, "logger", None)
        if trainer_logger is not None:
            loggers = [trainer_logger]
    for trainer_logger in loggers:
        experiment = getattr(trainer_logger, "experiment", None)
        if experiment is not None and hasattr(experiment, method):
            yield experiment


def add_image_to_loggers(
    trainer,
    pl_module,
    tag: str,
    image: torch.Tensor | np.ndarray,
) -> None:
    """把图写入支持 ``add_image`` 的 logger。

    Args:
        trainer: 当前训练器。
        pl_module: 当前模块。
        tag: TensorBoard 标签。
        image: ``CHW`` 张量，或 ``HWC`` RGB 数组。
    """
    tensor = _as_chw_tensor(image)
    step = int(getattr(pl_module, "global_step", 0))
    for experiment in iter_log_experiments(trainer, pl_module):
        experiment.add_image(tag, tensor, global_step=step)


def _as_chw_tensor(image: torch.Tensor | np.ndarray) -> torch.Tensor:
    """把 CHW 张量或 HWC 数组收成 TensorBoard 用的 CHW 张量。"""
    if isinstance(image, torch.Tensor):
        return image
    array = np.ascontiguousarray(image)
    return torch.from_numpy(array).permute(2, 0, 1)


logger = logging.getLogger(__name__)


def checkpoint_root(ckpt: Path) -> Path:
    return ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent


def allocate_archive(ckpt: Path, stage: str) -> Path:
    folders = {"test": "evaluations", "predict": "predictions", "validate": "validations"}
    archive = checkpoint_root(ckpt) / folders[stage] / ckpt.stem
    archive.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%SZ_")
    return Path(mkdtemp(prefix=prefix, dir=archive))


def create_checkpoint_archive(trainer, stage: Literal["test", "predict", "validate"]) -> Path | None:
    """为本地 checkpoint 创建独立运行目录，并记录权重和数据来源。"""
    ckpt_path = getattr(trainer, "ckpt_path", None)
    if not ckpt_path or "://" in str(ckpt_path):
        return None
    ckpt = Path(ckpt_path).resolve()
    root = getattr(trainer, "checkpoint_run_dir", None) or allocate_archive(ckpt, stage)
    started_at = datetime.now(timezone.utc)
    split = "val" if stage == "validate" else stage
    loader = getattr(trainer, f"{split}_dataloaders", None)
    if isinstance(loader, (list, tuple)):
        loader = loader[0] if loader else None
    dataset = getattr(loader, "dataset", None)
    manifest = {
        "checkpoint_path": str(ckpt),
        "started_at": started_at.isoformat(),
        f"{stage}_csv_paths": [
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
        (root / "evaluation_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        logger.warning("无法写入 checkpoint 归档来源记录：%s", exc)
    logger.info("checkpoint 归档目录：%s", root)
    return root


class SaveDirCallback(pl.Callback):
    """把图和表写到 ``save_dir``。省略时用 ``trainer.log_dir``。

    Attributes:
        save_dir: 已经解析出的输出目录。尚未解析时为 ``None``。
    """

    _checkpoint_stage: Literal["test", "predict"] | None = None

    def __init__(self, save_dir: str | None = None) -> None:
        """记下配置的输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时稍后用本次运行的日志目录。
        """
        super().__init__()
        self._configured_save_dir = Path(save_dir) if save_dir else None
        self.save_dir: Path | None = None
        self._save_dir_ready = False

    def _root(self, trainer) -> Path | None:
        """解析并创建输出根目录，找不到目录时返回空。"""
        if self._save_dir_ready:
            return self.save_dir
        root = self._configured_save_dir
        if root is None and self._checkpoint_stage is not None:
            root = getattr(trainer, "checkpoint_run_dir", None) or create_checkpoint_archive(
                trainer, self._checkpoint_stage
            )
        if root is None:
            root = getattr(trainer, "log_dir", None)
            if not root:
                trainer_logger = getattr(trainer, "logger", None)
                root = (
                    getattr(trainer_logger, "log_dir", None)
                    if trainer_logger is not None
                    else None
                )
        self.save_dir = Path(root) if root else None
        self._save_dir_ready = True
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        return self.save_dir

    def _reset_root(self) -> None:
        """允许下一轮重新解析输出目录。"""
        self._save_dir_ready = False
        self.save_dir = None

    def _prepare_subdir(self, trainer, name: str) -> Path | None:
        """在输出根目录下准备子目录，没有根目录时返回空。"""
        root = self._root(trainer)
        if root is None:
            return None
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        return path
