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

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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


class SaveDirCallback(pl.Callback):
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
        self._save_dir_ready = False

    def _root(self, trainer) -> Path | None:
        """解析并创建输出根目录，找不到目录时返回空。"""
        if self._save_dir_ready:
            return self.save_dir
        root = self._configured_save_dir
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
