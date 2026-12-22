# -*- coding: utf-8 -*-
"""
@File    :   ema.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   对检测模型做指数滑动平均，验证和测试时换上影子权重。
"""

from __future__ import annotations

import copy
import math
from typing import Any

import lightning.pytorch as pl
import torch
import torch.nn as nn


class ModelEMACallback(pl.Callback):
    """对 ``pl_module.model`` 做指数滑动平均。

    decay 按更新次数爬升，算法与 Ultralytics ``ModelEMA`` 相同。验证、测试和
    预测时把影子权重换进模型。``fit`` 里的 ``ModelCheckpoint`` 若在
    ``on_validation_end`` 存盘，此时模型仍是 EMA，因为训练权重要到下一个
    ``on_train_batch_start`` 才写回。

    Methods:
        decay_at: 返回某次更新使用的 decay。
        on_fit_start: 复制一份不参与梯度的影子模型。
        on_train_batch_start: 训练步开始前写回训练权重。
        on_train_batch_end: 一次优化步结束后更新影子权重。
        on_validation_start: 验证开始时换上影子权重。
        on_test_start: 测试开始时换上影子权重。
        on_test_end: 测试结束后写回训练权重。
        on_predict_start: 预测开始时换上影子权重。
        on_predict_end: 预测结束后写回训练权重。
        state_dict: 导出更新次数和影子权重。
        load_state_dict: 恢复更新次数和影子权重。

    Attributes:
        decay: 目标 decay。
        tau: decay 爬升的时间常数。
        updates: 已经做过的 EMA 更新次数。
        ema: 影子模型。训练开始前为 ``None``。
    """

    def __init__(self, decay: float = 0.9999, tau: int = 2000) -> None:
        """记下 decay 和爬升常数。

        Args:
            decay: 目标 decay。
            tau: decay 爬升的时间常数。
        """
        super().__init__()
        self.decay = float(decay)
        self.tau = int(tau)
        self.updates = 0
        self.ema: nn.Module | None = None
        self._update_tensors: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._backup: dict[str, torch.Tensor] | None = None
        self._pending: dict[str, Any] | None = None

    def decay_at(self, updates: int) -> float:
        """返回这一次更新使用的 decay。

        Args:
            updates: 已经做过的更新次数。

        Returns:
            ``decay * (1 - exp(-updates / tau))``。
        """
        return self.decay * (1.0 - math.exp(-float(updates) / float(self.tau)))

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """复制一份影子模型，并在有断点时恢复它。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。``model`` 必须是 ``nn.Module``。

        Raises:
            TypeError: ``pl_module.model`` 不是 ``nn.Module``。
        """
        model = getattr(pl_module, "model", None)
        if not isinstance(model, nn.Module):
            raise TypeError("ModelEMACallback 要求 pl_module.model 为 nn.Module")
        self._update_tensors = None
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        if self._pending:
            self.updates = int(self._pending.get("updates", 0))
            ema_state = self._pending.get("ema")
            if ema_state:
                self.ema.load_state_dict(ema_state)
            self._pending = None

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._update_tensors = None

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """训练步开始前把训练权重写回模型。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
            batch: 本 batch 的数据。本回调不读取它。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
        """
        self._restore(pl_module)

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """一次优化步结束后更新影子权重。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。本回调不读取它。
            batch: 本 batch 的数据。本回调不读取它。
            batch_idx: 本 batch 在 epoch 里的下标。
        """
        if trainer.sanity_checking or self.ema is None:
            return
        accumulate = int(getattr(trainer, "accumulate_grad_batches", 1) or 1)
        is_last = bool(getattr(trainer, "is_last_batch", False))
        if accumulate > 1 and (batch_idx + 1) % accumulate != 0 and not is_last:
            return
        self._update(pl_module.model)

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """验证开始时换上影子权重。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
        """
        self._apply_ema(pl_module)

    def on_test_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """测试开始时换上影子权重。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
        """
        self._apply_ema(pl_module)

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """测试结束后写回训练权重。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
        """
        self._restore(pl_module)

    def on_predict_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """预测开始时换上影子权重。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
        """
        self._apply_ema(pl_module)

    def on_predict_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """预测结束后写回训练权重。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。
        """
        self._restore(pl_module)

    def state_dict(self) -> dict[str, Any]:
        """导出更新次数和影子权重。

        Returns:
            ``updates`` 和 ``ema``。影子模型尚未建立时 ``ema`` 为 ``None``。
        """
        return {
            "updates": self.updates,
            "ema": None if self.ema is None else self.ema.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """恢复更新次数和影子权重。

        Args:
            state_dict: :meth:`state_dict` 导出的状态。影子模型尚未建立时先记下，
                等 :meth:`on_fit_start` 再装入。
        """
        self._update_tensors = None
        if self.ema is None:
            self._pending = dict(state_dict)
            return
        self.updates = int(state_dict.get("updates", 0))
        ema_state = state_dict.get("ema")
        if ema_state:
            self.ema.load_state_dict(ema_state)

    @torch.no_grad()
    def _update(self, model: nn.Module) -> None:
        """用当前训练权重更新影子模型里的浮点参数。"""
        assert self.ema is not None
        self.updates += 1
        decay = self.decay_at(self.updates)
        if self._update_tensors is None:
            # 首次更新时模型已完成设备和内存布局转换，缓存参数及浮点缓冲区引用。
            model_state = model.state_dict(keep_vars=True)
            ema_state = self.ema.state_dict(keep_vars=True)
            keys = [key for key, value in ema_state.items() if value.is_floating_point()]
            self._update_tensors = (
                [ema_state[key] for key in keys],
                [model_state[key] for key in keys],
            )
        ema_values, model_values = self._update_tensors
        if ema_values:
            torch._foreach_lerp_(ema_values, model_values, 1.0 - decay)

    def _apply_ema(self, pl_module: pl.LightningModule) -> None:
        """备份训练权重并把影子权重装进模型，已经换过时不再重复。"""
        if self.ema is None or self._backup is not None:
            return
        source = pl_module.model
        self._backup = {key: tensor.detach().clone() for key, tensor in source.state_dict().items()}
        source.load_state_dict(self.ema.state_dict())

    def _restore(self, pl_module: pl.LightningModule) -> None:
        """把备份的训练权重写回模型，没有备份时什么都不做。"""
        if self._backup is None:
            return
        pl_module.model.load_state_dict(self._backup)
        self._update_tensors = None
        self._backup = None
