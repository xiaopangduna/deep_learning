# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   目标检测的 LightningModule，含 YOLO 优化与 Conv+BN 合并。
"""

from __future__ import annotations

from typing import Any

import torch

from lovely_deep_learning.model.structure_net import _class_path_cfg

from .base import BaseModule
from .yolo_optim import (
    apply_yolo_warmup,
    build_musgd_param_groups,
    full_epoch_batches,
    split_yolo_param_groups,
    yolo_linear_lf,
    yolo_nbs_accumulate,
)


def standalone_eval_should_fuse(trainer: Any) -> bool:
    """判断这次运行能不能合并 Conv 与 BN。

    fit、tuning、sanity check 以及正在训练时不能合并。
    合并会换掉优化器还握着的参数，主干不再更新。

    Args:
        trainer: Lightning Trainer。为空时不能合并。

    Returns:
        独立 validate、test、predict 时为 True。
    """
    if trainer is None:
        return False
    # Trainer 没有 fitting 属性，用 state.fn 判断是不是正在 fit。
    fn = getattr(getattr(trainer, "state", None), "fn", None)
    fn_val = getattr(fn, "value", fn)
    if fn_val in {"fit", "tuning"}:
        return False
    if getattr(trainer, "sanity_checking", False) or getattr(trainer, "training", False):
        return False
    return True


class ObjectDetectModule(BaseModule):
    """检测训练模块。

    训练步只记损失，不解码，也不算 mAP。
    yolo_param_groups 打开时用 YOLO 的参数分组、线性衰减和热身。
    分类头学习率乘 head_lr_gain。

    Methods:
        configure_optimizers: SGD 三组或 MuSGD，线性 lrf 按 epoch 衰减。
        on_train_batch_start: 热身阶段插值学习率和动量。
        configure_gradient_clipping: YOLO 分组时按官方默认裁剪梯度范数。
        training_step: 记录未缩放的 train_loss，返回值乘梯度累积步数。
        on_validation_start: 独立验证时合并 Conv 与 BN，并同步 channels_last。
        validation_step: 记录 val_loss，并记下 box、cls、dfl。
        on_validation_epoch_end: 记录验证 mAP 等分数。
        on_test_start: 独立测试时合并 Conv 与 BN，并同步 channels_last。
        test_step: 记录 test_loss，并记下 box、cls、dfl。
        on_test_epoch_end: 记录测试 mAP 等分数。

    Attributes:
        yolo_param_groups: 为 True 时使用 YOLO 参数分组、热身和线性衰减。
        warmup_epochs: 热身轮数。
        warmup_bias_lr: bias 组热身起始学习率。
        warmup_momentum: 热身起始动量。
        lrf: 线性衰减的最终学习率系数。
        head_lr_gain: 分类头学习率相对基础学习率的倍数。
        grad_clip_norm: YOLO 分组时默认的梯度范数上限。

    Note:
        train_loss 记未缩放值。返回给 Lightning 的 loss 乘 accumulate_grad_batches，
        因为自动优化会再把 loss 除以累积步数。
        fit 中的验证不合并 Conv 与 BN。
    """

    def __init__(
        self,
        yolo_param_groups: bool = False,
        warmup_epochs: float = 3.0,
        warmup_bias_lr: float = 0.1,
        warmup_momentum: float = 0.8,
        lrf: float = 0.01,
        head_lr_gain: float = 3.0,
        nbs: int = 64,
        grad_clip_norm: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """记下检测侧的参数分组和热身参数。

        Args:
            yolo_param_groups: 为 True 时使用 YOLO 参数分组、热身和线性衰减。
            warmup_epochs: 热身轮数。按一整轮的 batch 数换算步数，至少 100 步。
            warmup_bias_lr: bias 组热身起始学习率。
            warmup_momentum: 热身起始动量。
            lrf: 线性衰减结束时的学习率系数。
            head_lr_gain: MuSGD 分类头学习率相对基础学习率的倍数。
            nbs: 名义 batch。按官方公式计算梯度累积，并缩放权重衰减。
            grad_clip_norm: YOLO 分组时的梯度范数上限，官方为 10。0 表示不裁剪。
            **kwargs: 交给 BaseModule，包括 model_cfg、optimizer_cfg、lr_scheduler_cfg、损失、后处理、指标和 channels_last。
        """
        super().__init__(**kwargs)
        self.yolo_param_groups = bool(yolo_param_groups)
        self.warmup_epochs = float(warmup_epochs)
        self.warmup_bias_lr = float(warmup_bias_lr)
        self.warmup_momentum = float(warmup_momentum)
        self.lrf = float(lrf)
        self.head_lr_gain = float(head_lr_gain)
        self.nbs = int(nbs)
        self.grad_clip_norm = float(grad_clip_norm)
        # 热身会改写参数组里的 momentum，目标值单独保存。
        self._yolo_momentum: float | None = None
        # configure_optimizers 会按 trainer.max_epochs 重算。这里先按 500 轮占位。
        self._yolo_lf = yolo_linear_lf(500, self.lrf)

    def configure_optimizers(self):
        """SGD 三组，或 MuSGD。线性 lrf 按 epoch 衰减。

        channels_last 且当前设备为 CUDA 时，先把权重转成 NHWC。
        yolo_param_groups 为 False 时走基类配置。

        Returns:
            Lightning 所需的 optimizer 与 lr_scheduler 配置。

        Raises:
            TypeError: 打开分组后 optimizer 不是 class_path 配置。
            RuntimeError: SGD 分组里没有 bias。
        """
        # 权重先转成 NHWC，再交给优化器，避免优化器握着旧参数。
        self._apply_channels_last()
        if not self.yolo_param_groups:
            return super().configure_optimizers()
        parsed = _class_path_cfg(self.optimizer_cfg)
        if parsed is None:
            raise TypeError("yolo_param_groups 需要 YAML optimizer_cfg 为 class_path 配置")
        args = dict(parsed.get("init_args") or {})
        lr = float(args.get("lr", 0.01))
        momentum = float(args.get("momentum", 0.937))
        self._yolo_momentum = momentum
        nesterov = bool(args.get("nesterov", True))
        decay = float(args.get("weight_decay", 5.0e-4))
        decay = self._apply_nbs(decay)
        class_name = str(parsed.get("class_path", "")).rsplit(".", 1)[-1]
        # MuSGD 的分类头学习率乘 head_lr_gain。SGD 的第 0 组是不衰减的 bias。
        if class_name == "MuSGD":
            from lovely_deep_learning.optim.musgd import MuSGD

            groups = build_musgd_param_groups(
                self,
                lr=lr,
                momentum=momentum,
                weight_decay=decay,
                nesterov=nesterov,
                head_lr_gain=self.head_lr_gain,
            )
            optimizer = MuSGD(
                groups,
                muon=float(args.get("muon", 0.2)),
                sgd=float(args.get("sgd", 1.0)),
            )
        else:
            g0, g1, g2 = split_yolo_param_groups(self)
            if not g2:
                raise RuntimeError("YOLO 参数分组未找到 bias，无法作为 pg0")
            optimizer = torch.optim.SGD(
                g2, lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=0.0
            )
            optimizer.add_param_group({"params": g0, "weight_decay": decay})
            if g1:
                optimizer.add_param_group({"params": g1, "weight_decay": 0.0})
        # 线性衰减按 trainer.max_epochs。还没有 trainer 时按 500 轮。
        epochs = 500
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            epochs = int(getattr(trainer, "max_epochs", epochs) or epochs)
        self._yolo_lf = yolo_linear_lf(epochs, self.lrf)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=self._yolo_lf)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        """热身阶段按步插值学习率和动量。

        未打开 yolo_param_groups、处于 sanity check，或拿不到一整轮的 batch 数时，不改学习率。

        Args:
            batch: 当前 batch。此处未使用。
            batch_idx: 当前 epoch 内的 batch 序号，用来计算全局步。
        """
        if not self.yolo_param_groups:
            return
        trainer = self.trainer
        if getattr(trainer, "sanity_checking", False):
            return
        # 热身步数按一整轮的 batch 数算，短跑不会把学习率提前升满。
        nb_i = full_epoch_batches(trainer)
        if nb_i is None:
            return
        nw = max(round(self.warmup_epochs * nb_i), 100) if self.warmup_epochs > 0 else -1
        ni = int(batch_idx) + nb_i * int(self.current_epoch)
        opt = self.optimizers()
        if isinstance(opt, (list, tuple)):
            opt = opt[0]
        apply_yolo_warmup(
            opt,
            ni=ni,
            nw=nw,
            epoch=int(self.current_epoch),
            lf=self._yolo_lf,
            warmup_bias_lr=self.warmup_bias_lr,
            warmup_momentum=self.warmup_momentum,
            momentum=(
                self._yolo_momentum
                if self._yolo_momentum is not None
                else float(opt.param_groups[0].get("momentum", 0.937))
            ),
        )

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """YOLO 分组且 Trainer 未指定裁剪时，按 grad_clip_norm 裁剪梯度范数。

        YOLO 损失乘了 batch，梯度范数可达上千。不裁剪时 warmup_bias_lr=0.1 会把分类 bias 推到饱和。
        """
        if self.yolo_param_groups and gradient_clip_val is None and self.grad_clip_norm > 0:
            gradient_clip_val = self.grad_clip_norm
            gradient_clip_algorithm = "norm"
        super().configure_gradient_clipping(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    def training_step(self, batch, batch_idx):
        """记录未缩放的 train_loss，返回给 Lightning 的 loss 乘梯度累积步数。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 loss、metric_preds、net_out 的字典。loss 已乘 accumulate_grad_batches。
            metric_preds 恒为 None。
        """
        loss, metric_preds, net_out, batch_size = self._shared_step(batch, "train")
        self.log(
            "train_loss",
            loss,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        # 自动优化还会再除以累积步数，乘回去才是微批梯度求和。
        acc = int(getattr(self.trainer, "accumulate_grad_batches", 1) or 1)
        self._log_detection_losses("train")
        return {
            "loss": loss * max(acc, 1),
            "metric_preds": metric_preds,
            "net_out": net_out,
        }

    def on_validation_start(self) -> None:
        """独立验证时先合并 Conv 与 BN，再同步 channels_last 权重布局。"""
        self._fuse_for_standalone_eval()
        super().on_validation_start()

    def validation_step(self, batch, batch_idx):
        """记录 val_loss，并记下未乘 batch 的 box、cls、dfl。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 metric_preds、net_out 的字典。
        """
        outputs = super().validation_step(batch, batch_idx)
        self._log_detection_losses("val")
        return outputs

    def on_validation_epoch_end(self) -> None:
        """记录验证集的 mAP 等分数并重置。"""
        metrics = self.metrics.compute("val")
        self._log_detection_scores("val", metrics)
        self.metrics.reset("val")

    def on_test_start(self) -> None:
        """独立测试时先合并 Conv 与 BN，再同步 channels_last 权重布局。"""
        self._fuse_for_standalone_eval()
        super().on_test_start()

    def test_step(self, batch, batch_idx):
        """记录 test_loss，并记下未乘 batch 的 box、cls、dfl。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 metric_preds、net_out 的字典。
        """
        outputs = super().test_step(batch, batch_idx)
        self._log_detection_losses("test")
        return outputs

    def on_test_epoch_end(self) -> None:
        """记录测试集的 mAP 等分数并重置。"""
        metrics = self.metrics.compute("test")
        self._log_detection_scores("test", metrics)
        self.metrics.reset("test")

    def _log_detection_losses(self, stage: str) -> None:
        """记录未乘 batch 的 box、cls、dfl，损失没有这三项时跳过。"""
        items = getattr(self.criterion, "last_items", None)
        if items is None or int(getattr(items, "numel", lambda: 0)()) != 3:
            return
        for name, value in zip(("box", "cls", "dfl"), items.detach().flatten().tolist()):
            self.log(
                f"{stage}_{name}_loss",
                float(value),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )


    def _apply_nbs(self, decay: float) -> float:
        """按 nbs 设置梯度累积，并返回缩放后的权重衰减。

        拿不到训练 batch 时不改累积步数，权重衰减保持原值。
        """
        trainer = getattr(self, "trainer", None)
        datamodule = getattr(trainer, "datamodule", None) if trainer is not None else None
        batch = getattr(datamodule, "batch_size", None)
        if batch is None:
            return float(decay)
        accumulate, scale = yolo_nbs_accumulate(int(batch), self.nbs)
        if trainer is not None:
            trainer.accumulate_grad_batches = int(accumulate)
        return float(decay) * float(scale)

    def _fuse_for_standalone_eval(self) -> None:
        """独立验证或测试时合并 Conv 与 BN，fit 中的验证不合并。"""
        if not standalone_eval_should_fuse(self.trainer):
            return
        for module in self.model.modules():
            if module is self.model:
                continue
            fuse = getattr(module, "fuse", None)
            if callable(fuse):
                fuse()


    def _log_detection_scores(self, stage: str, metrics: dict[str, torch.Tensor]) -> None:
        """把 mAP、map50、precision、recall 和 fitness 写入该阶段日志。"""
        prefix = {"val": "val", "test": "test"}[stage]
        self.log(f"{prefix}_map", metrics["map"], prog_bar=True, on_step=False, on_epoch=True)
        # 验证和测试都显示 map，只有验证再显示 fitness。
        for key, name in (
            ("map_50", "map50"),
            ("precision", "precision"),
            ("recall", "recall"),
            ("fitness", "fitness"),
        ):
            if key not in metrics:
                continue
            self.log(
                f"{prefix}_{name}",
                metrics[key],
                prog_bar=key == "fitness" and stage == "val",
                on_step=False,
                on_epoch=True,
            )
