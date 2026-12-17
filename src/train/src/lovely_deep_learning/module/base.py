# -*- coding: utf-8 -*-
"""
@File    :   base.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   分类与检测共用的 LightningModule 基类。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import lightning.pytorch as pl
import torch
from lightning.pytorch.cli import instantiate_class
from torch.optim.lr_scheduler import LRScheduler

from lovely_deep_learning.model.structure_net import StructureNet
from lovely_deep_learning.utils.batch import model_float_images, stack_batch_images


def instantiate_structure_net(model: dict[str, Any]) -> StructureNet:
    """把 YAML 里的 StructureNet 配置实例化。

    exporter、pruner、weight_loader 若是 class_path 配置，先实例化再交给构造函数。
    已经是对象时原样传入。

    Args:
        model: StructureNet 的构造参数。

    Returns:
        可直接挂到 LightningModule 上的网络。

    Raises:
        ValueError: structure 缺少必填字段，或要求加载权重但没有 weight_loader。
    """
    cfg = dict(model)
    for key in ("exporter", "pruner", "weight_loader"):
        parsed = _class_path_cfg(cfg.get(key))
        if parsed is not None:
            cfg[key] = instantiate_class((), parsed)
    return StructureNet(**cfg)


class BaseModule(pl.LightningModule):
    """分类和检测共用的 Lightning 训练模块。

    YAML 经 Lightning CLI 注入网络、优化器、学习率调度、损失、后处理和指标。
    训练、验证、测试走同一套前向和损失。验证和测试再做后处理并更新指标。
    训练是否更新指标由 log_train_metrics 决定。

    Methods:
        configure_optimizers: 实例化优化器，并配上按 epoch 步进的学习率调度。
        forward: 把单张量 batch 交给 StructureNet。
        training_step: 记录 train_loss，并返回损失与后处理结果。
        validation_step: 记录 val_loss，返回后处理结果和标注。
        test_step: 记录 test_loss，返回后处理结果和标注。
        predict_step: 只做后处理，返回 metric_preds。
        export: 按指定格式导出网络，返回产物路径。
        prune: 按 YAML 中的 pruner 剪枝并返回产物路径。

    Attributes:
        optimizer_cfg: 优化器的 class_path 配置。
        lr_scheduler_cfg: 学习率调度的 class_path 配置。
        model: 实例化后的 StructureNet。
        criterion: 损失模块。
        postprocess: 后处理模块。
        metrics: 指标模块。
        log_train_metrics: 训练步是否做后处理并更新指标。

    Note:
        batch 是 (net_in, net_out)。net_in 是每样本字典的元组。
        分类的 net_out 是拼好的 dict，检测的 net_out 是每图字典的元组。
        training_step 返回 loss、metric_preds、net_out。验证和测试不返回 loss。
        predict_step 只返回 metric_preds。训练不算指标时 metric_preds 为 None。
        子类通常只覆写 epoch 结束钩子来记录任务指标。
        export 与 prune 要求 model 为 StructureNet。
    """

    def __init__(
        self,
        model: Dict[str, Any],
        optimizer: dict[str, Any] | None = None,
        lr_scheduler: dict[str, Any] | None = None,
        criterion: Any = None,
        postprocess: Any = None,
        metrics: Any = None,
        log_train_metrics: bool = True,
    ) -> None:
        """校验并挂上 YAML 注入的网络、优化器和训练组件。

        Args:
            model: StructureNet 的构造参数。
            optimizer: 优化器的 class_path 配置。
            lr_scheduler: 学习率调度的 class_path 配置。
            criterion: 损失模块。
            postprocess: 后处理模块。
            metrics: 指标模块。
            log_train_metrics: 为 True 时，训练步也做后处理并更新指标。

        Raises:
            ValueError: model 未配置。
            ValueError: optimizer 未配置。
            ValueError: lr_scheduler 未配置。
            ValueError: criterion 未配置。
            ValueError: postprocess 未配置。
            ValueError: metrics 未配置。
        """
        super().__init__()
        if model is None:
            raise ValueError(
                "`model` config is required in YAML (model.init_args.model / StructureNet)."
            )
        if optimizer is None:
            raise ValueError(
                "`optimizer` config is required in YAML (model.init_args.optimizer)."
            )
        if lr_scheduler is None:
            raise ValueError(
                "`lr_scheduler` config is required in YAML (model.init_args.lr_scheduler)."
            )
        if criterion is None:
            raise ValueError(
                "`criterion` config is required in YAML (model.init_args.criterion)."
            )
        if postprocess is None:
            raise ValueError(
                "`postprocess` config is required in YAML (model.init_args.postprocess)."
            )
        if metrics is None:
            raise ValueError(
                "`metrics` config is required in YAML (model.init_args.metrics)."
            )

        self.optimizer_cfg = optimizer
        self.lr_scheduler_cfg = lr_scheduler
        self.model: StructureNet = instantiate_structure_net(model)
        self.criterion = criterion
        self.postprocess = postprocess
        self.metrics = metrics
        self.log_train_metrics = bool(log_train_metrics)

    def configure_optimizers(self):
        """实例化优化器，并配上按 epoch 步进的学习率调度。

        优化范围是本模块全部 requires_grad 参数。
        SequentialLR 和 LinearLR 按 epoch 调用 step。
        只有 ReduceLROnPlateau 才写入 monitor，监控 train_loss。

        Returns:
            Lightning 所需的 optimizer 与 lr_scheduler 配置。
        """
        optimizer = instantiate_class(
            filter(lambda p: p.requires_grad, self.parameters()),
            self.optimizer_cfg,
        )
        scheduler = _instantiate_lr_scheduler(optimizer, self.lr_scheduler_cfg)
        cfg: dict[str, Any] = {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
        # 只有 plateau 调度器才看监控指标。
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            cfg["lr_scheduler"]["monitor"] = "train_loss"
        return cfg

    def forward(self, x: torch.Tensor) -> Any:
        """把单张量 batch 包成列表后交给 StructureNet。

        Args:
            x: 模型输入。

        Returns:
            StructureNet 的输出。
        """
        return self.model([x])

    def training_step(self, batch, batch_idx):
        """记录 train_loss，并返回损失与后处理结果。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 loss、metric_preds、net_out 的字典。训练不算指标时 metric_preds 为 None。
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
        return {"loss": loss, "metric_preds": metric_preds, "net_out": net_out}

    def validation_step(self, batch, batch_idx):
        """记录 val_loss，返回后处理结果和标注。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 metric_preds、net_out 的字典。loss 不放入返回值。
        """
        loss, metric_preds, net_out, batch_size = self._shared_step(batch, "val")
        self.log(
            "val_loss",
            loss,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return {"metric_preds": metric_preds, "net_out": net_out}

    def test_step(self, batch, batch_idx):
        """记录 test_loss，返回后处理结果和标注。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 metric_preds、net_out 的字典。
        """
        loss, metric_preds, net_out, batch_size = self._shared_step(batch, "test")
        self.log(
            "test_loss",
            loss,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return {"metric_preds": metric_preds, "net_out": net_out}

    def predict_step(self, batch, batch_idx):
        """推理阶段只做后处理。

        Args:
            batch: (net_in, net_out)。net_out 不参与计算。
            batch_idx: 当前 batch 序号。此处未使用。

        Returns:
            含 metric_preds 的字典。
        """
        net_in, _net_out = batch
        imgs = model_float_images(stack_batch_images(net_in))
        with torch.inference_mode():
            preds = self(imgs)
            metric_preds = self.postprocess.run(preds)
        return {"metric_preds": metric_preds}

    def export(
        self,
        ckpt_path: Optional[Union[str, Path]] = None,
        export_format: str = "onnx",
    ) -> str:
        """按指定格式导出网络。

        Args:
            ckpt_path: 权重路径。传入时只把 checkpoint 里 model. 前缀的权重载入 StructureNet。
            export_format: 导出格式，默认 onnx。

        Returns:
            导出产物路径。

        Raises:
            TypeError: model 不是 StructureNet。
        """
        model = getattr(self, "model", None)
        if not isinstance(model, StructureNet):
            raise TypeError(
                f"{type(self).__name__}.export（第一版）要求 `self.model` 为 StructureNet，当前为 {type(model).__name__!r}。"
                "请覆写 export() 或调整模块结构。"
            )
        # 导出时再加载，训练导入本模块时不拉起导出依赖。
        from lovely_deep_learning.export.pipeline import export_dagnet

        return export_dagnet(model, ckpt_path=ckpt_path, export_format=export_format)

    def prune(self, ckpt_path: Optional[Union[str, Path]] = None) -> str:
        """按 YAML 中的 pruner 剪枝并导出。

        Args:
            ckpt_path: 待剪枝的权重路径。

        Returns:
            剪枝产物路径。

        Raises:
            TypeError: model 不是 StructureNet。
            ValueError: 未配置 pruner。
            ValueError: 未传入 ckpt_path。
        """
        if not isinstance(self.model, StructureNet):
            raise TypeError(
                f"{type(self).__name__}.prune 要求 `self.model` 为 StructureNet，当前为 {type(self.model).__name__!r}。"
            )
        if self.model.pruner is None:
            raise ValueError("pruner is None，请在 YAML 中配置 model.init_args.model.pruner。")
        if ckpt_path is None:
            raise ValueError("prune 需要 --ckpt_path。")
        return self.model.pruner.prune(self.model, ckpt_path=ckpt_path)

    def _shared_step(self, batch: Any, stage: str) -> tuple[torch.Tensor, Any, Any, int]:
        """前向并算损失；验证、测试以及打开训练指标时再做后处理，否则 metric_preds 为 None。"""
        net_in, net_out = batch
        imgs = model_float_images(stack_batch_images(net_in))
        batch_size = imgs.shape[0]
        preds = self(imgs)
        loss = self.criterion(preds, net_out=net_out, net_in=net_in)

        metric_preds = None
        # 训练默认不算指标，避免检测侧解码和 NMS。
        if stage != "train" or self.log_train_metrics:
            with torch.inference_mode():
                metric_preds = self.postprocess.run(preds)
                self.metrics.update(stage, metric_preds, net_out)

        return loss, metric_preds, net_out, batch_size


def _class_path_cfg(spec: Any) -> dict[str, Any] | None:
    """把 dict 或 jsonargparse Namespace 收成 class_path 与 init_args，不是这种配置时返回 None。"""
    # dict 和 Namespace 都要先把 init_args 收成普通 dict。
    if isinstance(spec, dict) and "class_path" in spec:
        init_args = spec.get("init_args") or {}
        if hasattr(init_args, "as_dict"):
            init_args = init_args.as_dict()
        return {"class_path": spec["class_path"], "init_args": dict(init_args)}
    class_path = getattr(spec, "class_path", None)
    if not class_path:
        return None
    init_args = getattr(spec, "init_args", None) or {}
    if hasattr(init_args, "as_dict"):
        init_args = init_args.as_dict()
    elif not isinstance(init_args, dict):
        init_args = vars(init_args)
    return {"class_path": str(class_path), "init_args": dict(init_args)}


def _instantiate_lr_scheduler(optimizer: Any, cfg: Any) -> Any:
    """按 class_path 实例化调度器，并把 SequentialLR、ChainedScheduler 的子调度器绑到同一优化器。"""
    parsed = _class_path_cfg(cfg)
    if parsed is None:
        return cfg
    class_path = str(parsed["class_path"])
    init_args = dict(parsed.get("init_args") or {})
    init_args.pop("optimizer", None)
    # 嵌套调度器的每一级都绑同一个优化器。
    if class_path.rsplit(".", 1)[-1] in {"SequentialLR", "ChainedScheduler"}:
        init_args["schedulers"] = [
            _bind_scheduler_to_optimizer(optimizer, sub)
            for sub in init_args.get("schedulers", [])
        ]
    parsed = {"class_path": class_path, "init_args": init_args}
    return instantiate_class(optimizer, parsed)


def _bind_scheduler_to_optimizer(optimizer: Any, spec: Any) -> Any:
    """把调度器配置或已实例化的子调度器绑到同一个优化器。"""
    cfg = _class_path_cfg(spec)
    if cfg is not None:
        return _instantiate_lr_scheduler(optimizer, cfg)
    if isinstance(spec, LRScheduler):
        # 已实例化的子调度器按这些构造参数重新绑到优化器。
        kwargs: dict[str, Any] = {}
        for key in (
            "start_factor",
            "end_factor",
            "total_iters",
            "gamma",
            "last_epoch",
            "milestones",
            "T_max",
            "eta_min",
        ):
            if hasattr(spec, key):
                kwargs[key] = getattr(spec, key)
        return type(spec)(optimizer, **kwargs)
    raise TypeError(f"无法为优化器绑定学习率调度器，收到 {type(spec)!r}")
