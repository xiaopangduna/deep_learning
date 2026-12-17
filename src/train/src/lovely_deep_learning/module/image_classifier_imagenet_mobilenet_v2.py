# -*- coding: utf-8 -*-
"""
@File    :   image_classifier_imagenet_mobilenet_v2.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   ImageNet 上 MobileNetV2 的分类训练模块。
"""

from typing import Any

import torch
from lightning.pytorch.cli import instantiate_class
from torch.optim.lr_scheduler import LRScheduler

from lovely_deep_learning.model.structure_net import _class_path_cfg

from .image_classifier import ImageClassifierModule


class ImageClassifierImageNetMobileNetV2Module(ImageClassifierModule):
    """ImageNet 上复现 MobileNetV2 时使用的分类训练模块。

    优化器仍由 YAML 的 optimizer_cfg 实例化。该模型的学习率调度是先线性热身再余弦衰减，
    SequentialLR 的每个子调度器都要绑到同一个优化器。训练、验证和测试沿用图像分类模块。

    Methods:
        configure_optimizers: 实例化优化器，并把嵌套学习率调度绑到这个优化器。

    Note:
        换一个模型、构造步骤不同时另写模块。不要把这套绑定放回 BaseModule。
        只有 ReduceLROnPlateau 才写入 monitor，监控 train_loss。
    """

    def configure_optimizers(self):
        """实例化优化器，并把 SequentialLR、ChainedScheduler 的子调度器绑到它。

        优化范围是本模块全部 requires_grad 参数。调度按 epoch 调用 step。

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
