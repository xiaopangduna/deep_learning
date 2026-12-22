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

from lovely_deep_learning.model.structure_net import StructureNet, instantiate_structure_net
from lovely_deep_learning.utils.batch import model_float_images, stack_batch_images


class BaseModule(pl.LightningModule):
    """分类和检测共用的 Lightning 训练模块。

    YAML 经 Lightning CLI 注入网络、优化器、学习率调度、损失、后处理和指标。
    训练、验证、测试走同一套前向和损失。只有验证和测试做后处理并更新指标。

    Methods:
        configure_optimizers: 按 class_path 实例化单个优化器和单个学习率调度。
        on_train_epoch_start: 取 batch 前调用训练集的 refresh_sample_path_table。
        on_validation_start: CUDA 且打开 channels_last 时把权重转成 NHWC。
        on_test_start: CUDA 且打开 channels_last 时把权重转成 NHWC。
        on_predict_start: CUDA 且打开 channels_last 时把权重转成 NHWC。
        forward: 把单张量 batch 交给 StructureNet，CUDA 且打开 channels_last 时转为 NHWC。
        training_step: 记录 train_loss。训练步不做后处理。
        validation_step: 记录 val_loss，返回后处理结果和标注。
        test_step: 记录 test_loss，返回后处理结果和标注。
        predict_step: 只做后处理，返回 metric_preds。
        export: 按指定格式导出网络，返回产物路径。
        prune: 按 YAML 中的 pruner 剪枝并返回产物路径。

    Attributes:
        model_cfg: StructureNet 的构造配置。
        optimizer_cfg: 优化器的 class_path 配置。
        lr_scheduler_cfg: 学习率调度的 class_path 配置。
        model: 由 model_cfg 实例化的 StructureNet。
        criterion: 损失模块。
        postprocess: 后处理模块。
        metrics: 指标模块。
        channels_last: 为 True 且在 CUDA 上时，权重和输入使用 NHWC。

    Note:
        batch 是 (net_in, net_out)。分类的 net_in 是已堆叠图像的字典，
        ``img`` 为 ``[B, C, H, W]``。检测和属性分类的 net_in 仍是每样本字典的元组。
        分类的 net_out 是拼好的 dict，检测的 net_out 是每图字典的元组。
        training_step 返回 loss、metric_preds、net_out，其中 metric_preds 恒为 None。
        验证和测试不返回 loss。predict_step 只返回 metric_preds。
        训练集尚未建立时，epoch 开始钩子什么也不做。
        样本表是否重抽由数据集覆写 refresh_sample_path_table 决定。
        子类通常只覆写验证和测试的 epoch 结束钩子来记录任务指标。
        export 与 prune 要求 model 为 StructureNet。
    """

    def __init__(
        self,
        model_cfg: Dict[str, Any],
        optimizer_cfg: dict[str, Any] | None = None,
        lr_scheduler_cfg: dict[str, Any] | None = None,
        criterion: Any = None,
        postprocess: Any = None,
        metrics: Any = None,
        channels_last: bool = False,
        batch_transform_train: Any = None,
        batch_transform_eval: Any = None,
    ) -> None:
        """校验并挂上 YAML 注入的网络、优化器和训练组件。

        Args:
            model_cfg: StructureNet 的构造配置。传入后立刻实例化成 self.model。
            optimizer_cfg: 优化器的 class_path 配置。configure_optimizers 时才实例化。
            lr_scheduler_cfg: 学习率调度的 class_path 配置。configure_optimizers 时才实例化。
            criterion: 损失模块。
            postprocess: 后处理模块。
            metrics: 指标模块。
            channels_last: 为 True 且在 CUDA 上时，权重和输入使用 NHWC。

        Raises:
            ValueError: model_cfg 未配置。
            ValueError: optimizer_cfg 未配置。
            ValueError: lr_scheduler_cfg 未配置。
            ValueError: criterion 未配置。
            ValueError: postprocess 未配置。
            ValueError: metrics 未配置。
        """
        super().__init__()
        if model_cfg is None:
            raise ValueError(
                "`model_cfg` config is required in YAML (model.init_args.model_cfg / StructureNet)."
            )
        if optimizer_cfg is None:
            raise ValueError(
                "`optimizer_cfg` config is required in YAML (model.init_args.optimizer_cfg)."
            )
        if lr_scheduler_cfg is None:
            raise ValueError(
                "`lr_scheduler_cfg` config is required in YAML (model.init_args.lr_scheduler_cfg)."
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

        self.model_cfg = model_cfg
        self.optimizer_cfg = optimizer_cfg
        self.lr_scheduler_cfg = lr_scheduler_cfg
        self.model: StructureNet = instantiate_structure_net(self.model_cfg)
        self.criterion = criterion
        self.postprocess = postprocess
        self.metrics = metrics
        self.channels_last = bool(channels_last)
        self.batch_transform_train = batch_transform_train
        self.batch_transform_eval = batch_transform_eval

    def _apply_channels_last(self) -> None:
        """CUDA 且开启 channels_last 时，把四维权重与缓冲转为 NHWC。"""
        if self.channels_last and self.device.type == "cuda":
            self.to(memory_format=torch.channels_last)

    def configure_optimizers(self):
        """按 class_path 实例化单个优化器和单个学习率调度。

        channels_last 且当前设备为 CUDA 时，先把权重转成 NHWC。
        优化范围是本模块全部 requires_grad 参数。
        调度器的第一个构造参数是这个优化器，按 epoch 调用 step。
        只有 ReduceLROnPlateau 才写入 monitor，监控 train_loss。

        Returns:
            Lightning 所需的 optimizer 与 lr_scheduler 配置。
        """
        # 权重先转成 NHWC，再交给优化器，避免优化器握着旧参数或 state 布局不一致。
        self._apply_channels_last()
        optimizer = instantiate_class(
            filter(lambda p: p.requires_grad, self.parameters()),
            self.optimizer_cfg,
        )
        scheduler = instantiate_class(optimizer, self.lr_scheduler_cfg)
        cfg: dict[str, Any] = {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
        # 只有 plateau 调度器才看监控指标。
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            cfg["lr_scheduler"]["monitor"] = "train_loss"
        return cfg

    def on_train_epoch_start(self) -> None:
        """取 batch 前调用训练集的 refresh_sample_path_table。"""
        # setup 之前没有训练集。
        datamodule = getattr(self.trainer, "datamodule", None)
        dataset = None if datamodule is None else getattr(datamodule, "train_dataset", None)
        if dataset is None:
            return
        dataset.refresh_sample_path_table()

    def on_validation_start(self) -> None:
        """独立验证不会调用 configure_optimizers，在此确保 CUDA 权重为 NHWC。"""
        self._apply_channels_last()

    def on_test_start(self) -> None:
        """独立测试不会调用 configure_optimizers，在此确保 CUDA 权重为 NHWC。"""
        self._apply_channels_last()

    def on_predict_start(self) -> None:
        """独立预测不会调用 configure_optimizers，在此确保 CUDA 权重为 NHWC。"""
        self._apply_channels_last()

    def forward(self, x: torch.Tensor) -> Any:
        """把单张量 batch 包成列表后交给 StructureNet。

        CUDA 且打开 channels_last 时先把四维输入转成 NHWC。

        Args:
            x: 模型输入。

        Returns:
            StructureNet 的输出。
        """
        if self.channels_last and x.ndim == 4 and x.device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        return self.model([x])

    def training_step(self, batch, batch_idx):
        """记录 train_loss。训练步不做后处理。

        Args:
            batch: (net_in, net_out)。
            batch_idx: 当前 epoch 内的 batch 序号。此处未使用。

        Returns:
            含 loss、metric_preds、net_out 的字典。metric_preds 恒为 None。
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
        imgs = self._prepare_batch_images(net_in, "predict")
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
            raise ValueError("pruner is None，请在 YAML 中配置 model.init_args.model_cfg.pruner。")
        if ckpt_path is None:
            raise ValueError("prune 需要 --ckpt_path。")
        return self.model.pruner.prune(self.model, ckpt_path=ckpt_path)

    def _prepare_batch_images(self, net_in: Any, stage: str) -> torch.Tensor:
        """取出批图像并在目标设备上执行可选的 batch_transform，最后确保为浮点张量。"""
        imgs = stack_batch_images(net_in)
        transform = self.batch_transform_train if stage == "train" else self.batch_transform_eval
        if transform is not None:
            imgs = transform(imgs)
        return model_float_images(imgs)

    def _shared_step(self, batch: Any, stage: str) -> tuple[torch.Tensor, Any, Any, int]:
        """前向并算损失。验证和测试再做后处理并更新指标，训练步的 metric_preds 为 None。"""
        net_in, net_out = batch
        imgs = self._prepare_batch_images(net_in, stage)
        batch_size = imgs.shape[0]
        preds = self(imgs)
        loss = self.criterion(preds, net_out=net_out, net_in=net_in)

        metric_preds = None
        # 训练步只算损失，跳过解码、NMS 和指标累计。
        if stage != "train":
            with torch.inference_mode():
                metric_preds = self.postprocess.run(preds)
                self.metrics.update(stage, metric_preds, net_out)

        return loss, metric_preds, net_out, batch_size
