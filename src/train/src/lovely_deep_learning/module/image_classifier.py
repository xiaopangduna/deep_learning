# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   图像分类的 LightningModule。
"""

from .base import BaseModule


class ImageClassifierModule(BaseModule):
    """图像分类训练模块。

    每个训练 epoch 开始前，若训练集提供 refresh_background，则替换表尾的背景行。
    epoch 结束时把指标记到日志并重置。

    Methods:
        on_fit_start: 进入训练前把网络设为 train。
        on_train_epoch_start: 取 batch 前刷新训练集背景行。
        on_train_epoch_end: 记录并重置训练指标。
        on_validation_epoch_end: 记录并重置验证指标。
        on_test_epoch_end: 记录并重置测试指标。

    Note:
        指标名来自 metrics.compute，日志键为阶段名加下划线再加指标名。
        训练集没有 refresh_background 时，epoch 开始钩子什么也不做。
    """

    def on_fit_start(self) -> None:
        """进入训练前把网络设为 train。"""
        self.model.train()

    def on_train_epoch_start(self) -> None:
        """每个 epoch 取 batch 前替换训练集表尾的背景行。"""
        # 只有训练集实现了 refresh_background 才替换，其它任务不受影响。
        datamodule = getattr(self.trainer, "datamodule", None)
        dataset = None if datamodule is None else getattr(datamodule, "train_dataset", None)
        refresh = getattr(dataset, "refresh_background", None)
        if callable(refresh):
            refresh()

    def on_train_epoch_end(self) -> None:
        """记录并重置训练指标。"""
        self._log_epoch_metrics("train")

    def on_validation_epoch_end(self) -> None:
        """记录并重置验证指标。"""
        self._log_epoch_metrics("val")

    def on_test_epoch_end(self) -> None:
        """记录并重置测试指标。"""
        self._log_epoch_metrics("test")

    def _log_epoch_metrics(self, stage: str) -> None:
        """把该阶段指标写入日志后重置。"""
        metrics = self.metrics.compute(stage)
        for name, value in metrics.items():
            self.log(
                f"{stage}_{name}",
                value,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
            )
        self.metrics.reset(stage)
