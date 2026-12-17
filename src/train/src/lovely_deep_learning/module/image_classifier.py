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

    验证和测试结束时把指标记到日志并重置。训练步不算准确率。
    样本表刷新由基类在 epoch 开始时调用训练集的 refresh_sample_path_table。

    Methods:
        on_validation_epoch_end: 记录并重置验证指标。
        on_test_epoch_end: 记录并重置测试指标。

    Note:
        指标名来自 metrics.compute，日志键为阶段名加下划线再加指标名。
    """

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
