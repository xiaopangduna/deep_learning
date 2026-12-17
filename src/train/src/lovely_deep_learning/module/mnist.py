# -*- coding: utf-8 -*-
"""
@File    :   mnist.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   MNIST 分类的 LightningModule。
"""

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn import functional as F
from torchmetrics import Accuracy


class MNISTModule(pl.LightningModule):
    """用三层全连接做 MNIST 分类。

    中间两层是 ReLU 和 Dropout。输出做 log_softmax，训练损失是 NLL。
    验证和测试各记一份多类准确率。

    Methods:
        configure_optimizers: 用 Adam 优化全部参数。
        forward: 输出 10 类的对数概率。
        training_step: 计算 NLL 并记录 train_loss。
        validation_step: 记录 val_loss，并更新验证准确率。
        test_step: 记录 test_loss，并更新测试准确率。

    Attributes:
        num_classes: 类别数，固定为 10。
        dims: 输入形状，单通道 28×28。
        model: 展平后的三层全连接。
        val_accuracy: 验证集多类准确率。
        test_accuracy: 测试集多类准确率。

    Note:
        hidden_size 和 learning_rate 存在 hparams 里。
    """

    def __init__(self, hidden_size: int = 64, learning_rate: float = 2e-4) -> None:
        """记下隐藏层宽度和学习率，并建网络与准确率。

        Args:
            hidden_size: 两层隐藏层的宽度。
            learning_rate: Adam 的学习率。
        """
        super().__init__()
        self.save_hyperparameters()

        self.num_classes = 10
        self.dims = (1, 28, 28)
        channels, width, height = self.dims
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * width * height, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, self.num_classes),
        )
        self.val_accuracy = Accuracy(task="multiclass", num_classes=10)
        self.test_accuracy = Accuracy(task="multiclass", num_classes=10)

    def configure_optimizers(self):
        """用 Adam 优化全部参数。

        Returns:
            学习率来自 hparams.learning_rate 的 Adam。
        """
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出 10 类的对数概率。

        Args:
            x: 单通道 28×28 的图像 batch。

        Returns:
            在类别维上做完 log_softmax 的结果。
        """
        x = self.model(x)
        return F.log_softmax(x, dim=1)

    def training_step(self, batch, batch_idx):
        """计算 NLL 并记录 train_loss。

        Args:
            batch: (图像, 类别 id)。
            batch_idx: 当前 batch 序号。此处未使用。

        Returns:
            当前 batch 的 NLL。
        """
        x, y = batch
        logits = self(x)
        loss = F.nll_loss(logits, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        """记录 val_loss，并更新验证准确率。

        Args:
            batch: (图像, 类别 id)。
            batch_idx: 当前 batch 序号。此处未使用。
        """
        x, y = batch
        logits = self(x)
        loss = F.nll_loss(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.val_accuracy.update(preds, y)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_accuracy, prog_bar=True)

    def test_step(self, batch, batch_idx) -> None:
        """记录 test_loss，并更新测试准确率。

        Args:
            batch: (图像, 类别 id)。
            batch_idx: 当前 batch 序号。此处未使用。
        """
        x, y = batch
        logits = self(x)
        loss = F.nll_loss(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.test_accuracy.update(preds, y)
        self.log("test_loss", loss, prog_bar=True)
        self.log("test_acc", self.test_accuracy, prog_bar=True)
