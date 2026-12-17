# -*- coding: utf-8 -*-
"""
@File    :   mnist.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   MNIST 的 LightningDataModule。验证集从官方训练集划出。
"""

import lightning.pytorch as pl
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import MNIST


class MNISTDataModule(pl.LightningDataModule):
    """下载 MNIST，并把官方训练集划成 55000 训练和 5000 验证。

    图像转成张量后按均值 0.1307、方差 0.3081 归一化。测试集用官方测试集。

    Methods:
        prepare_data: 下载训练和测试文件。
        setup: 按 stage 划出训练、验证或测试集。
        train_dataloader: 训练集 DataLoader。
        val_dataloader: 验证集 DataLoader。
        test_dataloader: 测试集 DataLoader。

    Attributes:
        data_dir: MNIST 根目录。
        batch_size: 三个 DataLoader 共用的 batch。
        num_workers: DataLoader 的 worker 数。
        transform: ToTensor 加固定均值方差。
        mnist_train: setup("fit") 之后的训练集。
        mnist_val: setup("fit") 之后的验证集。
        mnist_test: setup("test") 之后的测试集。

    Note:
        random_split 不固定种子，同一次进程里的划分随调用变化。
        本类不提供预测 DataLoader。
    """

    def __init__(
        self,
        data_dir: str = "./datasets/MNIST",
        batch_size: int = 64,
        num_workers: int = 4,
    ) -> None:
        """记下目录、batch 和固定变换。

        Args:
            data_dir: MNIST 根目录。不存在时由 prepare_data 下载到这里。
            batch_size: 训练、验证、测试 DataLoader 的 batch。
            num_workers: DataLoader 的 worker 数。
        """
        super().__init__()

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )

    def prepare_data(self) -> None:
        """下载官方训练和测试文件。文件已在则跳过。"""
        MNIST(self.data_dir, train=True, download=True)
        MNIST(self.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None) -> None:
        """按 stage 建立数据集。stage 为空时训练、验证、测试都建。

        Args:
            stage: ``fit``、``test`` 之一。None 表示 fit 和 test 都建。
        """
        if stage == "fit" or stage is None:
            mnist_full = MNIST(
                self.data_dir,
                train=True,
                transform=self.transform,
            )

            self.mnist_train, self.mnist_val = random_split(
                mnist_full,
                [55000, 5000],
            )

        if stage == "test" or stage is None:
            self.mnist_test = MNIST(
                self.data_dir,
                train=False,
                transform=self.transform,
            )

    def train_dataloader(self):
        """训练集 DataLoader。

        Returns:
            官方训练集中划出的 55000 张，按 batch_size 加载。
        """
        return DataLoader(
            self.mnist_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        """验证集 DataLoader。

        Returns:
            从官方训练集划出的 5000 张。
        """
        return DataLoader(
            self.mnist_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

    def test_dataloader(self):
        """测试集 DataLoader。

        Returns:
            官方测试集。
        """
        return DataLoader(
            self.mnist_test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
