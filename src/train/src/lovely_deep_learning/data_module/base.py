# -*- coding: utf-8 -*-
"""
@File    :   base.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   四段 CSV 与 DataLoader 的默认 LightningDataModule。
"""

from typing import List

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader


class BaseDataModule(pl.LightningDataModule):
    """按训练、验证、测试、预测四段 CSV 建 DataLoader。

    各阶段的 Dataset 由子类在 setup 里赋值。本类只负责 batch、worker 和 collate。

    Methods:
        train_dataloader: 打乱顺序的训练 DataLoader。
        val_dataloader: 不打乱的验证 DataLoader。
        test_dataloader: 不打乱的测试 DataLoader。
        predict_dataloader: 不打乱的预测 DataLoader，使用默认拼接。

    Attributes:
        train_csv_paths: 训练集 CSV 路径。
        val_csv_paths: 验证集 CSV 路径。
        test_csv_paths: 测试集 CSV 路径。
        predict_csv_paths: 预测集 CSV 路径。
        transform_train: 训练集变换。
        transform_val: 验证集变换。
        transform_test: 测试集变换。未传时与 transform_val 相同。
        transform_predict: 预测集变换。未传时与 transform_val 相同。
        batch_size: 训练和预测的 batch。验证、测试未单独指定时也用它。
        val_batch_size: 验证 batch。
        test_batch_size: 测试 batch。未传时与 val_batch_size 相同。
        num_workers: DataLoader 的 worker 数。
        train_dataset: 训练集。setup 之前为 None。
        val_dataset: 验证集。setup 之前为 None。
        test_dataset: 测试集。setup 之前为 None。
        pred_dataset: 预测集。setup 之前为 None。

    Note:
        调用 dataloader 之前，子类须先在 setup 里赋好对应 dataset。
        dataset 须提供 get_collate_fn_for_dataloader。预测 DataLoader 不用这个方法。
        有 CUDA 时 pin_memory 打开。num_workers 大于 0 时 prefetch_factor 为 4，不保留 worker。
    """

    def __init__(
        self,
        train_csv_paths: List[str],
        val_csv_paths: List[str],
        test_csv_paths: List[str],
        predict_csv_paths: List[str],
        transform_train,
        transform_val,
        transform_test=None,
        transform_predict=None,
        batch_size=32,
        num_workers=4,
        val_batch_size=None,
        test_batch_size=None,
    ) -> None:
        """记下四段 CSV、变换和 DataLoader 参数。

        Args:
            train_csv_paths: 训练集 CSV 路径。
            val_csv_paths: 验证集 CSV 路径。
            test_csv_paths: 测试集 CSV 路径。
            predict_csv_paths: 预测集 CSV 路径。
            transform_train: 训练集变换。
            transform_val: 验证集变换。
            transform_test: 测试集变换。None 时沿用 transform_val。
            transform_predict: 预测集变换。None 时沿用 transform_val。
            batch_size: 训练和预测的 batch。验证、测试未单独指定时也用它。
            num_workers: DataLoader 的 worker 数。
            val_batch_size: 验证 batch。None 时等于 batch_size。
            test_batch_size: 测试 batch。None 时等于验证 batch。
        """
        super().__init__()
        self.train_csv_paths = train_csv_paths
        self.val_csv_paths = val_csv_paths
        self.test_csv_paths = test_csv_paths
        self.predict_csv_paths = predict_csv_paths
        self.transform_train = transform_train
        self.transform_val = transform_val
        self.transform_test = transform_test or transform_val
        self.transform_predict = transform_predict or transform_val
        self.batch_size = batch_size
        self.val_batch_size = batch_size if val_batch_size is None else val_batch_size
        self.test_batch_size = (
            self.val_batch_size if test_batch_size is None else test_batch_size
        )
        self.num_workers = num_workers

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.pred_dataset = None

    def train_dataloader(self):
        """打乱顺序的训练 DataLoader。

        Returns:
            使用训练集 collate 的 DataLoader。
        """
        return DataLoader(
            self.train_dataset,
            collate_fn=self.train_dataset.get_collate_fn_for_dataloader(),
            **self._dataloader_kwargs(shuffle=True),
        )

    def val_dataloader(self):
        """不打乱的验证 DataLoader。

        Returns:
            使用验证集 collate 的 DataLoader。
        """
        return DataLoader(
            self.val_dataset,
            collate_fn=self.val_dataset.get_collate_fn_for_dataloader(),
            **self._dataloader_kwargs(shuffle=False, batch_size=self.val_batch_size),
        )

    def test_dataloader(self):
        """不打乱的测试 DataLoader。

        Returns:
            使用测试集 collate 的 DataLoader。
        """
        return DataLoader(
            self.test_dataset,
            collate_fn=self.test_dataset.get_collate_fn_for_dataloader(),
            **self._dataloader_kwargs(shuffle=False, batch_size=self.test_batch_size),
        )

    def predict_dataloader(self):
        """不打乱的预测 DataLoader。

        Returns:
            不传 collate_fn、按默认方式拼接的 DataLoader。
        """
        return DataLoader(self.pred_dataset, **self._dataloader_kwargs(shuffle=False))

    def _dataloader_kwargs(self, *, shuffle: bool, batch_size: int | None = None) -> dict:
        """组装 batch、打乱、worker 和 pin_memory。worker 大于 0 时带预取。"""
        kwargs = {
            "batch_size": self.batch_size if batch_size is None else batch_size,
            "shuffle": shuffle,
            "num_workers": self.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = 4
            kwargs["persistent_workers"] = False
        return kwargs
