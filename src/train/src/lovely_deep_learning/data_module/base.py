# -*- coding: utf-8 -*-
"""
@File    :   base.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   四段 CSV 与 DataLoader 的默认 LightningDataModule。
"""

from typing import Any, List

import cv2
import lightning.pytorch as pl
import torch
from lightning.pytorch.cli import instantiate_class
from torch.utils.data import DataLoader


def _default_worker_init_fn(_worker_id: int) -> None:
    """限制每个 DataLoader worker 内的 OpenCV 线程数为 1，避免多进程下线程争抢。"""
    cv2.setNumThreads(1)


class BaseDataModule(pl.LightningDataModule):
    """按训练、验证、测试、预测四段 CSV 建 DataLoader。

    各阶段的 Dataset 由子类在 setup 里赋值。本类延迟实例化 sampler，再组装
    batch、worker 和 collate。训练默认 RandomSampler，其余阶段默认 SequentialSampler。

    Methods:
        train_dataloader: 按 sampler_cfg 抽样的训练 DataLoader。
        val_dataloader: 按顺序读取的验证 DataLoader。
        test_dataloader: 按顺序读取的测试 DataLoader。
        predict_dataloader: 按顺序读取的预测 DataLoader，使用默认拼接。

    Attributes:
        train_csv_paths: 训练集 CSV 路径。
        val_csv_paths: 验证集 CSV 路径。
        test_csv_paths: 测试集 CSV 路径。
        predict_csv_paths: 预测集 CSV 路径。
        transform_train: 训练集变换。
        transform_val: 验证集变换。
        transform_test: 测试集变换。未传时与 transform_val 相同。
        transform_predict: 预测集变换。未传时与 transform_val 相同。
        batch_size: 训练、验证、测试和预测共用的 batch。
        num_workers: DataLoader 的 worker 数。
        sampler_cfg: 训练 sampler 的 class_path 配置。None 时用默认 RandomSampler。
        train_dataset: 训练集。setup 之前为 None。
        val_dataset: 验证集。setup 之前为 None。
        test_dataset: 测试集。setup 之前为 None。
        pred_dataset: 预测集。setup 之前为 None。

    Note:
        调用 dataloader 之前，子类须先在 setup 里赋好对应 dataset。
        dataset 须提供 get_collate_fn_for_dataloader。预测 DataLoader 不用这个方法。
        有 CUDA 时 pin_memory 打开。num_workers 大于 0 时 prefetch_factor 为 4，不保留 worker。
        sampler 在对应 dataloader 方法里才实例化，第一个构造参数是该阶段 dataset。
        验证、测试、预测不使用 sampler_cfg。
    """

    DEFAULT_TRAIN_SAMPLER_CFG = {"class_path": "torch.utils.data.RandomSampler"}
    DEFAULT_EVAL_SAMPLER_CFG = {"class_path": "torch.utils.data.SequentialSampler"}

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
        sampler_cfg: dict[str, Any] | None = None,
        prefetch_factor: int = 4,
        persistent_workers: bool = False,
    ) -> None:
        """记下四段 CSV、变换、DataLoader 参数和训练 sampler 配置。

        Args:
            train_csv_paths: 训练集 CSV 路径。
            val_csv_paths: 验证集 CSV 路径。
            test_csv_paths: 测试集 CSV 路径。
            predict_csv_paths: 预测集 CSV 路径。
            transform_train: 训练集变换。
            transform_val: 验证集变换。
            transform_test: 测试集变换。None 时沿用 transform_val。
            transform_predict: 预测集变换。None 时沿用 transform_val。
            batch_size: 训练、验证、测试和预测共用的 batch。
            num_workers: DataLoader 的 worker 数。
            sampler_cfg: 训练 sampler 的 class_path 配置。None 时训练使用 RandomSampler。
                实例化推迟到 train_dataloader，此时注入 train_dataset。
            prefetch_factor: num_workers > 0 时每个 worker 的预取批次数。
            persistent_workers: 为 True 且 num_workers > 0 时，训练 DataLoader 跨 epoch 复用 worker。
        """
        super().__init__()
        if int(prefetch_factor) < 1:
            raise ValueError(f"prefetch_factor 须 >= 1，收到 {prefetch_factor}")
        self.train_csv_paths = train_csv_paths
        self.val_csv_paths = val_csv_paths
        self.test_csv_paths = test_csv_paths
        self.predict_csv_paths = predict_csv_paths
        self.transform_train = transform_train
        self.transform_val = transform_val
        self.transform_test = transform_test or transform_val
        self.transform_predict = transform_predict or transform_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sampler_cfg = sampler_cfg
        self.prefetch_factor = int(prefetch_factor)
        self.persistent_workers = bool(persistent_workers)

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.pred_dataset = None

    def train_dataloader(self):
        """按 sampler_cfg 抽样的训练 DataLoader。

        Returns:
            使用训练集 collate 的 DataLoader。未配置 sampler_cfg 时随机打乱。
        """
        sampler_cfg = (
            self.DEFAULT_TRAIN_SAMPLER_CFG if self.sampler_cfg is None else self.sampler_cfg
        )
        return self._make_dataloader(
            self.train_dataset,
            sampler_cfg,
            collate_fn=self.train_dataset.get_collate_fn_for_dataloader(),
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        """按顺序读取的验证 DataLoader。

        Returns:
            使用验证集 collate 的 DataLoader。
        """
        return self._make_dataloader(
            self.val_dataset,
            self.DEFAULT_EVAL_SAMPLER_CFG,
            collate_fn=self.val_dataset.get_collate_fn_for_dataloader(),
            persistent_workers=False,
        )

    def test_dataloader(self):
        """按顺序读取的测试 DataLoader。

        Returns:
            使用测试集 collate 的 DataLoader。
        """
        return self._make_dataloader(
            self.test_dataset,
            self.DEFAULT_EVAL_SAMPLER_CFG,
            collate_fn=self.test_dataset.get_collate_fn_for_dataloader(),
            persistent_workers=False,
        )

    def predict_dataloader(self):
        """按顺序读取的预测 DataLoader。

        Returns:
            不传 collate_fn、按默认方式拼接的 DataLoader。
        """
        return self._make_dataloader(
            self.pred_dataset,
            self.DEFAULT_EVAL_SAMPLER_CFG,
            persistent_workers=False,
        )

    def _make_dataloader(
        self,
        dataset,
        sampler_cfg,
        collate_fn=None,
        *,
        persistent_workers: bool | None = None,
    ) -> DataLoader:
        """用延迟实例化的 sampler 建 DataLoader。collate_fn 为空时走默认拼接。"""
        kwargs = self._dataloader_kwargs(persistent_workers=persistent_workers)
        if collate_fn is not None:
            kwargs["collate_fn"] = collate_fn
        return DataLoader(
            dataset,
            sampler=self._instantiate_sampler(dataset, sampler_cfg),
            **kwargs,
        )

    def _instantiate_sampler(self, dataset, sampler_cfg):
        """把 dataset 作为第一个参数，按 class_path 配置创建 sampler。"""
        cfg = self._plain_sampler_cfg(sampler_cfg)
        return instantiate_class(dataset, cfg)

    @staticmethod
    def _plain_sampler_cfg(sampler_cfg) -> dict[str, Any]:
        """把 sampler 配置收成 instantiate_class 所需的字典。"""
        if isinstance(sampler_cfg, dict):
            cfg = dict(sampler_cfg)
        elif hasattr(sampler_cfg, "as_dict"):
            cfg = sampler_cfg.as_dict()
        else:
            raise TypeError(
                "sampler_cfg 须为含 class_path 的字典，"
                f"收到 {type(sampler_cfg)!r}"
            )
        if "class_path" not in cfg:
            raise ValueError("sampler_cfg 缺少 class_path")
        init_args = cfg.get("init_args")
        if init_args is None:
            cfg["init_args"] = {}
        elif not isinstance(init_args, dict):
            if hasattr(init_args, "as_dict"):
                cfg["init_args"] = init_args.as_dict()
            else:
                cfg["init_args"] = dict(init_args)
        return cfg

    def _dataloader_kwargs(self, *, persistent_workers: bool | None = None) -> dict:
        """组装 batch、worker 和 pin_memory。worker 大于 0 时带预取和 OpenCV 单线程初始化。"""
        kwargs = {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = (
                self.persistent_workers if persistent_workers is None else bool(persistent_workers)
            )
            kwargs["worker_init_fn"] = _default_worker_init_fn
        return kwargs
