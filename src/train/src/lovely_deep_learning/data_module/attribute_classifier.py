# -*- coding: utf-8 -*-
"""
@File    :   attribute_classifier.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   框上多属性分类的 DataModule。CSV 事先写好。
"""

from typing import Optional, Sequence

from torch.utils.data import DataLoader

from ..dataset.attribute_classifier import AttributeFromDetectBoxDataset
from .base import BaseDataModule


class AttributeFromDetectBoxDataModule(BaseDataModule):
    """为各阶段挂上按框裁剪的多属性数据集。

    训练、验证、测试共用 attribute_columns 和 key_map。
    预测列单独指定。空列表表示只裁图、不读标签。本类不写 CSV。

    Methods:
        setup: 按 stage 建属性数据集。
        predict_dataloader: 带属性 collate 的预测 DataLoader。

    Attributes:
        attribute_columns: 训练、验证、测试要读的属性列。None 表示各表全部 attr_ 列。
        predict_attribute_columns: 预测表的属性列。None 表示沿用 attribute_columns。
        box_scale: 裁剪前按中心外扩的倍数。
        min_side_px: 短边小于该像素的框丢掉。
        key_map: 训练、验证、测试的列名映射。None 用数据集默认映射。
        predict_key_map: 预测表的列名映射。
        norm_mean: 可视化反归一化的均值。None 表示跳过。
        norm_std: 可视化反归一化的方差。

    Note:
        prepare_data 不写 CSV。超出图像的外扩部分由数据集截掉。
    """

    def __init__(
        self,
        attribute_columns: Optional[Sequence[str]] = None,
        predict_attribute_columns: Optional[Sequence[str]] = None,
        box_scale: float = 1.2,
        min_side_px: float = 16.0,
        key_map=None,
        predict_key_map=None,
        norm_mean=None,
        norm_std=None,
        **kwargs,
    ) -> None:
        """记下属性列、裁剪参数和列名映射。

        Args:
            attribute_columns: 训练、验证、测试要读的属性列。None 表示各表全部 attr_ 列。
            predict_attribute_columns: 预测表的属性列。None 沿用 attribute_columns。空列表表示不读标签。
            box_scale: 裁剪前按中心外扩的倍数。超出图像的部分由数据集截掉。
            min_side_px: 短边小于该像素的框丢掉。
            key_map: 训练、验证、测试的列名映射。None 用数据集默认映射。
            predict_key_map: 预测表的列名映射。None 用数据集默认映射。
            norm_mean: 可视化反归一化的均值。None 表示跳过。
            norm_std: 与 norm_mean 对应的方差。
            **kwargs: 交给 BaseDataModule，包括四段 CSV、变换、batch 和 worker。
        """
        super().__init__(**kwargs)
        self.attribute_columns = None if attribute_columns is None else list(attribute_columns)
        self.predict_attribute_columns = (
            None if predict_attribute_columns is None else list(predict_attribute_columns)
        )
        self.box_scale = float(box_scale)
        self.min_side_px = float(min_side_px)
        self.key_map = key_map
        self.predict_key_map = predict_key_map
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def setup(self, stage: str | None = None) -> None:
        """按 stage 建属性数据集。stage 为空时四个阶段都建。

        Args:
            stage: ``fit``、``validate``、``test``、``predict`` 之一。None 表示全部。

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: 属性列或框列对不上，或筛完没有样本。
        """
        if stage == "fit" or stage is None:
            self.train_dataset = self._make_dataset(
                self.train_csv_paths, self.key_map, self.transform_train, self.attribute_columns
            )
            self.val_dataset = self._make_dataset(
                self.val_csv_paths, self.key_map, self.transform_val, self.attribute_columns
            )
        if stage == "validate" or stage is None:
            self.val_dataset = self._make_dataset(
                self.val_csv_paths, self.key_map, self.transform_val, self.attribute_columns
            )
        if stage == "test" or stage is None:
            self.test_dataset = self._make_dataset(
                self.test_csv_paths, self.key_map, self.transform_test, self.attribute_columns
            )
        if stage == "predict" or stage is None:
            columns = (
                self.attribute_columns
                if self.predict_attribute_columns is None
                else self.predict_attribute_columns
            )
            self.pred_dataset = self._make_dataset(
                self.predict_csv_paths,
                self.predict_key_map,
                self.transform_predict,
                columns,
            )

    def predict_dataloader(self):
        """带属性 collate 的预测 DataLoader。

        Returns:
            不打乱，batch 与训练相同。
        """
        return DataLoader(
            self.pred_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.pred_dataset.get_collate_fn_for_dataloader(),
        )

    def _make_dataset(self, csv_paths, key_map, transform, attribute_columns):
        """用当前裁剪参数和归一化建一份属性数据集。"""
        return AttributeFromDetectBoxDataset(
            csv_paths,
            attribute_columns=attribute_columns,
            key_map=key_map,
            transform=transform,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            box_scale=self.box_scale,
            min_side_px=self.min_side_px,
        )
