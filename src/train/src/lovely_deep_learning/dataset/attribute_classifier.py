# -*- coding: utf-8 -*-
"""
@File    :   attribute_classifier.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按检测框裁图，并把属性列收成 0/1 向量。
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import pandas as pd
import torch
from pathlib import Path
from torchvision import tv_tensors

from ..utils.batch import collate_net_in_tuple
from ..utils.image import convert_img_from_numpy_to_tensor_uint8, crop_cxcywh, read_img
from ..utils.sample_filter import filter_box_geometry
from .base import BaseDataset
from .image_classifier import ImageClassifierDataset


class AttributeFromDetectBoxDataset(BaseDataset):
    """按框裁图，并把选中的属性列收成一个 0/1 向量。

    一行一个框。裁剪按中心外扩后再截回图像内。

    Methods:
        __getitem__: 按该行的框裁图，返回 (net_in, net_out)。
        get_collate_fn_for_dataloader: 把一批 attr 堆成 (B, K) float32。
        resolve_attribute_columns: 确定本次使用的属性列。
        parse_attr_values: 把一行属性读成 0/1 向量。

    Attributes:
        norm_mean: 可视化反归一化用的均值。省略时使用 ImageNet 常数。None 表示跳过。
        norm_std: 与 norm_mean 对应的方差。None 表示跳过均值方差反归一化。
        box_scale: 裁剪前按中心外扩的倍数。超出图像的部分被截掉。
        min_side_px: 短边小于该像素的框丢掉。0 表示不按短边筛选。
        attribute_columns: 本次使用的属性列。顺序就是向量顺序。

    Note:
        key_map 只映射图像路径和框。属性列保留 CSV 表头，不要写进 key_map。
        attribute_columns 为 None 时，按表头顺序收集全部 attr_ 列。空名单表示不读标签。
        丢掉 w 或 h 非正的框，以及短边过小的框。属性值在筛选后检查，只能是 0 或 1。
        没有属性列时 net_out 为空字典。
    """

    ATTR_PREFIX = "attr_"
    DEFAULT_KEY_MAP = ImageClassifierDataset.PREDICT_KEY_MAP

    def __init__(
        self,
        csv_paths: Sequence[Union[str, Path]],
        attribute_columns: Optional[Sequence[str]] = None,
        key_map: Optional[dict[str, str]] = None,
        transform: Optional[Callable] = None,
        norm_mean: Optional[Sequence[float]] = ImageClassifierDataset._IMAGENET_MEAN,
        norm_std: Optional[Sequence[float]] = ImageClassifierDataset._IMAGENET_STD,
        box_scale: float = 1.2,
        min_side_px: float = 16.0,
    ):
        """读入框表，筛框后再检查属性值。

        Args:
            csv_paths: 至少一张已存在的 CSV。约定同 BaseDataset。
            attribute_columns: 要读的属性列。None 表示全部 attr_ 列。空名单表示没有标签。
            key_map: 键是读入后的列名，值是 CSV 表头。None 时使用 DEFAULT_KEY_MAP。
            transform: 作用于裁剪后图像的变换。None 表示不变换。
            norm_mean: 可视化反归一化用的均值。省略时使用 ImageNet 常数。None 表示跳过。
            norm_std: 与 norm_mean 对应的方差。
            box_scale: 裁剪前按中心外扩的倍数，须为正数。超出图像的部分被截掉。
            min_side_px: 短边小于该像素的框丢掉。0 表示不按短边筛选。

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: csv_paths 为空。
            ValueError: 表头重复。
            ValueError: key_map 指向的表头不存在。
            ValueError: 缺少框列。
            ValueError: box_scale 非正。
            ValueError: min_side_px 为负。
            ValueError: attribute_columns 有重复列名。
            ValueError: attribute_columns 不在表头中。
            ValueError: 筛选后没有样本。
            ValueError: 属性值不是 0 或 1。
        """
        if key_map is None:
            key_map = dict(self.DEFAULT_KEY_MAP)
        super().__init__(csv_paths=csv_paths, key_map=key_map, transform=transform)
        self.norm_mean = None if norm_mean is None else list(norm_mean)
        self.norm_std = None if norm_std is None else list(norm_std)
        missing = [
            name
            for name in ("cx", "cy", "w", "h", "img_w", "img_h")
            if name not in self.sample_path_table.columns
        ]
        if missing:
            raise ValueError(f"框级 CSV 缺少列 {missing}")
        if box_scale <= 0:
            raise ValueError(f"box_scale 须为正数，收到 {box_scale}")
        if min_side_px < 0:
            raise ValueError(f"min_side_px 不能为负，收到 {min_side_px}")
        self.box_scale = float(box_scale)
        self.min_side_px = float(min_side_px)
        self.attribute_columns = self.resolve_attribute_columns(
            list(self.sample_path_table.columns),
            attribute_columns,
        )
        self._filter_boxes()
        self._validate_attr_values()

    def __getitem__(self, index: int):
        """按下标裁一块。

        Args:
            index: 样本表中的行号。

        Returns:
            (net_in, net_out)。有属性列时 net_out["attr"] 为 0/1 向量，否则为空字典。

        Raises:
            ValueError: 属性值不是 0 或 1。
        """
        row = self.sample_path_table.iloc[index]
        img_path = str(row["img_path"])
        img_np, img_shape = read_img(img_path, None)
        crop = crop_cxcywh(
            img_np,
            float(row["cx"]),
            float(row["cy"]),
            float(row["w"]),
            float(row["h"]),
            self.box_scale,
        )
        img_tv = tv_tensors.Image(convert_img_from_numpy_to_tensor_uint8(crop))
        if self.transform:
            img_tv = self.transform(img_tv)
        net_in = {
            "img_path": img_path,
            "img_shape": img_shape,
            "img_tv_transformed": img_tv,
        }
        if not self.attribute_columns:
            return net_in, {}
        return net_in, {"attr": self.parse_attr_values(row, self.attribute_columns)}

    @staticmethod
    def get_collate_fn_for_dataloader():
        """返回 DataLoader 的 collate_fn。

        Returns:
            把一批 (net_in, net_out) 收成批次的函数。有 attr 时它是 (B, K) float32。
            整批都没有标签时第二项为空字典。

        Raises:
            ValueError: 同一批里有的样本有属性标签，有的没有。
        """

        def collate_fn(samples):
            net_in = collate_net_in_tuple(samples)
            net_outs = [net_out for _, net_out in samples]
            if not net_outs or all(not net_out for net_out in net_outs):
                return net_in, {}
            if any("attr" not in net_out for net_out in net_outs):
                raise ValueError("同一批样本必须同时有或没有属性标签")
            return net_in, {"attr": torch.stack([net_out["attr"] for net_out in net_outs], dim=0)}

        return collate_fn

    @staticmethod
    def resolve_attribute_columns(
        fieldnames: Sequence[str],
        attribute_columns: Optional[Sequence[str]],
    ) -> list[str]:
        """确定本次使用的属性列。

        Args:
            fieldnames: CSV 表头。
            attribute_columns: 要读的列。None 表示全部 attr_ 列。空名单表示不读标签。

        Returns:
            列名列表。顺序就是向量顺序。

        Raises:
            ValueError: 名单里有重复列名。
            ValueError: 名单里的列不在表头中。
        """
        if attribute_columns is None:
            return [name for name in fieldnames if str(name).startswith(AttributeFromDetectBoxDataset.ATTR_PREFIX)]
        columns = [str(name) for name in attribute_columns]
        if len(columns) != len(set(columns)):
            raise ValueError(f"attribute_columns 有重复列名：{columns}")
        missing = [name for name in columns if name not in fieldnames]
        if missing:
            raise ValueError(f"attribute_columns 不在 CSV 表头中：{missing}")
        return columns

    @staticmethod
    def parse_attr_values(row: pd.Series, columns: Sequence[str]) -> torch.Tensor:
        """把一行属性读成 0/1 向量。

        Args:
            row: 样本表中的一行。
            columns: 要读取的属性列。

        Returns:
            形状为 (K,) 的 float32 向量，K 为列数。

        Raises:
            ValueError: 某个值不是 0 或 1。
        """
        values = []
        for column in columns:
            text = str(row[column]).strip()
            if text == "0":
                values.append(0.0)
            elif text == "1":
                values.append(1.0)
            else:
                raise ValueError(f"属性列 {column} 只能是 0 或 1，收到 {text!r}")
        return torch.tensor(values, dtype=torch.float32)


    def _filter_boxes(self) -> None:
        """丢掉宽高非正或短边过小的框。"""
        kept = filter_box_geometry(self.sample_path_table, self.min_side_px).kept
        if len(kept) == 0:
            raise ValueError("筛选后没有样本。检查 min_side_px")
        self.sample_path_table = kept

    def _validate_attr_values(self) -> None:
        """检查属性列的值只能是 0 或 1。"""
        table = self.sample_path_table
        for column in self.attribute_columns:
            bad = ~table[column].astype(str).str.strip().isin({"0", "1"})
            if bool(bad.any()):
                shown = sorted(set(table.loc[bad, column].astype(str)))[:8]
                raise ValueError(f"属性列 {column} 只能是 0 或 1，收到 {shown}")
