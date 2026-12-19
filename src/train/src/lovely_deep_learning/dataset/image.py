# -*- coding: utf-8 -*-
"""
@File    :   image.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   图像数据集基类，保存可视化反归一化参数。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..utils.image import tensor_to_bgr
from .base import BaseDataset


class ImageDataset(BaseDataset):
    """在样本表之上保存可视化反归一化用的均值和方差。

    本类不实现 __getitem__。画框和写类别文字由具体数据集自己提供。

    Methods:
        convert_img_from_tensor_to_numpy: 把张量转成 BGR 数组，供可视化。

    Attributes:
        norm_mean: 可视化反归一化用的均值。None 表示不按均值方差还原。
        norm_std: 与 norm_mean 对应的方差。None 表示跳过均值方差反归一化。

    Note:
        给了均值和方差就先反归一化。没给时只接受 [0, 1] 或 [0, 255]。
        均值和方差的默认值由子类决定。
        可视化回调固定调用 ``convert_img_from_tensor_to_numpy``。
        子类 ``__getitem__`` 的 ``net_in`` 需要包含 ``img_path`` 和 ``img_tv_transformed``。
        画框和写类别文字的方法名由子类约定，本类不规定。
    """

    def __init__(
        self,
        csv_paths: Sequence[str | Path],
        key_map: dict[str, str],
        transform: Callable | None = None,
        norm_mean: Sequence[float] | None = None,
        norm_std: Sequence[float] | None = None,
        sample_path_table: pd.DataFrame | None = None,
    ) -> None:
        """读入 CSV，并保存可视化反归一化参数。

        Args:
            csv_paths: 至少一张已存在的 CSV。约定同 BaseDataset。
            key_map: 键是读入后的列名，值是 CSV 原表头。
            transform: 样本变换。本类只保存，由子类在 __getitem__ 中调用。
            norm_mean: 可视化反归一化用的均值。None 表示不按均值方差还原。
            norm_std: 与 norm_mean 对应的方差。None 表示跳过均值方差反归一化。
            sample_path_table: 已经建好的样本表。传入时不再读 CSV。None 表示现场读表。

        Raises:
            ValueError: csv_paths 为空、表头重复，或 key_map 指向不存在的列。
            FileNotFoundError: CSV 路径不是已存在的文件。
        """
        super().__init__(
            csv_paths=csv_paths,
            key_map=key_map,
            transform=transform,
            sample_path_table=sample_path_table,
        )
        self.norm_mean = None if norm_mean is None else list(norm_mean)
        self.norm_std = None if norm_std is None else list(norm_std)

    def convert_img_from_tensor_to_numpy(self, img: torch.Tensor) -> np.ndarray:
        """把张量转成 BGR 数组，供可视化。

        Args:
            img: (C, H, W) 张量。

        Returns:
            BGR uint8 数组。给了 norm_mean、norm_std 时先反归一化。

        Raises:
            ValueError: 形状不是 (C, H, W)、通道对不上，或数值不像未标准化的图像。
        """
        return tensor_to_bgr(img, self.norm_mean, self.norm_std)
