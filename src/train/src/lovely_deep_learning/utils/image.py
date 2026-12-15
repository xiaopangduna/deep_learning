# -*- coding: utf-8 -*-
"""
@File    :   image.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   读取图像，并在 BGR 数组与 RGB uint8 张量之间转换。
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def read_img(img_path: str, img_npy_path: str | None) -> tuple[np.ndarray, tuple[int, ...]]:
    """img_npy_path 有值时读 .npy，否则用 OpenCV 读 img_path。

    Returns:
        图像数组，以及该数组的 shape。
    """
    if img_npy_path:
        image = np.load(img_npy_path)
    else:
        image = cv2.imread(img_path)
    return image, image.shape


def convert_img_from_numpy_to_tensor_uint8(img: np.ndarray) -> torch.Tensor:
    """BGR (H, W, C) uint8 数组转为 RGB (C, H, W) uint8 张量。"""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)
    return img_tensor.contiguous()


def convert_img_from_tensor_to_numpy_uint8(img: torch.Tensor) -> np.ndarray:
    """(C, H, W) uint8 张量转为 BGR (H, W, 3) uint8 数组。

    支持 RGB（C=3）与灰度（C=1）。灰度会扩成 3 通道，便于画框和写字。
    """
    img = img.detach().cpu()
    img_np = img.permute(1, 2, 0).numpy()
    img_np = img_np.astype(np.uint8)

    if img_np.shape[2] == 1:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
    else:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    return img_np
