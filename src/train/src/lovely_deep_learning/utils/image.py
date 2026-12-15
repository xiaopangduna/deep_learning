# -*- coding: utf-8 -*-
"""
@File    :   image.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   读取图像并按 EXIF 转正，再在 BGR 数组与 RGB uint8 张量之间转换。
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

# EXIF Orientation。5–8 会交换宽高。
_EXIF_ORIENTATION = 0x0112
_ORIENTATION_SWAPS_AXES = {5, 6, 7, 8}
_PIL_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _exif_orientation(path: str) -> int:
    """读 EXIF 方向。没有或读失败时当作 1（不旋转）。"""
    try:
        with Image.open(path) as image:
            value = image.getexif().get(_EXIF_ORIENTATION, 1)
        return int(value or 1)
    except (OSError, TypeError, ValueError):
        return 1


def image_file_wh(path: str) -> tuple[int, int] | None:
    """返回转正之后的像素宽高。只读文件头，打不开时返回 None。

    方向 5–8 会交换宽高，和 ``read_bgr`` 转正后的数组一致。
    PIL 打不开时退回 OpenCV，此时不再看 EXIF。
    """
    orientation = 1
    try:
        with Image.open(path) as image:
            width, height = image.size
            try:
                orientation = int(image.getexif().get(_EXIF_ORIENTATION, 1) or 1)
            except (TypeError, ValueError):
                orientation = 1
    except (OSError, TypeError, ValueError):
        ignore = getattr(cv2, "IMREAD_IGNORE_ORIENTATION", 0)
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED | ignore)
        if image is None or image.size == 0 or image.ndim < 2:
            return None
        height, width = int(image.shape[0]), int(image.shape[1])
    if orientation in _ORIENTATION_SWAPS_AXES:
        width, height = height, width
    if width <= 0 or height <= 0:
        return None
    return int(width), int(height)


def read_bgr(path: str) -> np.ndarray | None:
    """读成 BGR uint8，并按 EXIF 方向转正一次。失败时返回 None。

    先关掉 OpenCV 自带的方向校正，再按文件头里的方向转。方向为 1 时不再做颜色往返。
    转正后的宽高与 ``image_file_wh`` 一致。
    """
    flag = cv2.IMREAD_COLOR
    ignore = getattr(cv2, "IMREAD_IGNORE_ORIENTATION", 0)
    image = cv2.imread(path, flag | ignore)
    if image is None or image.size == 0 or image.ndim != 3:
        return None
    method = _PIL_TRANSPOSE.get(_exif_orientation(path))
    if method is None:
        return image
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    turned = Image.fromarray(rgb).transpose(method)
    return cv2.cvtColor(np.asarray(turned), cv2.COLOR_RGB2BGR)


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
