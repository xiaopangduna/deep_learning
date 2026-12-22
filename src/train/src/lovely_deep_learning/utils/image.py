# -*- coding: utf-8 -*-
"""
@File    :   image.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   读图、按框裁切、反归一化，以及在图上写类别文字。
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import io as tv_io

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


def read_rgb_tensor(path: str) -> torch.Tensor | None:
    """读成 RGB (3, H, W) uint8 张量，并按 EXIF 方向转正。失败时返回 None。

    优先使用 ``torchvision.io.decode_image`` 一步解码并应用 EXIF 方向，
    避免两次打开文件和 BGR/HWC 内存往返；遇到不支持的图像格式或解码失败时
    回退到 ``read_bgr``。
    """
    try:
        image = tv_io.decode_image(
            path,
            mode=tv_io.ImageReadMode.RGB,
            apply_exif_orientation=True,
        )
        if image.ndim == 3 and image.shape[0] == 3 and image.shape[1] > 0 and image.shape[2] > 0:
            return image
    except (RuntimeError, OSError):
        pass
    bgr = read_bgr(path)
    if bgr is None:
        return None
    return convert_img_from_numpy_to_tensor_uint8(bgr)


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


def tensor_to_bgr(
    img: torch.Tensor,
    norm_mean: Sequence[float] | None,
    norm_std: Sequence[float] | None,
) -> np.ndarray:
    """把 (C, H, W) 张量转成 BGR uint8。

    给了均值和方差就先反归一化。没给时只接受 [0, 1] 或 [0, 255]。
    通道数必须和均值方差一致。

    Raises:
        ValueError: 形状不是 (C, H, W)、通道对不上，或数值不像未标准化的图像。
    """
    if img.ndim != 3:
        raise ValueError(f"图像张量须为 (C, H, W)，收到 shape={tuple(img.shape)}")
    if img.dtype == torch.uint8:
        return convert_img_from_tensor_to_numpy_uint8(img)
    img = img.detach().cpu().float()
    if norm_mean is not None and norm_std is not None:
        channels = img.shape[0]
        if len(norm_mean) != channels or len(norm_std) != channels:
            raise ValueError(
                "norm_mean、norm_std 的通道数须与图像一致："
                f"图像 C={channels}，mean={len(norm_mean)}，std={len(norm_std)}"
            )
        mean = torch.tensor(norm_mean, dtype=img.dtype).view(channels, 1, 1)
        std = torch.tensor(norm_std, dtype=img.dtype).view(channels, 1, 1)
        img = torch.clamp(img * std + mean, 0, 1)
    else:
        img_min = float(img.min())
        img_max = float(img.max())
        if 0 <= img_min and img_max <= 1:
            img = torch.clamp(img, 0, 1)
        elif 0 <= img_min and img_max <= 255:
            img = torch.clamp(img, 0, 255) / 255.0
        else:
            raise ValueError(
                "图像像是标准化结果，但没有 norm_mean 和 norm_std："
                f"min={img_min}，max={img_max}"
            )
    img_uint8 = (img * 255).to(torch.uint8)
    return convert_img_from_tensor_to_numpy_uint8(img_uint8)


def _cxcywh_pixel_bounds(
    height: int,
    width: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
    box_scale: float,
) -> tuple[int, int, int, int]:
    """计算归一化 cxcywh 外扩 box_scale 后的整数裁切边界 (x1, y1, x2, y2)。"""
    true_w = w * width * box_scale
    true_h = h * height * box_scale
    abs_cx = cx * width
    abs_cy = cy * height
    raw_x1 = abs_cx - true_w / 2.0
    raw_y1 = abs_cy - true_h / 2.0
    raw_x2 = abs_cx + true_w / 2.0
    raw_y2 = abs_cy + true_h / 2.0
    if raw_x2 <= 0 or raw_y2 <= 0 or raw_x1 >= width or raw_y1 >= height:
        raise ValueError(
            f"框与图像不相交：cx={cx}, cy={cy}, w={w}, h={h}，图像 {width}x{height}"
        )
    abs_w = max(true_w, 1.0)
    abs_h = max(true_h, 1.0)
    x1 = int(np.clip(np.floor(abs_cx - abs_w / 2.0), 0, width - 1))
    y1 = int(np.clip(np.floor(abs_cy - abs_h / 2.0), 0, height - 1))
    x2 = int(np.clip(np.ceil(abs_cx + abs_w / 2.0), x1 + 1, width))
    y2 = int(np.clip(np.ceil(abs_cy + abs_h / 2.0), y1 + 1, height))
    return x1, y1, x2, y2


def crop_cxcywh(
    img: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
    box_scale: float,
) -> np.ndarray:
    """归一化 cxcywh 外扩 box_scale 后裁切。与图像不相交时抛出 ValueError。

    外扩后的真实框先判断是否相交，再保证裁切至少 1 像素。img 为 (H, W, C)。
    """
    height, width = img.shape[:2]
    x1, y1, x2, y2 = _cxcywh_pixel_bounds(height, width, cx, cy, w, h, box_scale)
    return img[y1:y2, x1:x2]


def crop_cxcywh_tensor(
    img: torch.Tensor,
    cx: float,
    cy: float,
    w: float,
    h: float,
    box_scale: float,
) -> torch.Tensor:
    """对 (C, H, W) 张量做归一化 cxcywh 外扩 box_scale 裁切。

    整图框（cx=0.5, cy=0.5, w=1, h=1 且 box_scale >= 1）走零拷贝快速路径。
    """
    if cx == 0.5 and cy == 0.5 and w == 1.0 and h == 1.0 and box_scale >= 1.0:
        return img
    height, width = int(img.shape[1]), int(img.shape[2])
    x1, y1, x2, y2 = _cxcywh_pixel_bounds(height, width, cx, cy, w, h, box_scale)
    if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
        return img
    return img[:, y1:y2, x1:x2]


def max_overlap_cxcywh(cx: float, cy: float, w: float, h: float, boxes: np.ndarray) -> float:
    """返回候选框与 boxes (N, 4) 的最大重叠。

    重叠是 IoU、交集占候选框的比例、交集占禁区框的比例三者的最大值。
    """
    if boxes.size == 0:
        return 0.0
    ax1, ay1 = cx - w / 2.0, cy - h / 2.0
    ax2, ay2 = cx + w / 2.0, cy + h / 2.0
    bx1 = boxes[:, 0] - boxes[:, 2] / 2.0
    by1 = boxes[:, 1] - boxes[:, 3] / 2.0
    bx2 = boxes[:, 0] + boxes[:, 2] / 2.0
    by2 = boxes[:, 1] + boxes[:, 3] / 2.0
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    iou = inter / (area_a + area_b - inter + 1e-7)
    cover_candidate = inter / (area_a + 1e-7)
    cover_zone = inter / (area_b + 1e-7)
    stacked = np.maximum(np.maximum(iou, cover_candidate), cover_zone)
    return float(np.max(stacked))


def label_positions(img: np.ndarray, lines: int) -> list[tuple[int, int]]:
    """在图像顶部铺白底，返回每行文字的位置。底的高度不超过图像。"""
    height, width = img.shape[:2]
    band = min(height, 20 * lines)
    if band <= 0 or width <= 0:
        return []
    cv2.rectangle(img, (0, 0), (width, band), (255, 255, 255), -1)
    if lines == 1:
        baselines = [band - 4]
    else:
        baselines = [max(band // 2 - 2, 1), band - 4]
    return [(5, max(int(baseline), 1)) for baseline in baselines[:lines]]


def draw_label_on_numpy(
    img: np.ndarray,
    class_name: str | None = "",
    class_id: int | None = None,
    class_id_conf: float | None = None,
    color=(0, 255, 0),
    pos=(5, 15),
    font_scale=0.5,
    font=cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """在 pos 处写一行类别文字。有置信度时当作预测，否则当作真值。"""
    name = "" if class_name is None else str(class_name)
    id_text = "---" if class_id is None else f"{int(class_id):03d}"
    if class_id_conf is not None:
        text = f"pred   id:{id_text} c:{class_id_conf:.1f} n:{name:<15} "
    else:
        text = f"target id:{id_text} n:{name:<15}"
    cv2.putText(img, text, pos, font, font_scale, color, 1, cv2.LINE_AA)
    return img


def draw_target_and_predict_label_on_numpy(
    img: np.ndarray,
    class_name: str | None = None,
    class_id: int | None = None,
    class_name_pred: str | None = None,
    class_id_pred: int | None = None,
    class_id_conf: float | None = None,
) -> np.ndarray:
    """在图像顶部写下真值和预测。类别一致为绿色，不一致为红色。"""
    color = (0, 255, 0)
    has_target = class_id is not None
    has_pred = class_id_pred is not None
    if has_target and has_pred:
        if class_id != class_id_pred:
            color = (0, 0, 255)
        positions = label_positions(img, lines=2)
        if len(positions) == 2:
            draw_label_on_numpy(img, class_name, class_id, color=color, pos=positions[0])
            draw_label_on_numpy(
                img,
                class_name_pred,
                class_id_pred,
                class_id_conf,
                color=color,
                pos=positions[1],
            )
    elif has_target:
        positions = label_positions(img, lines=1)
        if positions:
            draw_label_on_numpy(img, class_name, class_id, color=color, pos=positions[0])
    elif has_pred:
        positions = label_positions(img, lines=1)
        if positions:
            draw_label_on_numpy(
                img,
                class_name_pred,
                class_id_pred,
                class_id_conf,
                color=color,
                pos=positions[0],
            )
    return img
