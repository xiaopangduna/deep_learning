"""YOLOv8 验证预处理。每张图单独 letterbox 成 ``imgsz×imgsz``。

没有颜色和几何增强，也不按 batch 改目标高宽。每张图两步：

1. 长边用 ``ceil`` 缩到 ``imgsz``，小图也会放大。插值是 ``cv2.INTER_LINEAR``。
2. ``LetterBox(scaleup=False)``：不再放大，只 pad（目标比当前图小时才会再缩小）。
   居中 pad 用 ``round(d ± 0.1)``，填充 114。框按 LetterBox 的浮点 ``r`` 缩放，
   而不是按取整后的宽高比。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
from torchvision import tv_tensors

from .mosaic import resize_long_side
from .yolo_aug import cv_border_value, keep_hwc


def letterbox_scaleup_false(
    img: np.ndarray,
    boxes: np.ndarray,
    dst_hw: tuple[int, int],
    fill: int = 114,
) -> tuple[np.ndarray, np.ndarray]:
    """``LetterBox(scaleup=False, center=True)``。框乘浮点 ``r``，再加整数 pad。"""
    src_h, src_w = int(img.shape[0]), int(img.shape[1])
    dst_h, dst_w = int(dst_hw[0]), int(dst_hw[1])
    r = min(dst_h / src_h, dst_w / src_w)
    r = min(r, 1.0)
    new_w = int(round(src_w * r))
    new_h = int(round(src_h * r))
    dw = float(dst_w - new_w)
    dh = float(dst_h - new_h)
    dw /= 2.0
    dh /= 2.0
    if boxes.size == 0:
        boxes = np.zeros((0, 4), dtype=np.float32)
    else:
        boxes = np.asarray(boxes, dtype=np.float32).copy()
        boxes[:, [0, 2]] *= r
        boxes[:, [1, 3]] *= r
    if (src_h, src_w) != (new_h, new_w):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    img = keep_hwc(
        cv2.copyMakeBorder(
            img,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=cv_border_value(img, int(fill)),
        )
    )
    if boxes.size:
        boxes[:, [0, 2]] += left
        boxes[:, [1, 3]] += top
    return img, boxes


def official_val_bgr(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
    dst_hw: tuple[int, int],
    imgsz: int,
    fill: int = 114,
) -> tuple[np.ndarray, np.ndarray]:
    """先长边 ``ceil`` 到 ``imgsz``，再 ``LetterBox(scaleup=False)`` 到 ``dst_hw``。"""
    img, boxes = resize_long_side(img, boxes_xyxy, int(imgsz))
    return letterbox_scaleup_false(img, boxes, dst_hw, fill=fill)


class YOLOv8ValAugment:
    """验证预处理。``reads_dataset`` 为真时 Dataset 以 ``transform(index, dataset)`` 调用。

    每张图 letterbox 成 ``imgsz×imgsz``。``channels=1`` 时用灰度读取，不做 BGR→RGB。
    ``/255`` 由 ``model_float_images`` 完成。
    """

    reads_dataset = True

    def __init__(
        self,
        imgsz: int = 640,
        fill: int = 114,
        channels: int = 3,
    ) -> None:
        if int(channels) not in (1, 3):
            raise ValueError(f"channels 须为 1 或 3，当前 {channels}")
        self.imgsz = int(imgsz)
        self.fill = int(fill)
        self.channels = int(channels)
        self._dataset: Any = None

    def bind(self, dataset: Any) -> None:
        """记下 Dataset，并缓存标签。验证和测试可以共用同一个变换对象。"""
        self._dataset = dataset
        dataset.image_channels = self.channels
        if getattr(dataset, "_has_label", False):
            dataset.prepare_label_cache()

    def __call__(self, index: Any, dataset: Any = None):
        """有标签时 ``index`` 是样本下标；无标签预测传入 RGB uint8 图，按正方形 letterbox。"""
        if not isinstance(index, (int, np.integer)):
            return self._letterbox_tensor(index)
        dataset = self._dataset if dataset is None else dataset
        if dataset is None:
            raise RuntimeError("YOLOv8ValAugment 须先 bind 到 ObjectDetectDataset")
        index = int(index)
        path = dataset._img_paths[index]
        flag = cv2.IMREAD_GRAYSCALE if self.channels == 1 else cv2.IMREAD_COLOR
        img = cv2.imread(path, flag)
        if img is None:
            raise FileNotFoundError(path)
        if img.ndim == 2:
            img = img[:, :, None]
        _cls, rel = dataset._labels[index]
        h0, w0 = int(img.shape[0]), int(img.shape[1])
        if rel.size == 0:
            xyxy = np.zeros((0, 4), dtype=np.float32)
        else:
            from ..dataset.object_detect import ObjectDetectDataset

            xyxy = ObjectDetectDataset.convert_bboxes_from_cxcywh_relative_to_xyxy_absolute(
                rel, (h0, w0)
            )
        img, xyxy = official_val_bgr(
            img, xyxy, (self.imgsz, self.imgsz), self.imgsz, self.fill
        )
        return _pack_image(img, xyxy, dataset._labels[index][0])

    def _letterbox_tensor(self, img_tv: torch.Tensor) -> torch.Tensor:
        """无标签预测：长边 ceil 到 ``imgsz`` 后 pad 成正方形。"""
        chw = img_tv.detach().cpu()
        if chw.dtype != torch.uint8:
            raise TypeError("无标签验证变换期望 uint8 RGB (C, H, W)")
        hwc = chw.permute(1, 2, 0).numpy()
        if self.channels == 1 and hwc.shape[-1] == 3:
            hwc = cv2.cvtColor(hwc, cv2.COLOR_RGB2GRAY)[:, :, None]
        elif self.channels == 3 and hwc.shape[-1] == 3:
            hwc = cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR)
        elif hwc.ndim == 2:
            hwc = hwc[:, :, None]
        boxes = np.zeros((0, 4), dtype=np.float32)
        hwc, _boxes = official_val_bgr(
            hwc, boxes, (self.imgsz, self.imgsz), self.imgsz, self.fill
        )
        packed, _cls, _boxes_tv = _pack_image(hwc, boxes, np.zeros((0,), dtype=np.int32))
        return packed


def _pack_image(
    bgr: np.ndarray,
    xyxy: np.ndarray,
    cls: np.ndarray,
) -> tuple[tv_tensors.Image, torch.Tensor, tv_tensors.BoundingBoxes]:
    if bgr.ndim == 2:
        bgr = bgr[:, :, None]
    if bgr.shape[-1] == 1:
        chw_np = np.ascontiguousarray(bgr)
    else:
        chw_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img_tv = tv_tensors.Image(torch.from_numpy(chw_np).permute(2, 0, 1).contiguous())
    out_h, out_w = int(chw_np.shape[0]), int(chw_np.shape[1])
    bboxes_tv = tv_tensors.BoundingBoxes(
        torch.from_numpy(np.ascontiguousarray(xyxy, dtype=np.float32)),
        format="XYXY",
        canvas_size=(out_h, out_w),
    )
    cls_t = torch.from_numpy(np.asarray(cls, dtype=np.int32).copy())
    return img_tv, cls_t, bboxes_tv
