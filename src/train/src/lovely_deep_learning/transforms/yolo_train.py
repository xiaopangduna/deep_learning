"""官方 YOLOv8 训练几何与颜色增强。

Mosaic 之后的 2s 画布带 ``mosaic_border=(-s/2, -s/2)``，再经 ``RandomPerspective``
输出 s。非拼图样本先 LetterBox 到 s，再做同样的 scale/translate。
随后按官方默认做 HSV 和左右翻转。灰度图跳过 HSV。
"""

from __future__ import annotations

import numpy as np
from ultralytics.data.augment import LetterBox, RandomFlip, RandomHSV, RandomPerspective
from ultralytics.utils.instance import Instances


def apply_yolo_train_augment(
    img: np.ndarray,
    xyxy: np.ndarray,
    cls: np.ndarray,
    *,
    imgsz: int,
    mosaic: bool,
    scale: float = 0.5,
    translate: float = 0.1,
    hsv_h: float = 0.015,
    hsv_s: float = 0.7,
    hsv_v: float = 0.4,
    fliplr: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把一张训练图收成 ``imgsz``，并同步像素 XYXY 框。

    Args:
        img: BGR 或单通道 uint8，形状 ``(H, W, C)``。
        xyxy: 像素框，形状 ``(N, 4)``。
        cls: 类别，形状 ``(N,)``。
        imgsz: 输出边长。拼图画布边长须为 ``2 * imgsz``。
        mosaic: 为真时按官方 mosaic border 做仿射，不再先 LetterBox。
        scale: 官方 ``scale``，0.5 表示 0.5 到 1.5。
        translate: 官方平移比例。
        hsv_h: 色相增益。
        hsv_s: 饱和度增益。
        hsv_v: 明度增益。
        fliplr: 左右翻转概率。

    Returns:
        增强后的图、框、类别。
    """
    image = np.asarray(img)
    if image.ndim == 2:
        image = image[:, :, None]
    boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(cls, dtype=np.float32).reshape(-1, 1)
    labels = {
        "img": np.ascontiguousarray(image),
        "cls": classes,
        "instances": Instances(
            boxes,
            segments=np.zeros((0, 0, 2), dtype=np.float32),
            bbox_format="xyxy",
            normalized=False,
        ),
    }
    size = int(imgsz)
    if mosaic:
        labels["mosaic_border"] = (-size // 2, -size // 2)
    else:
        labels = LetterBox(new_shape=(size, size), scaleup=True)(labels)
    labels = RandomPerspective(
        degrees=0.0,
        translate=float(translate),
        scale=float(scale),
        shear=0.0,
        perspective=0.0,
        pre_transform=None,
    )(labels)
    labels = RandomHSV(hgain=float(hsv_h), sgain=float(hsv_s), vgain=float(hsv_v))(labels)
    labels = RandomFlip(direction="horizontal", p=float(fliplr))(labels)
    labels["instances"].convert_bbox(format="xyxy")
    out_boxes = np.asarray(labels["instances"].bboxes, dtype=np.float32).reshape(-1, 4)
    out_cls = np.asarray(labels["cls"], dtype=np.int32).reshape(-1)
    return np.ascontiguousarray(labels["img"]), out_boxes, out_cls
