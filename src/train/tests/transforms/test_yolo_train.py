"""官方训练增强：mosaic 仿射输出边长，以及 nbs 累积。"""

from __future__ import annotations

import numpy as np

from lovely_deep_learning.module.yolo_optim import yolo_nbs_accumulate
from lovely_deep_learning.transforms.mosaic import mosaic4
from lovely_deep_learning.transforms.yolo_train import apply_yolo_train_augment


def test_yolo_nbs_accumulate_matches_official_formula():
    assert yolo_nbs_accumulate(16, 64) == (4, 1.0)
    assert yolo_nbs_accumulate(32, 64) == (2, 1.0)
    assert yolo_nbs_accumulate(48, 64) == (1, 0.75)


def test_mosaic_affine_outputs_imgsz_not_half_canvas():
    s = 64
    imgs, boxes, clses = [], [], []
    for i in range(4):
        im = np.full((s, s, 3), 40 + i, dtype=np.uint8)
        imgs.append(im)
        boxes.append(np.array([[8.0, 8.0, 40.0, 48.0]], dtype=np.float32))
        clses.append(np.array([0], dtype=np.int32))
    canvas, xyxy, cls = mosaic4(imgs, boxes, clses, imgsz=s, center=(s, s))
    assert canvas.shape[0] == 2 * s
    out, out_boxes, out_cls = apply_yolo_train_augment(
        canvas,
        xyxy,
        cls,
        imgsz=s,
        mosaic=True,
        scale=0.0,
        translate=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        fliplr=0.0,
    )
    assert out.shape[:2] == (s, s)
    assert len(out_boxes) == len(out_cls)
    assert len(out_boxes) > 0
    long_side = np.maximum(out_boxes[:, 2] - out_boxes[:, 0], out_boxes[:, 3] - out_boxes[:, 1])
    # 旧流程把 2s 画布整图缩到 s，框长边大约减半。官方中心裁切后应接近原框尺寸。
    assert float(np.median(long_side)) > 20.0
