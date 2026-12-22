"""
对照 Ultralytics YOLOv8 的工具函数，验证 ``loss.object_detect`` 中
几何解码是否与官方前向一致。

说明
----
- **CIoU、make_anchors、DFL 期望 + dist2bbox**：与 ``ultralytics.utils`` 对齐（``allclose``）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import dist2bbox as u_dist2bbox
from ultralytics.utils.tal import make_anchors as u_make_anchors

from lovely_deep_learning.loss.object_detect import (
    _bbox_ciou,
    _dist2bbox,
    _dfl_decode,
    build_flat_anchor_points_and_strides_from_multiscale_feats,
    group_flat_v8_rows_per_image_by_batch_id,
)

_YOLO_PT = Path(__file__).resolve().parents[2] / "pretrained_models" / "yolov8n.pt"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_target_grouping_preserves_order_and_padding(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device)
    ids = torch.tensor([3, 0, 3, 1, 0, 3], device=device)
    values = torch.arange(30, device=device, dtype=torch.float32).reshape(6, 5)
    rows = torch.cat((ids[:, None], values), dim=1)
    expected = torch.zeros(5, 3, 5, device=device)
    for image_id in range(5):
        matches = values[ids == image_id]
        expected[image_id, :len(matches)] = matches
    torch.testing.assert_close(
        group_flat_v8_rows_per_image_by_batch_id(rows, 5, device), expected
    )
    assert group_flat_v8_rows_per_image_by_batch_id(rows[:0], 5, device).shape == (5, 0, 5)


def test_ciou_matches_ultralytics_bbox_iou_xyxy():
    """``_bbox_ciou`` 与 ``bbox_iou(..., xywh=False, CIoU=True)`` 在 xyxy 上应对齐。"""
    torch.manual_seed(0)
    box1 = torch.rand(32, 4) * 400
    box2 = torch.rand(32, 4) * 400
    for b in (box1, box2):
        b[:, 2] = b[:, 0] + b[:, 2].abs() + 1
        b[:, 3] = b[:, 1] + b[:, 3].abs() + 1

    ours = _bbox_ciou(box1, box2)
    ref = bbox_iou(box1, box2, xywh=False, CIoU=True).view(-1)
    assert ours.shape == ref.shape
    assert torch.allclose(ours, ref, atol=1e-5, rtol=1e-4)


def test_make_anchors_matches_ultralytics():
    """三层假特征图上的锚点与 stride 与 ``tal.make_anchors`` 一致。"""
    torch.manual_seed(1)
    b = 2
    feats = [
        torch.randn(b, 64, 80, 80),
        torch.randn(b, 128, 40, 40),
        torch.randn(b, 256, 20, 20),
    ]
    strides = torch.tensor([8.0, 16.0, 32.0])

    a1, s1 = build_flat_anchor_points_and_strides_from_multiscale_feats(feats, strides)
    a2, s2 = u_make_anchors(feats, strides, grid_cell_offset=0.5)
    assert torch.allclose(a1, a2, atol=0.0, rtol=0.0)
    assert torch.allclose(s1, s2, atol=0.0, rtol=0.0)


def test_dfl_decode_and_dist2bbox_match_ultralytics():
    """DFL softmax×proj + ``dist2bbox(xywh=False)`` 与官方解码路径一致（网格坐标系）。"""
    from ultralytics import YOLO

    if not _YOLO_PT.is_file():
        pytest.skip(f"missing weights: {_YOLO_PT}")

    m = YOLO(str(_YOLO_PT)).model
    det = m.model[-1]
    reg_max = int(det.reg_max)
    b = 1
    a = 80 * 80 + 40 * 40 + 20 * 20
    device = torch.device("cpu")
    pred_distri = torch.randn(b, a, 4 * reg_max, device=device)
    strides = det.stride.to(device)
    feats = [
        torch.zeros(b, 64, 80, 80, device=device),
        torch.zeros(b, 128, 40, 40, device=device),
        torch.zeros(b, 256, 20, 20, device=device),
    ]
    ap_u, st_u = u_make_anchors(feats, strides, 0.5)
    ap_u = ap_u.unsqueeze(0).expand(b, -1, -1)

    proj = torch.arange(reg_max, dtype=pred_distri.dtype, device=device)
    pd = pred_distri.view(b, a, 4, reg_max).softmax(-1).matmul(proj)
    pred_u = u_dist2bbox(pd, ap_u, xywh=False)

    pd_mine = _dfl_decode(pred_distri, reg_max)
    pred_m = _dist2bbox(pd_mine, ap_u)

    assert torch.allclose(pred_m, pred_u, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not _YOLO_PT.is_file(), reason="pretrained yolov8n.pt not found")
def test_ultralytics_v8_loss_finite_same_batch():
    """官方 ``v8DetectionLoss`` 在同一 ``batch`` 上可运行（供与上面对照，数值不要求相等）。"""
    from ultralytics import YOLO
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import v8DetectionLoss

    m = YOLO(str(_YOLO_PT)).model
    m.train()
    m.args = DEFAULT_CFG
    crit = v8DetectionLoss(m)

    b, h, w = 2, 640, 640
    img = torch.rand(b, 3, h, w)
    batch = {
        "img": img,
        "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        "cls": torch.tensor([0.0, 3.0, 5.0]),
        "bboxes": torch.tensor(
            [[0.5, 0.5, 0.1, 0.1], [0.2, 0.3, 0.05, 0.05], [0.4, 0.4, 0.1, 0.2]]
        ),
    }
    loss_vec, _ = m(batch)
    assert loss_vec.shape == (3,)
    assert torch.isfinite(loss_vec).all()
    preds = m.forward(batch["img"])
    loss_vec2, _ = crit(preds, batch)
    assert torch.allclose(loss_vec, loss_vec2)
