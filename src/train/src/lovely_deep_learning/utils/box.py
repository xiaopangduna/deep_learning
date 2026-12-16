# -*- coding: utf-8 -*-
"""
@File    :   box.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   检测框的几何转换、IoU 和预测框匹配。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def iou_xyxy_pair(a: np.ndarray, b: np.ndarray) -> float:
    """计算一对像素 XYXY 框的 IoU。

    Args:
        a: 第一个框，四个数为 x1、y1、x2、y2。
        b: 第二个框，顺序与 a 相同。

    Returns:
        交并比。并集加上一个很小的数，避免除零。
    """
    ax1, ay1, ax2, ay2 = (float(a[i]) for i in range(4))
    bx1, by1, bx2, by2 = (float(b[i]) for i in range(4))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-7
    return inter / union


def greedy_match_pred_gt_iou(
    bboxes_pred: np.ndarray,
    classes_pred: np.ndarray,
    bboxes_gt: np.ndarray,
    classes_gt: np.ndarray,
    iou_threshold: float,
    pred_order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """在同一类别内按 IoU 贪心匹配预测框和真值框。

    每个真值框最多匹配一个预测框，每个预测框最多匹配一个真值框。

    Args:
        bboxes_pred: 预测框，像素 XYXY。
        classes_pred: 预测类别。
        bboxes_gt: 真值框，像素 XYXY。
        classes_gt: 真值类别。
        iou_threshold: 低于该值不算匹配。
        pred_order: 预测框的匹配顺序。空则按原下标。

    Returns:
        pred_matched、gt_matched。长度分别为预测框数和真值框数。
    """
    n_p = int(bboxes_pred.shape[0])
    n_g = int(bboxes_gt.shape[0])
    pred_matched = np.zeros(n_p, dtype=bool)
    gt_matched = np.zeros(n_g, dtype=bool)
    if pred_order is None:
        pred_order = np.arange(n_p)
    for pi in pred_order:
        best_j, best_iou = -1, -1.0
        cp = int(classes_pred[pi])
        for gj in range(n_g):
            if gt_matched[gj]:
                continue
            if cp != int(classes_gt[gj]):
                continue
            iou = iou_xyxy_pair(bboxes_pred[pi], bboxes_gt[gj])
            if iou > best_iou:
                best_iou = iou
                best_j = gj
        if best_j >= 0 and best_iou >= iou_threshold:
            pred_matched[pi] = True
            gt_matched[best_j] = True
    return pred_matched, gt_matched


def cxcywh_pixels_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """把像素中心宽高框转成像素 XYXY。

    Args:
        boxes: 最后一维为 cx、cy、w、h。

    Returns:
        最后一维为 x1、y1、x2、y2。
    """
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), dim=-1
    )


def xyxy_pixels_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """把像素 XYXY 转成像素中心宽高。

    Args:
        boxes: 最后一维为 x1、y1、x2、y2。

    Returns:
        最后一维为 cx、cy、w、h。
    """
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        ((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1), dim=-1
    )


def cxcywh_pixels_to_xyxy_numpy(boxes: np.ndarray) -> np.ndarray:
    """把像素中心宽高框转成像素 XYXY。

    Args:
        boxes: 每行是 cx、cy、w、h。

    Returns:
        每行是 x1、y1、x2、y2。几何与 cxcywh_pixels_to_xyxy 相同。
    """
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - w * 0.5
    y1 = cy - h * 0.5
    x2 = cx + w * 0.5
    y2 = cy + h * 0.5
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def boxes_layout_to_xyxy_numpy(boxes: np.ndarray, box_format: str) -> np.ndarray:
    """把检测框转成像素 XYXY。

    Args:
        boxes: 每行四个数。
        box_format: xyxy、cxcywh 或 xywh。xywh 是左上角加宽高。

    Returns:
        像素 XYXY。不认识的格式原样返回。空框返回零行四列。
    """
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    bf = box_format.lower()
    b = boxes.reshape(-1, 4).astype(np.float32)
    if bf == "xyxy":
        return b
    if bf == "cxcywh":
        return cxcywh_pixels_to_xyxy_numpy(b)
    if bf == "xywh":
        x1, y1, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        return np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)
    return b


def metric_pred_item_to_xyxy_cls_score_numpy(
    pr: dict[str, Any],
    box_format: str,
    conf_thres: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """取出一张图的预测框、类别和分数。

    Args:
        pr: 含 boxes、scores、labels。
        box_format: boxes 的排列方式。
        conf_thres: 分数下限。空则不过滤。

    Returns:
        像素 XYXY、类别、分数。
    """
    pb = pr["boxes"].detach().cpu().float().numpy()
    ps = pr["scores"].detach().cpu().float().numpy()
    plb = pr["labels"].detach().cpu().numpy().astype(np.int32)
    if conf_thres is not None:
        m = ps >= float(conf_thres)
        pb, ps, plb = pb[m], ps[m], plb[m]
    pb_xyxy = boxes_layout_to_xyxy_numpy(pb, box_format)
    return pb_xyxy, plb, ps


def xyxy_abs_pixels_to_xywh_norm(
    xyxy: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """把像素 XYXY 转成归一化中心宽高。

    Args:
        xyxy: 像素框。
        height: 图像高。
        width: 图像宽。

    Returns:
        最后一维为 cx、cy、w、h，相对图像宽高。
    """
    x1 = xyxy[..., 0]
    y1 = xyxy[..., 1]
    x2 = xyxy[..., 2]
    y2 = xyxy[..., 3]
    w = float(width)
    h = float(height)
    cx = (x1 + x2) * 0.5 / w
    cy = (y1 + y2) * 0.5 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack((cx, cy, bw, bh), dim=-1)
