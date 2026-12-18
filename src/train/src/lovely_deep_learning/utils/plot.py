# -*- coding: utf-8 -*-
"""
@File    :   plot.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   BGR 图的拼接、检测框绘制，以及 matplotlib 图转 RGB。
"""

from __future__ import annotations

import cv2
import numpy as np

from .box import greedy_match_pred_gt_iou


def ensure_agg_backend() -> None:
    """把 matplotlib 切到不弹窗的 Agg 后端。"""
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)


def rgb_from_matplotlib_figure(fig) -> np.ndarray:
    """把 matplotlib 图收成 RGB uint8，并关闭这张图。

    Args:
        fig: 已经画好的 matplotlib 图。

    Returns:
        HWC 排列的 RGB uint8 图。

    Raises:
        RuntimeError: PNG 编码后再解码失败。
    """
    import io

    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    plt.close(fig)
    encoded = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("统计图编码失败")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def hstack_bgr_left_right_resize_right_to_match_left_with_gray_separator(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
) -> np.ndarray:
    """
    水平拼接 ``left_bgr | 灰条 | right_bgr``（BGR，``H×W×3``）。

    若左右 ``(H,W)`` 不一致，将 **右侧** 双线性缩放到与 **左侧** 相同的高与宽；中间为固定宽度灰度分隔列。
    """
    h, wl = left_bgr.shape[:2]
    hr, wr = right_bgr.shape[:2]
    if (h, wl) != (hr, wr):
        right_bgr = cv2.resize(right_bgr, (wl, h), interpolation=cv2.INTER_LINEAR)
    gap_w = 3
    sep = np.full((h, gap_w, 3), 220, dtype=np.uint8)
    return np.hstack([left_bgr, sep, right_bgr])


def draw_target_and_predict_label_on_numpy(
    image: np.ndarray,
    bboxes_pred: np.ndarray,
    classes_pred: np.ndarray,
    bboxes_gt: np.ndarray,
    classes_gt: np.ndarray,
    class_names: dict[int, str] | None = None,
    pred_scores: np.ndarray | None = None,
    match_by_iou: bool = True,
    iou_match_threshold: float = 0.5,
    color_match: tuple[int, int, int] = (80, 240, 120),
    color_mismatch: tuple[int, int, int] = (30, 30, 210),
    color_pred: tuple[int, int, int] = (0, 140, 255),
    color_gt: tuple[int, int, int] = (80, 240, 120),
    gap_px: int = 3,
    gap_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 2,
    cached_match: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """左边画预测框，右边画真值框，再拼成一张图。

    按类别和 IoU 贪心匹配时，配上的框用 color_match，其余用 color_mismatch。
    有置信度时，预测框按分数从高到低匹配。不匹配时左右各用一种颜色。

    Args:
        image: BGR 图像。函数不改这张图。
        bboxes_pred: 预测框，像素 XYXY。
        classes_pred: 预测类别。
        bboxes_gt: 真值框，像素 XYXY。
        classes_gt: 真值类别。
        class_names: 类别 id 到名称。
        pred_scores: 与预测框等长的置信度。
        match_by_iou: 是否按 IoU 和类别着色。
        iou_match_threshold: IoU 阈值。
        color_match: 匹配上的框的颜色。
        color_mismatch: 没匹配上的框的颜色。
        color_pred: 不做匹配时左侧的颜色。
        color_gt: 不做匹配时右侧的颜色。
        gap_px: 左右图之间的分隔宽度。
        gap_color: 分隔条颜色。
        thickness: 线宽。
        cached_match: 已经算好的匹配结果。有值时不再重算。

    Returns:
        左右拼接后的 BGR 图像。右侧尺寸不同时先缩放到与左侧一致。
    """
    left = image.copy()
    right = image.copy()
    bboxes_pred = np.asarray(bboxes_pred, dtype=np.float32).reshape(-1, 4)
    classes_pred = np.asarray(classes_pred).reshape(-1)
    bboxes_gt = np.asarray(bboxes_gt, dtype=np.float32).reshape(-1, 4)
    classes_gt = np.asarray(classes_gt).reshape(-1)
    n_p, n_g = bboxes_pred.shape[0], bboxes_gt.shape[0]

    if match_by_iou:
        _paint_iou_sides(
            left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
            n_p, n_g, class_names, pred_scores, iou_match_threshold,
            color_match, color_mismatch, color_pred, color_gt, thickness, cached_match,
        )
    else:
        _paint_plain_sides(
            left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
            class_names, pred_scores, color_pred, color_gt, thickness,
        )
    return _join_side_by_side(left, right, gap_px, gap_color)


def draw_label_on_numpy(
    image: np.ndarray,
    bboxes: np.ndarray,
    classes: np.ndarray,
    class_names: dict[int, str] | None = None,
    colors: list[tuple[int, int, int]] | None = [(0, 255, 0)],
    thickness: int = 2,
    scores: np.ndarray | None = None,
    box_colors: np.ndarray | None = None,
) -> np.ndarray:
    """在图像上画像素 XYXY 框和类别文字。

    Args:
        image: BGR 图像。函数会直接改这张图。
        bboxes: 每行是 x1、y1、x2、y2，单位是像素。
        classes: 与框一一对应的类别 id。
        class_names: 类别 id 到名称。空则用类别数字。
        colors: BGR 颜色。多于一种时按类别轮换。
        thickness: 线宽。
        scores: 与框一一对应的置信度，写在名称后面。
        box_colors: 逐框 BGR。有值时优先于 colors。

    Returns:
        画完的图像，就是传入的那一张。
    """
    h_img, w_img = image.shape[:2]
    if colors is None:
        colors = [(0, 255, 0)]
    for i, (bbox, cls_id) in enumerate(zip(bboxes, classes)):
        _draw_one_xyxy(
            image, bbox, cls_id, i, class_names, colors, thickness, scores, box_colors,
            h_img, w_img,
        )
    return image


def _paint_iou_sides(
    left,
    right,
    bboxes_pred,
    classes_pred,
    bboxes_gt,
    classes_gt,
    n_p,
    n_g,
    class_names,
    pred_scores,
    iou_match_threshold,
    color_match,
    color_mismatch,
    color_pred,
    color_gt,
    thickness,
    cached_match,
):
    """按 IoU 匹配结果把预测画在左侧、真值画在右侧。"""
    pred_colors, gt_colors = _iou_box_colors(
        bboxes_pred, classes_pred, bboxes_gt, classes_gt, n_p, n_g,
        pred_scores, iou_match_threshold, color_match, color_mismatch, cached_match,
    )
    draw_label_on_numpy(
        left,
        bboxes_pred,
        classes_pred,
        class_names=class_names,
        colors=[color_pred],
        thickness=thickness,
        scores=pred_scores,
        box_colors=pred_colors,
    )
    draw_label_on_numpy(
        right,
        bboxes_gt,
        classes_gt,
        class_names=class_names,
        colors=[color_gt],
        thickness=thickness,
        scores=None,
        box_colors=gt_colors,
    )


def _iou_box_colors(
    bboxes_pred, classes_pred, bboxes_gt, classes_gt, n_p, n_g,
    pred_scores, iou_match_threshold, color_match, color_mismatch, cached_match,
):
    """按 IoU 匹配结果给出预测框和真值框的颜色。"""
    if cached_match is not None:
        pred_ok, gt_ok = cached_match
    else:
        pred_order = None
        if pred_scores is not None and n_p > 0:
            pred_order = np.argsort(-np.asarray(pred_scores, dtype=np.float32))
        pred_ok, gt_ok = greedy_match_pred_gt_iou(
            bboxes_pred, classes_pred, bboxes_gt, classes_gt,
            float(iou_match_threshold), pred_order=pred_order,
        )
    cm = np.array(color_match, dtype=np.uint8)
    mismatch = np.array(color_mismatch, dtype=np.uint8)
    pred_colors = np.tile(mismatch, (max(n_p, 1), 1))[:n_p] if n_p else np.zeros((0, 3), dtype=np.uint8)
    gt_colors = np.tile(mismatch, (max(n_g, 1), 1))[:n_g] if n_g else np.zeros((0, 3), dtype=np.uint8)
    if n_p:
        pred_colors[pred_ok] = cm
    if n_g:
        gt_colors[gt_ok] = cm
    return pred_colors, gt_colors


def _paint_plain_sides(
    left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
    class_names, pred_scores, color_pred, color_gt, thickness,
):
    """不按匹配结果着色，左侧画预测，右侧画真值。"""
    draw_label_on_numpy(
        left, bboxes_pred, classes_pred, class_names=class_names,
        colors=[color_pred], thickness=thickness, scores=pred_scores,
    )
    draw_label_on_numpy(
        right, bboxes_gt, classes_gt, class_names=class_names,
        colors=[color_gt], thickness=thickness, scores=None,
    )


def _join_side_by_side(left, right, gap_px, gap_color):
    """左右拼图。右侧尺寸不同时先缩放到左侧。"""
    h, wl = left.shape[:2]
    hr, wr = right.shape[:2]
    if (h, wl) != (hr, wr):
        right = cv2.resize(right, (wl, h), interpolation=cv2.INTER_LINEAR)
    sep = np.full((h, max(gap_px, 0), 3), np.asarray(gap_color, dtype=np.uint8), dtype=np.uint8)
    return np.hstack([left, sep, right])


def _draw_one_xyxy(
    image, bbox, cls_id, i, class_names, colors, thickness, scores, box_colors, h_img, w_img,
):
    """在图上画一个像素 XYXY 框和类别文字。"""
    x1, y1, x2, y2 = (float(bbox[j]) for j in range(4))
    x1 = int(round(max(0, min(x1, w_img - 1))))
    x2 = int(round(max(0, min(x2, w_img - 1))))
    y1 = int(round(max(0, min(y1, h_img - 1))))
    y2 = int(round(max(0, min(y2, h_img - 1))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if box_colors is not None and i < box_colors.shape[0]:
        color = (int(box_colors[i, 0]), int(box_colors[i, 1]), int(box_colors[i, 2]))
    elif len(colors) > 1:
        color = colors[cls_id % len(colors)]
    else:
        color = colors[0]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    label = f"Class: {cls_id}"
    if class_names and cls_id in class_names:
        label = class_names[cls_id]
    if scores is not None and i < len(scores):
        label = f"{label} {float(scores[i]):.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
    cv2.rectangle(image, (x1, y1 - text_size[1] - 10), (x1 + text_size[0], y1), color, -1)
    # 浅色底用深字，深色底用浅字。
    luminance = 0.114 * float(color[0]) + 0.587 * float(color[1]) + 0.299 * float(color[2])
    text_color = (20, 20, 20) if luminance >= 150 else (245, 245, 245)
    cv2.putText(image, label, (x1, y1 - 5), font, font_scale, text_color, 1, cv2.LINE_AA)
