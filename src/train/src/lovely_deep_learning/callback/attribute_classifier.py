# -*- coding: utf-8 -*-
"""
@File    :   attribute_classifier.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   多属性分类的可视化、测试评估和预测落盘。
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

import cv2
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torchvision.utils import make_grid

from .sample_batch import TrainValSamplePicker
from ..dataset.base import BaseDataset
from ..utils.batch import model_float_images, stack_batch_images
from ..utils.image import convert_img_from_numpy_to_tensor_uint8


logger = logging.getLogger(__name__)

COLOR_TP: tuple[int, int, int] = (0, 170, 0)
COLOR_FP: tuple[int, int, int] = (0, 0, 220)
COLOR_FN: tuple[int, int, int] = (0, 140, 255)
COLOR_PRED: tuple[int, int, int] = (220, 120, 0)
COLOR_NONE: tuple[int, int, int] = (120, 120, 120)

_KIND_COLOR = {
    "tp": COLOR_TP,
    "fp": COLOR_FP,
    "fn": COLOR_FN,
    "pred": COLOR_PRED,
}
_KIND_ORDER = {"fp": 0, "fn": 1, "tp": 2, "pred": 3}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def attribute_display_name(column: str) -> str:
    """去掉 CSV 列名的 ``attr_`` 前缀。

    Args:
        column: 属性列名。

    Returns:
        去掉前缀后的显示名。没有前缀时返回原文本。
    """
    text = str(column)
    if text.startswith("attr_"):
        return text[len("attr_") :]
    return text


def visible_attribute_rows(
    names: list[str],
    probs: torch.Tensor | np.ndarray,
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray | None = None,
) -> list[tuple[str, float, str]]:
    """返回要画出来的属性行。

    种类是 ``tp`` / ``fp`` / ``fn``。没有真值时，预测为 1 的是 ``pred``。
    真值和预测都是 0 的属性丢掉。误报、漏报排在前面，同一种类里概率高的在前。

    Args:
        names: 与预测对齐的属性名。
        probs: 每个属性的概率。
        pred: 每个属性的 0/1 预测。
        target: 每个属性的真值。为空时只保留预测为 1 的属性。

    Returns:
        ``(名字, 概率, 种类)`` 列表。

    Raises:
        ValueError: 属性名、预测和概率的个数不一致。
        ValueError: 真值与预测的形状不一致。
    """
    pred_b = _as_numpy_binary(pred)
    prob_v = np.asarray(probs, dtype=np.float64).reshape(-1)
    target_b = None if target is None else _as_numpy_binary(target)
    if pred_b.shape[0] != len(names) or prob_v.shape[0] != len(names):
        raise ValueError(
            f"属性名 {len(names)} 个，预测 {pred_b.shape[0]} 个，概率 {prob_v.shape[0]} 个"
        )
    if target_b is not None and target_b.shape != pred_b.shape:
        raise ValueError(f"真值 {target_b.shape} 与预测 {pred_b.shape} 形状不一致")

    rows: list[tuple[str, float, str]] = []
    for index, name in enumerate(names):
        turned_on = bool(pred_b[index])
        probability = float(prob_v[index])
        if target_b is None:
            if turned_on:
                rows.append((name, probability, "pred"))
            continue
        labeled = bool(target_b[index])
        if not turned_on and not labeled:
            continue
        if turned_on and labeled:
            kind = "tp"
        elif turned_on:
            kind = "fp"
        else:
            kind = "fn"
        rows.append((name, probability, kind))
    rows.sort(key=lambda item: (_KIND_ORDER[item[2]], -item[1], item[0]))
    return rows


def render_attribute_panel(
    face_bgr: np.ndarray,
    rows: list[tuple[str, float, str]],
    *,
    with_target: bool,
) -> np.ndarray:
    """把脸和要显示的属性拼成一张图。

    左边是脸，右边是属性。每种结果前面有一块纯色，便于和文字颜色对照。

    Args:
        face_bgr: HWC 排列的 BGR 脸图。
        rows: :func:`visible_attribute_rows` 返回的属性行。
        with_target: 为真时画出真值对照图例。

    Returns:
        左边脸、右边属性栏的 BGR 图。

    Raises:
        ValueError: 脸图不是三通道。
    """
    face = np.ascontiguousarray(face_bgr)
    if face.ndim != 3 or face.shape[2] != 3:
        raise ValueError(f"脸图须为 HWC BGR，收到 {face.shape}")

    scale = 0.4
    thickness = 1
    line_h = 16
    pad = 6
    swatch = 8
    legend = [("both", "tp"), ("pred-only", "fp"), ("gt-only", "fn")] if with_target else [("pred", "pred")]
    lines = [(f"{name}  {prob:.2f}", kind) for name, prob, kind in rows]
    if not lines:
        lines = [("all negative", "none")]

    def text_width(text: str) -> int:
        """返回这段文字在当前字体下的像素宽度。"""
        (width, _), _ = cv2.getTextSize(text, _FONT, scale, thickness)
        return int(width)

    content_w = max(text_width(text) for text, _ in lines)
    content_w = max(content_w, sum(text_width(text) + swatch + 12 for text, _ in legend))
    panel_w = content_w + pad * 2 + swatch + 6
    panel_h = max(face.shape[0], pad + line_h + line_h * len(lines) + pad)
    panel = np.full((panel_h, panel_w, 3), 255, dtype=np.uint8)

    cursor_x = pad
    legend_y = pad + 11
    for text, kind in legend:
        _swatch(panel, cursor_x, legend_y - 8, _KIND_COLOR[kind])
        cursor_x += swatch + 4
        cv2.putText(panel, text, (cursor_x, legend_y), _FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
        cursor_x += text_width(text) + 10

    y = legend_y + line_h
    for text, kind in lines:
        color = COLOR_NONE if kind == "none" else _KIND_COLOR[kind]
        _swatch(panel, pad, y - 8, color)
        cv2.putText(
            panel,
            text,
            (pad + swatch + 4, y),
            _FONT,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += line_h

    if face.shape[0] < panel_h:
        padded = np.full((panel_h, face.shape[1], 3), 255, dtype=np.uint8)
        padded[: face.shape[0]] = face
        face = padded
    gap = np.full((panel_h, 4, 3), 255, dtype=np.uint8)
    return np.concatenate([face, gap, panel], axis=1)


def render_attribute_rate_chart(
    names: list[str],
    positive_rate: np.ndarray,
    precision: np.ndarray,
    recall: np.ndarray,
) -> np.ndarray:
    """画出正样本比例、精确率和召回率。稀有属性在上。

    Args:
        names: 属性名。
        positive_rate: 各属性的正样本比例。
        precision: 各属性的精确率。
        recall: 各属性的召回率。

    Returns:
        RGB uint8 图。没有正例或预测的位置留空。
    """
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    labels = [attribute_display_name(name) for name in names]
    positive = np.asarray(positive_rate, dtype=np.float64)
    precise = np.asarray(precision, dtype=np.float64)
    recalled = np.asarray(recall, dtype=np.float64)
    order = _order_by_ascending(positive)
    labels = [labels[index] for index in order]
    positive, precise, recalled = positive[order], precise[order], recalled[order]
    y = np.arange(len(labels))
    height = 0.25
    fig, axis = plt.subplots(figsize=(8.0, max(4.8, 0.32 * len(labels) + 1.2)))
    axis.barh(y - height, positive, height, label="positive rate", color="#B0B0B0")
    axis.barh(y, precise, height, label="precision", color="#4C78A8")
    axis.barh(y + height, recalled, height, label="recall", color="#F58518")
    axis.set_xlim(0.0, 1.0)
    axis.set_yticks(y)
    axis.set_yticklabels(labels, fontsize=8)
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _rgb_from_matplotlib_figure(fig)


# 分析表里的比率都在验证集选出的阈值上计算。AP 与阈值无关。
# 分母为 0 的位置是 NaN。训练日志里的准确率仍用后处理的 0.5，不读这些列。
_RATE_COLUMNS = (
    "ap",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "balanced_accuracy",
    "specificity",
    "positive_rate",
    "ap_minus_positive_rate",
)
_COUNT_COLUMNS = (
    "tp",
    "fp",
    "tn",
    "fn",
    "gt_positive",
    "gt_negative",
    "pred_positive",
    "pred_negative",
    "count",
)
_METRIC_DISPLAY_COLUMNS = (
    "ap",
    "threshold",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "balanced_accuracy",
    "specificity",
    "positive_rate",
    "ap_minus_positive_rate",
    "tp",
    "fp",
    "tn",
    "fn",
    "gt_positive",
    "gt_negative",
    "pred_positive",
    "pred_negative",
    "count",
)
_RANK_COLUMNS = (
    "ap",
    "positive_rate",
    "ap_minus_positive_rate",
    "threshold",
    "f1",
    "precision",
    "recall",
)
_F1_THRESHOLD_GRID = np.round(np.arange(1, 100) / 100.0, 2)


class AttributeCount:
    """逐属性累计混淆矩阵，并保留概率以便计算排序指标。

    Methods:
        update: 累计一个 batch 的预测、真值和概率。
        score_matrix: 返回累计的概率和真值。
        accuracy_recall: 返回各属性的准确率和召回率。
        summary: 返回各属性的计数和比率。

    Attributes:
        correct: 各属性预测正确的样本数。尚未累计时为 ``None``。
        tp: 各属性的真阳性数。尚未累计时为 ``None``。
        fp: 各属性的假阳性数。尚未累计时为 ``None``。
        gt_pos: 各属性的真值阳性数。尚未累计时为 ``None``。
        count: 已经累计的样本数。
    """

    def __init__(self) -> None:
        """准备空的累计器。"""
        self.correct: torch.Tensor | None = None
        self.tp: torch.Tensor | None = None
        self.fp: torch.Tensor | None = None
        self.gt_pos: torch.Tensor | None = None
        self.count = 0
        self._scores: list[torch.Tensor] = []
        self._labels: list[torch.Tensor] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, probs: torch.Tensor | None = None) -> None:
        """累计一个 batch 的预测、真值和可选概率。

        Args:
            pred: 形状为 ``(N, A)`` 的预测。
            target: 形状为 ``(N, A)`` 的真值。
            probs: 形状为 ``(N, A)`` 的概率。为空时不保留排序分数。

        Raises:
            ValueError: 预测与真值的形状不一致。
            ValueError: 属性数与已经累计的属性数不一致。
            ValueError: 概率与真值的形状不一致。
        """
        pred_b = _as_binary_tensor(pred)
        target_b = _as_binary_tensor(target)
        if pred_b.shape != target_b.shape:
            raise ValueError(f"预测 {tuple(pred_b.shape)} 与真值 {tuple(target_b.shape)} 形状不一致")
        correct = pred_b.eq(target_b).sum(dim=0).to(torch.int64)
        tp = (pred_b & target_b).sum(dim=0).to(torch.int64)
        fp = (pred_b & ~target_b).sum(dim=0).to(torch.int64)
        positive = target_b.sum(dim=0).to(torch.int64)
        if self.correct is None:
            self.correct = correct
            self.tp = tp
            self.fp = fp
            self.gt_pos = positive
        elif self.correct.shape != correct.shape:
            raise ValueError(
                f"属性数从 {self.correct.shape[0]} 变成 {correct.shape[0]}"
            )
        else:
            self.correct += correct
            self.tp += tp
            self.fp += fp
            self.gt_pos += positive
        self.count += int(pred_b.shape[0])
        if probs is None:
            return
        scores = probs.detach().cpu().float()
        if scores.shape != target_b.shape:
            raise ValueError(f"概率 {tuple(scores.shape)} 与真值 {tuple(target_b.shape)} 形状不一致")
        self._scores.append(scores)
        self._labels.append(target_b.to(torch.int64))

    def score_matrix(self) -> tuple[np.ndarray, np.ndarray] | None:
        """返回累计的概率和真值。

        Returns:
            概率矩阵和真值矩阵。没有保留概率时为 ``None``。
        """
        if not self._scores:
            return None
        return (
            torch.cat(self._scores, dim=0).numpy().astype(np.float64, copy=False),
            torch.cat(self._labels, dim=0).numpy().astype(np.int64, copy=False),
        )

    def accuracy_recall(self) -> tuple[np.ndarray, np.ndarray]:
        """返回各属性的准确率和召回率。

        Returns:
            准确率数组和召回率数组。

        Raises:
            RuntimeError: 还没有累计任何样本。
        """
        summary = self.summary()
        return summary["accuracy"], summary["recall"]

    def summary(self) -> dict[str, np.ndarray]:
        """返回每个属性一行的计数和比率。

        Returns:
            计数、比率以及 ROC-AUC、PR-AUC。

        Raises:
            RuntimeError: 还没有累计任何样本。
        """
        if self.correct is None or self.tp is None or self.fp is None or self.gt_pos is None or self.count == 0:
            raise RuntimeError("还没有样本")
        counts = self._count_arrays()
        rates = self._rate_arrays(counts)
        roc_auc, pr_auc = self._ranking(counts["tp"].shape[0])
        rates["roc_auc"] = roc_auc
        rates["pr_auc"] = pr_auc
        rates.update(counts)
        return rates

    def _count_arrays(self) -> dict[str, np.ndarray]:
        """由累计的真阳性、假阳性和真值阳性数还原各类计数。"""
        tp = self.tp.numpy().astype(np.int64)
        fp = self.fp.numpy().astype(np.int64)
        gt_pos = self.gt_pos.numpy().astype(np.int64)
        count = np.full(tp.shape, self.count, dtype=np.int64)
        fn = gt_pos - tp
        gt_neg = count - gt_pos
        tn = gt_neg - fp
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "gt_positive": gt_pos,
            "gt_negative": gt_neg,
            "pred_positive": tp + fp,
            "pred_negative": tn + fn,
            "count": count,
        }

    def _rate_arrays(self, counts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """由计数计算准确率、精确率、召回率和其余比率。"""
        tp = counts["tp"]
        fp = counts["fp"]
        tn = counts["tn"]
        fn = counts["fn"]
        gt_pos = counts["gt_positive"]
        gt_neg = counts["gt_negative"]
        pred_pos = counts["pred_positive"]
        pred_neg = counts["pred_negative"]
        count = counts["count"]
        positive_rate = _divide(gt_pos, count)
        accuracy = _divide(tp + tn, count)
        majority = np.maximum(positive_rate, 1.0 - positive_rate)
        precision = _divide(tp, pred_pos)
        recall = _divide(tp, gt_pos)
        specificity = _divide(tn, gt_neg)
        return {
            "positive_rate": positive_rate,
            "predicted_positive_rate": _divide(pred_pos, count),
            "accuracy": accuracy,
            "majority_accuracy": majority,
            "lift": accuracy - majority,
            "balanced_accuracy": _pair_mean(recall, specificity),
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "fpr": _divide(fp, gt_neg),
            "fnr": _divide(fn, gt_pos),
            "npv": _divide(tn, pred_neg),
            "f1": _divide(2 * tp, 2 * tp + fp + fn),
            "mcc": _divide(
                tp.astype(np.float64) * tn - fp.astype(np.float64) * fn,
                np.sqrt(
                    (tp + fp).astype(np.float64)
                    * (tp + fn).astype(np.float64)
                    * (tn + fp).astype(np.float64)
                    * (tn + fn).astype(np.float64)
                ),
            ),
        }

    def _ranking(self, width: int) -> tuple[np.ndarray, np.ndarray]:
        """按累计概率计算各属性的 ROC-AUC 和 PR-AUC，缺正负两类时留空。"""
        roc_auc = np.full(width, np.nan, dtype=np.float64)
        pr_auc = np.full(width, np.nan, dtype=np.float64)
        if not self._scores:
            return roc_auc, pr_auc
        from torchmetrics.functional.classification import binary_auroc, binary_average_precision

        scores = torch.cat(self._scores, dim=0)
        labels = torch.cat(self._labels, dim=0)
        for index in range(width):
            label = labels[:, index]
            if int(label.min()) == int(label.max()):
                continue
            score = scores[:, index]
            roc_auc[index] = float(binary_auroc(score, label))
            pr_auc[index] = float(binary_average_precision(score, label))
        return roc_auc, pr_auc


def _rgb_from_matplotlib_figure(fig) -> np.ndarray:
    """把 matplotlib 图收成 RGB uint8，并关闭这张图。"""
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    plt.close(fig)
    encoded = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("统计图编码失败")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def attribute_distribution_frame(
    split_csv_paths: dict[str, list[str] | tuple[str, ...]],
    attribute_columns: list[str] | None = None,
) -> pd.DataFrame:
    """统计训练、验证、测试的属性阳性人数和阳性率。

    只读 CSV 标签，不读图像。差是该划分阳性率减去训练阳性率。

    Args:
        split_csv_paths: 划分名到 CSV 路径列表。
        attribute_columns: 要统计的属性列。为空时用训练表里的全部 ``attr_`` 列。

    Returns:
        按训练阳性率升序排列的分布表。

    Raises:
        ValueError: 缺少训练、验证或测试 CSV。
        FileNotFoundError: 某个 CSV 不存在。
        ValueError: CSV 没有数据行，或属性列不是 0 或 1。
    """
    from ..dataset.attribute_classifier import AttributeFromDetectBoxDataset
    from ..dataset.base import BaseDataset

    splits = ("train", "val", "test")
    missing = [name for name in splits if not split_csv_paths.get(name)]
    if missing:
        raise ValueError(f"属性分布需要训练、验证、测试 CSV，缺少 {missing}")
    train_paths = [Path(path) for path in split_csv_paths["train"]]
    columns = AttributeFromDetectBoxDataset.resolve_attribute_columns(
        BaseDataset.read_csv_fieldnames(train_paths[0]),
        attribute_columns,
    )
    counts = {split: _split_positive_counts(split_csv_paths[split], columns) for split in splits}
    rows = []
    for index, column in enumerate(columns):
        row: dict[str, Any] = {"attribute": attribute_display_name(column)}
        train_positive, train_count = counts["train"][index], counts["train"][-1]
        train_rate = train_positive / train_count
        for split in splits:
            positive, count = counts[split][index], counts[split][-1]
            rate = positive / count
            row[f"{split}_positive"] = positive
            row[f"{split}_count"] = count
            row[f"{split}_rate"] = rate
        row["val_minus_train"] = row["val_rate"] - train_rate
        row["test_minus_train"] = row["test_rate"] - train_rate
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in ("train_rate", "val_rate", "test_rate", "val_minus_train", "test_minus_train"):
        frame[column] = frame[column].map(lambda value: round(float(value), 4))
    frame = frame.sort_values(["train_rate", "attribute"], ascending=True, kind="mergesort")
    return frame[
        [
            "attribute",
            "train_rate",
            "val_rate",
            "test_rate",
            "val_minus_train",
            "test_minus_train",
            "train_positive",
            "val_positive",
            "test_positive",
            "train_count",
            "val_count",
            "test_count",
        ]
    ].reset_index(drop=True)


def render_attribute_distribution_chart(frame: pd.DataFrame) -> np.ndarray:
    """画出每个属性在三个划分上的阳性率。稀有属性在上。

    Args:
        frame: :func:`attribute_distribution_frame` 返回的表。

    Returns:
        RGB uint8 图。
    """
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    labels = [str(name) for name in frame["attribute"]]
    y = np.arange(len(labels))
    height = 0.25
    fig, axis = plt.subplots(figsize=(8.0, max(4.8, 0.32 * len(labels) + 1.2)))
    axis.barh(y - height, frame["train_rate"], height, label="train", color="#4C78A8")
    axis.barh(y, frame["val_rate"], height, label="val", color="#F58518")
    axis.barh(y + height, frame["test_rate"], height, label="test", color="#54A24B")
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("positive rate")
    axis.set_yticks(y)
    axis.set_yticklabels(labels, fontsize=8)
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _rgb_from_matplotlib_figure(fig)


def _split_positive_counts(csv_paths, columns: list[str]) -> tuple[int, ...]:
    """统计若干 CSV 里各属性的阳性人数，最后一项是总行数。"""
    frames = []
    for path in csv_paths:
        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError(f"属性分布 CSV 不存在：{file}")
        frames.append(pd.read_csv(file, dtype=str, keep_default_na=False, usecols=columns))
    table = pd.concat(frames, ignore_index=True)
    if len(table) == 0:
        raise ValueError(f"属性分布 CSV 没有数据行：{list(csv_paths)}")
    positives = []
    for column in columns:
        text = table[column].astype(str).str.strip()
        bad = ~text.isin({"0", "1"})
        if bool(bad.any()):
            shown = sorted(set(text[bad]))[:8]
            raise ValueError(f"属性列 {column} 只能是 0 或 1，收到 {shown}")
        positives.append(int((text == "1").sum()))
    positives.append(len(table))
    return tuple(positives)


def _command_is_fit(trainer) -> bool:
    """根据 ``state.fn`` 判断这次入口是不是 ``fit``。"""
    state = getattr(trainer, "state", None)
    fn = getattr(state, "fn", None)
    if fn is None:
        return False
    return getattr(fn, "value", fn) == "fit"


class SaveAttributeDistributionCallback(pl.Callback):
    """把三个划分的属性分布写到本次日志目录。

    ``fit``、单独的 ``validate`` 和 ``test`` 各写一次。``fit`` 里每个 epoch
    的验证会进 ``on_validation_start``，此时跳过，因为 ``on_fit_start`` 已经写过。
    文件是 ``attribute_distribution.csv`` 和 ``attribute_distribution.png``。
    不进 TensorBoard。

    Methods:
        on_fit_start: 训练开始时写属性分布。
        on_validation_start: 单独验证开始时写属性分布。
        on_test_start: 测试开始时写属性分布。

    Note:
        ``save_dir`` 为空时用 ``trainer.log_dir``。
    """

    def __init__(self, save_dir: str | None = None) -> None:
        """记下输出目录。

        Args:
            save_dir: 写入目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
        """
        super().__init__()
        self._configured_save_dir = Path(save_dir) if save_dir else None

    def on_fit_start(self, trainer, pl_module) -> None:
        """训练开始时写属性分布。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self._write(trainer, pl_module)

    def on_validation_start(self, trainer, pl_module) -> None:
        """单独验证开始时写属性分布。``fit`` 里的验证跳过。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        if _command_is_fit(trainer):
            return
        self._write(trainer, pl_module)

    def on_test_start(self, trainer, pl_module) -> None:
        """测试开始时写属性分布。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self._write(trainer, pl_module)

    def _write(self, trainer, pl_module) -> None:
        """在 rank 0 上把属性分布 CSV 和柱状图写到输出目录。"""
        if not _is_rank_zero(trainer):
            return
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None or not hasattr(datamodule, "train_csv_paths"):
            return
        root = self._configured_save_dir
        if root is None:
            log_dir = getattr(trainer, "log_dir", None)
            root = Path(log_dir) if log_dir else None
        if root is None:
            logger.warning(f"attribute distribution skipped, no log_dir")
            return
        frame = attribute_distribution_frame(
            {
                "train": list(datamodule.train_csv_paths),
                "val": list(datamodule.val_csv_paths),
                "test": list(datamodule.test_csv_paths),
            },
            getattr(datamodule, "attribute_columns", None),
        )
        root.mkdir(parents=True, exist_ok=True)
        csv_path = root / "attribute_distribution.csv"
        frame.to_csv(csv_path, index=False)
        chart = render_attribute_distribution_chart(frame)
        png_path = root / "attribute_distribution.png"
        cv2.imwrite(str(png_path), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))
        logger.info(f"属性分布已保存到: {csv_path}")


class LogAttributeClassifierTrainValVisualizationCallback(pl.Callback):
    """把训练和验证的属性样本写入 TensorBoard。

    ``fit`` 里每个 epoch 从训练和验证各抽一个 batch，再抽几张脸。
    脸上只标真值或预测为 1 的属性。不落盘。sanity check、单独的
    ``validate`` 和 ``test`` 不写。

    Methods:
        on_train_epoch_start: 为本 epoch 的训练抽取一个 batch。
        on_validation_epoch_start: 为本 epoch 的验证抽取一个 batch。
        on_train_batch_end: 抽中的训练 batch 写入 TensorBoard。
        on_validation_batch_end: 抽中的验证 batch 写入 TensorBoard。

    Attributes:
        max_images: 每个 batch 最多画的张数。
        nrow: 网格每行的张数。
    """

    def __init__(self, max_images: int = 4, nrow: int = 2, seed: int = 0) -> None:
        """记下抽样张数、网格列数和随机种子。

        Args:
            max_images: 每个 batch 最多画的张数。
            nrow: 网格每行的张数。
            seed: 抽样种子。

        Raises:
            ValueError: ``max_images`` 不是正数。
            ValueError: ``nrow`` 不是正数。
        """
        super().__init__()
        if max_images <= 0:
            raise ValueError(f"max_images 须为正数，收到 {max_images}")
        if nrow <= 0:
            raise ValueError(f"nrow 须为正数，收到 {nrow}")
        self.max_images = int(max_images)
        self.nrow = int(nrow)
        self._samples = TrainValSamplePicker(seed)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        """为本 epoch 的训练抽取一个 batch。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._samples.choose_train_batch(getattr(trainer, "num_training_batches", None))

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        """为本 epoch 的验证抽取一个 batch。sanity check 不抽。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if getattr(trainer, "sanity_checking", False):
            self._samples.val_batch_idx = None
            return
        self._samples.choose_val_batch(getattr(trainer, "num_val_batches", None))

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
    ) -> None:
        """抽中的训练 batch 写入 TensorBoard。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。
            dataloader_idx: 当前 dataloader 的下标。本回调不读取它。
        """
        self._log_sampled_batch(
            trainer,
            pl_module,
            outputs,
            batch,
            batch_idx,
            "train_dataset",
            "train/sample_attributes",
            "train",
            self._samples.train_batch_idx,
        )

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
    ) -> None:
        """抽中的验证 batch 写入 TensorBoard。只在 ``fit`` 的第一个 dataloader 上写。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。
            dataloader_idx: 当前 dataloader 的下标。
        """
        if dataloader_idx != 0 or not _command_is_fit(trainer):
            return
        self._log_sampled_batch(
            trainer,
            pl_module,
            outputs,
            batch,
            batch_idx,
            "val_dataset",
            "val/sample_attributes",
            "val",
            self._samples.val_batch_idx,
        )

    def _log_sampled_batch(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataset_name: str,
        tag: str,
        phase: str,
        chosen_batch_idx: int | None,
    ) -> None:
        """rank 0 且为本 epoch 抽中的批次时，把属性面板写入 TensorBoard。"""
        if (
            chosen_batch_idx is None
            or batch_idx != chosen_batch_idx
            or _skip_rank_or_sanity(trainer)
            or not isinstance(outputs, dict)
        ):
            return
        datamodule = getattr(trainer, "datamodule", None)
        dataset = getattr(datamodule, dataset_name, None) if datamodule is not None else None
        parsed = _parse_batch(dataset, batch, outputs)
        if parsed is None:
            return
        names, net_in, probs, pred, target = parsed
        if target is None:
            return
        try:
            display = [attribute_display_name(name) for name in names]
            panels = []
            for index in self._samples.image_indices(int(pred.shape[0]), self.max_images):
                rows = visible_attribute_rows(display, probs[index], pred[index], target[index])
                face = _face_bgr(dataset, net_in[index])
                panels.append(render_attribute_panel(face, rows, with_target=True))
            if not panels:
                return
            _add_image(trainer, pl_module, tag, _panel_grid(panels, self.nrow))
        except Exception as exc:
            logger.warning(
                f"failed to log {phase} attribute visualization at step "
                f"{getattr(pl_module, 'global_step', 0)}, {exc}"
            )


class _AttributeDiskCallback(pl.Callback):
    """把图和表写到 ``save_dir``。省略时用 ``trainer.log_dir``。不进 TensorBoard。"""

    def __init__(self, save_dir: str | None = None) -> None:
        """记下配置的输出目录。

        Args:
            save_dir: 写入根目录。为 ``None`` 时稍后用本次运行的日志目录。
        """
        super().__init__()
        self._configured_save_dir = Path(save_dir) if save_dir else None
        self._root_ready = False
        self._root_path: Path | None = None

    def _root(self, trainer) -> Path | None:
        """解析并创建输出根目录，找不到目录时返回空。"""
        if self._root_ready:
            return self._root_path
        root = self._configured_save_dir
        if root is None:
            root = getattr(trainer, "log_dir", None)
            if not root:
                trainer_logger = getattr(trainer, "logger", None)
                root = getattr(trainer_logger, "log_dir", None) if trainer_logger is not None else None
        self._root_path = Path(root) if root else None
        self._root_ready = True
        if self._root_path is not None:
            self._root_path.mkdir(parents=True, exist_ok=True)
        return self._root_path


class SaveAttributeClassifierTestEvaluationCallback(_AttributeDiskCallback):
    """测试时写误报和漏报图、概率表、逐属性分析表和数据对照表。

    每个属性的误报、漏报各自最多 ``max_per_bucket`` 张，按 dataloader
    顺序取前面的。概率 CSV 覆盖全部测试图。阈值在验证集上按 F1 选取。
    不进 TensorBoard。

    Methods:
        on_test_start: 用当前权重在验证集上选阈值。
        on_test_epoch_start: 清空本轮累计结果。
        on_test_batch_end: 累计本 batch，并按上限保存误报和漏报图。
        on_test_end: 写概率表、分析表、对照表和扩列后的测试表。

    Attributes:
        max_per_bucket: 每个属性的误报或漏报最多保存的张数。

    Note:
        ``save_dir`` 为空时用本次 ``trainer.log_dir``。
    """

    def __init__(self, save_dir: str | None = None, max_per_bucket: int = 8) -> None:
        """记下输出目录和每个错误桶的张数上限。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
            max_per_bucket: 每个属性的误报或漏报最多保存的张数。

        Raises:
            ValueError: ``max_per_bucket`` 为负数。
        """
        super().__init__(save_dir)
        if max_per_bucket < 0:
            raise ValueError(f"max_per_bucket 不能为负，收到 {max_per_bucket}")
        self.max_per_bucket = int(max_per_bucket)
        self._thresholds: np.ndarray | None = None
        self._reset_run_state()

    def on_test_start(self, trainer, pl_module) -> None:
        """用当前权重在验证集上选 F1 阈值。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。
        """
        self._thresholds = _validation_thresholds(trainer, pl_module)

    def on_test_epoch_start(self, trainer, pl_module) -> None:
        """清空本轮累计的概率、计数和落盘记录。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        self._reset_run_state()

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx: int = 0):
        """累计本 batch 的概率，并按上限保存误报和漏报图。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if dataloader_idx != 0 or not _is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        parsed = _parse_batch(dataset, batch, outputs)
        if parsed is None:
            return
        names, net_in, probs, pred, target = parsed
        if target is None:
            logger.warning(f"test batch has no attribute labels, skip error images")
            return
        self._counts.update(pred, target, probs)
        for index in range(probs.shape[0]):
            self._score_rows.append(np.asarray(probs[index].detach().cpu(), dtype=np.float64).reshape(-1))
        decision = _decision_at_thresholds(probs, self._thresholds, pred)
        root = self._root(trainer)
        display = [attribute_display_name(name) for name in names]
        for index in range(decision.shape[0]):
            image_path = str(net_in[index].get("img_path", f"sample_{index}"))
            self._rows.append(
                _result_row(image_path, display, probs[index], decision[index], target[index])
            )
            if root is None:
                continue
            needed = self._open_error_buckets(decision[index], target[index])
            if not needed:
                continue
            rows = visible_attribute_rows(display, probs[index], decision[index], target[index])
            panel = render_attribute_panel(_face_bgr(dataset, net_in[index]), rows, with_target=True)
            stem = Path(image_path).stem
            for attr_index, kind in needed:
                directory = root / "test" / _safe_name(display[attr_index]) / kind
                cv2.imwrite(str(_jpg_path(directory, stem)), panel)
                self._saved[(attr_index, kind)] = self._saved.get((attr_index, kind), 0) + 1

    def on_test_end(self, trainer, pl_module) -> None:
        """写概率表、逐属性分析表、对照表和扩列后的测试表。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not _is_rank_zero(trainer):
            return
        root = self._root(trainer)
        dataset = _loader_dataset(getattr(trainer, "test_dataloaders", None))
        if root is not None and self._score_rows:
            _write_expanded_prediction_csvs(root, dataset, self._score_rows, self._thresholds)
        if root is None or not self._rows:
            return
        csv_path = root / "test_attribute_probs.csv"
        pd.DataFrame(self._rows).to_csv(csv_path, index=False)
        logger.info(f"属性概率已保存到: {csv_path}")
        if self._counts.count == 0 or self._counts.correct is None:
            return
        names = _column_names(dataset, int(self._counts.correct.shape[0]))
        if names is None:
            return
        packed = self._counts.score_matrix()
        if packed is None:
            return
        thresholds = self._thresholds
        if thresholds is None:
            logger.warning(f"验证集阈值未选出，测试分析表的阈值留空")
            thresholds = np.full(packed[0].shape[1], np.nan)
        elif len(thresholds) != packed[0].shape[1]:
            logger.warning(f"验证集属性数与测试不一致，测试分析表的阈值留空")
            thresholds = np.full(packed[0].shape[1], np.nan)
        rates = metrics_from_scores(*packed, thresholds)
        chart = render_attribute_rate_chart(
            names, rates["positive_rate"], rates["precision"], rates["recall"]
        )
        chart_path = root / "per_attribute_metrics.png"
        cv2.imwrite(str(chart_path), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))
        _write_operating_tables(root, names, rates)
        _write_attribute_review(root, trainer, names, rates)

    def _reset_run_state(self) -> None:
        """清空本轮测试累计，并允许重新解析输出目录。"""
        self._rows = []
        self._score_rows: list[np.ndarray] = []
        self._counts = AttributeCount()
        self._saved: dict[tuple[int, str], int] = {}
        self._root_ready = False
        self._root_path = None

    def _open_error_buckets(self, pred_row: torch.Tensor, target_row: torch.Tensor) -> list[tuple[int, str]]:
        """返回这张图还需要落盘的误报和漏报属性。"""
        pred_b = _as_numpy_binary(pred_row)
        target_b = _as_numpy_binary(target_row)
        needed = []
        for index, (turned_on, labeled) in enumerate(zip(pred_b, target_b)):
            if bool(turned_on) == bool(labeled):
                continue
            kind = "fp" if turned_on else "fn"
            if self._saved.get((index, kind), 0) < self.max_per_bucket:
                needed.append((index, kind))
        return needed


class SaveAttributeClassifierPredictVisualizationCallback(_AttributeDiskCallback):
    """预测时写图片和概率表。

    有标签时用绿、红、橙对照真值。没有标签时只画预测为 1 的属性。
    不进 TensorBoard。

    Methods:
        on_predict_epoch_start: 清空本轮预测结果。
        on_predict_batch_end: 保存本 batch 的预测图并记下概率。
        on_predict_end: 写出 ``prediction_attribute_probs.csv``。

    Attributes:
        max_predict_images: 最多保存的预测图张数。为空时全部保存。
    """

    def __init__(self, save_dir: str | None = None, max_predict_images: int | None = None) -> None:
        """记下输出目录和预测图上限。

        Args:
            save_dir: 写入根目录。为 ``None`` 时用本次运行的 ``trainer.log_dir``。
            max_predict_images: 最多保存的预测图张数。为 ``None`` 时全部保存。

        Raises:
            ValueError: ``max_predict_images`` 为负数。
        """
        super().__init__(save_dir)
        if max_predict_images is not None and max_predict_images < 0:
            raise ValueError(f"max_predict_images 不能为负，收到 {max_predict_images}")
        self.max_predict_images = None if max_predict_images is None else int(max_predict_images)
        self._reset_run_state()

    def on_predict_epoch_start(self, trainer, pl_module) -> None:
        """清空本轮预测结果。

        Args:
            trainer: 当前训练器。本回调不读取它。
            pl_module: 当前模块。本回调不读取它。
        """
        self._reset_run_state()

    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
    ) -> None:
        """保存本 batch 的预测图，并记下每张图的概率。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。
            batch: 本 batch 的数据。
            batch_idx: 本 batch 在 epoch 里的下标。本回调不读取它。
            dataloader_idx: 当前 dataloader 的下标。只处理 0 号。
        """
        if dataloader_idx != 0 or not _is_rank_zero(trainer) or not isinstance(outputs, dict):
            return
        dataset = _loader_dataset(getattr(trainer, "predict_dataloaders", None))
        parsed = _parse_batch(dataset, batch, outputs)
        if parsed is None:
            return
        names, net_in, probs, pred, target = parsed
        root = self._root(trainer)
        display = [attribute_display_name(name) for name in names]
        for index in range(pred.shape[0]):
            image_path = str(net_in[index].get("img_path", f"sample_{index}"))
            target_row = None if target is None else target[index]
            self._rows.append(_result_row(image_path, display, probs[index], pred[index], target_row))
            if root is None:
                continue
            if self.max_predict_images is not None and self._predict_saved >= self.max_predict_images:
                continue
            rows = visible_attribute_rows(display, probs[index], pred[index], target_row)
            panel = render_attribute_panel(
                _face_bgr(dataset, net_in[index]),
                rows,
                with_target=target_row is not None,
            )
            cv2.imwrite(str(_jpg_path(root / "predict", Path(image_path).stem)), panel)
            self._predict_saved += 1

    def on_predict_end(self, trainer, pl_module) -> None:
        """写出 ``prediction_attribute_probs.csv``。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        if not _is_rank_zero(trainer):
            return
        root = self._root(trainer)
        if root is None or not self._rows:
            return
        csv_path = root / "prediction_attribute_probs.csv"
        pd.DataFrame(self._rows).to_csv(csv_path, index=False)
        logger.info(f"预测概率已保存到: {csv_path}")

    def _reset_run_state(self) -> None:
        """清空本轮预测累计，并允许重新解析输出目录。"""
        self._rows = []
        self._predict_saved = 0
        self._root_ready = False
        self._root_path = None


def _parse_batch(dataset, batch, outputs):
    """从 batch 和 step 输出取出属性名、图片、概率、预测和真值，对不上时返回空。"""
    metric_preds = outputs.get("metric_preds")
    if dataset is None or not isinstance(metric_preds, dict):
        return None
    if "probs" not in metric_preds or "pred" not in metric_preds:
        return None
    net_in, net_out = batch
    if len(net_in) == 0:
        return None
    probs = metric_preds["probs"].detach().cpu()
    pred = metric_preds["pred"].detach().cpu()
    target = None
    if isinstance(net_out, dict) and "attr" in net_out:
        target = net_out["attr"].detach().cpu()
    width = int(pred.shape[1])
    names = _column_names(dataset, width)
    if names is None or probs.shape != pred.shape:
        logger.warning(f"attribute visualization skipped, names and pred width differ ({width})")
        return None
    if target is not None and tuple(target.shape) != tuple(pred.shape):
        logger.warning(f"attribute visualization skipped, target {tuple(target.shape)} pred {tuple(pred.shape)}")
        return None
    return names, net_in, probs, pred, target


def _face_bgr(dataset, sample: dict[str, Any]) -> np.ndarray:
    """把一个样本还原成 BGR 脸图。"""
    return dataset.convert_img_from_tensor_to_numpy(_sample_image(sample))


def _column_names(dataset, width: int) -> list[str] | None:
    """属性列数与预测宽度一致时返回列名，否则返回空。"""
    columns = list(getattr(dataset, "attribute_columns", []) or [])
    if len(columns) != width:
        return None
    return columns


def _sample_image(sample: dict[str, Any]) -> torch.Tensor:
    """取出样本里用于绘制的图像张量。"""
    if "img_tv_transformed" in sample:
        return sample["img_tv_transformed"]
    return sample["img"]


def _result_row(path: str, names: list[str], probs, pred, target) -> dict[str, Any]:
    """把一张图的概率、预测和可选真值收成一行。"""
    prob_v = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred_b = _as_numpy_binary(pred)
    target_b = None if target is None else _as_numpy_binary(target)
    row: dict[str, Any] = {"img_path": path}
    for index, name in enumerate(names):
        row[f"prob_{name}"] = round(float(prob_v[index]), 6)
        row[f"pred_{name}"] = int(pred_b[index])
        if target_b is not None:
            row[f"gt_{name}"] = int(target_b[index])
    return row


def _format_optional_float(value: object) -> str:
    """把有限数字收成文本，缺失或非有限时返回空字符串。"""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return format(number, ".6f").rstrip("0").rstrip(".")


def _write_expanded_prediction_csvs(
    root: Path,
    dataset,
    score_rows: list[np.ndarray],
    thresholds: np.ndarray | None,
) -> None:
    """按原测试表复制一份并追加概率列和阈值列，原表不改。"""
    table = getattr(dataset, "sample_path_table", None)
    csv_paths = [Path(path) for path in (getattr(dataset, "csv_paths", []) or [])]
    names = list(getattr(dataset, "attribute_columns", []) or [])
    if table is None or not csv_paths or not names:
        logger.warning(f"测试集没有原表，跳过预测表")
        return
    if "detection_id" not in getattr(table, "columns", []):
        logger.warning(f"测试表没有 detection_id，跳过预测表")
        return
    if len(table) != len(score_rows):
        logger.warning(f"预测行数 {len(score_rows)} 与筛后框数 {len(table)} 不一致，跳过预测表")
        return
    if any(len(row) != len(names) for row in score_rows):
        logger.warning(f"预测宽度与属性列不一致，跳过预测表")
        return
    if thresholds is None or len(thresholds) != len(names):
        threshold_text = [""] * len(names)
    else:
        threshold_text = [_format_optional_float(value) for value in thresholds]
    scored: dict[str, np.ndarray] = {}
    duplicated: set[str] = set()
    for detection_id, scores in zip(table["detection_id"].astype(str), score_rows):
        if detection_id in duplicated:
            continue
        if detection_id in scored:
            logger.warning(f"detection_id 重复，该框不写概率: {detection_id}")
            duplicated.add(detection_id)
            del scored[detection_id]
            continue
        scored[detection_id] = scores
    used_names: set[str] = set()
    for csv_path in csv_paths:
        _write_one_expanded_csv(root, csv_path, names, scored, threshold_text, used_names)


def _write_one_expanded_csv(
    root: Path,
    csv_path: Path,
    names: list[str],
    scored: dict[str, np.ndarray],
    threshold_text: list[str],
    used_names: set[str],
) -> None:
    """写出一张扩列后的测试表副本，路径与原表相同时拒绝覆盖。"""
    if not csv_path.is_file():
        logger.warning(f"测试表不存在，跳过预测表: {csv_path}")
        return
    out_name = csv_path.name
    if out_name in used_names:
        out_name = f"{csv_path.parent.name}_{csv_path.name}"
    used_names.add(out_name)
    out_path = root / out_name
    if out_path.resolve() == csv_path.resolve():
        logger.warning(f"预测表与原表路径相同，拒绝覆盖: {csv_path}")
        return
    pred_columns = [f"pred_{name}" for name in names]
    threshold_columns = [f"threshold_{name}" for name in names]
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        source_rows = list(reader)
    if "detection_id" not in fieldnames:
        logger.warning(f"测试表没有 detection_id，跳过预测表: {csv_path}")
        return
    collision = [name for name in pred_columns + threshold_columns if name in fieldnames]
    if collision:
        logger.warning(f"测试表已有预测列，跳过: {', '.join(collision)}")
        return
    for row in source_rows:
        detection_id = (row.get("detection_id") or "").strip()
        scores = scored.get(detection_id)
        for index, column in enumerate(pred_columns):
            row[column] = "" if scores is None else _format_optional_float(scores[index])
        for index, column in enumerate(threshold_columns):
            row[column] = threshold_text[index]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fieldnames, *pred_columns, *threshold_columns])
        writer.writeheader()
        writer.writerows(source_rows)
    logger.info(f"预测表已保存到: {out_path}")


def _divide(num, den) -> np.ndarray:
    """分母为正的位置做除法，其余位置留空。"""
    numerator = np.asarray(num, dtype=np.float64)
    denominator = np.asarray(den, dtype=np.float64)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan, dtype=np.float64)
    mask = denominator > 0
    out[mask] = numerator[mask] / denominator[mask]
    return out


def _pair_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """两项都有限时取平均，否则留空。"""
    out = np.full(left.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(left) & np.isfinite(right)
    out[mask] = 0.5 * (left[mask] + right[mask])
    return out


def choose_f1_thresholds(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """在验证集上为每个属性选 F1 最大的阈值。

    网格是 0.01 到 0.99。F1 并列时留精确率更高的；再并列时留更接近 0.5 的。
    该属性没有正样本时阈值留空。

    Args:
        scores: 形状为 ``(N, A)`` 的概率。
        labels: 形状为 ``(N, A)`` 的真值。

    Returns:
        长度为属性数的阈值。没有正样本的属性为 NaN。
    """
    grid = _F1_THRESHOLD_GRID
    thresholds = np.full(scores.shape[1], np.nan, dtype=np.float64)
    labels_b = labels.astype(bool)
    for index in range(scores.shape[1]):
        positive = labels_b[:, index]
        if not np.any(positive):
            continue
        score = scores[:, index]
        pred = score[None, :] >= grid[:, None]
        tp = np.logical_and(pred, positive).sum(axis=1)
        fp = np.logical_and(pred, ~positive).sum(axis=1)
        fn = np.logical_and(~pred, positive).sum(axis=1)
        denom = 2 * tp + fp + fn
        valid = denom > 0
        f1 = np.full(grid.shape, -np.inf, dtype=np.float64)
        f1[valid] = (2 * tp[valid]) / denom[valid]
        predicted = tp + fp
        precision = np.full(grid.shape, -np.inf, dtype=np.float64)
        has_pred = predicted > 0
        precision[has_pred] = tp[has_pred] / predicted[has_pred]
        closeness = -np.abs(grid - 0.5)
        order = np.lexsort((np.arange(grid.shape[0]), closeness, precision, f1))
        best = int(order[-1])
        if not np.isfinite(f1[best]):
            continue
        thresholds[index] = float(grid[best])
    return thresholds


def metrics_from_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, np.ndarray]:
    """按给定阈值计算各属性的比率和计数。AP 与阈值无关。

    Args:
        scores: 形状为 ``(N, A)`` 的概率。
        labels: 形状为 ``(N, A)`` 的真值。
        thresholds: 各属性的判定阈值。非有限值表示该属性不判定。

    Returns:
        各指标到长度为属性数的数组。
    """
    labels_b = labels.astype(bool)
    limit = np.asarray(thresholds, dtype=np.float64)
    finite = np.isfinite(limit)
    pred = np.zeros(scores.shape, dtype=bool)
    if np.any(finite):
        pred[:, finite] = scores[:, finite] >= limit[finite]
    tp = (pred & labels_b).sum(axis=0).astype(np.int64)
    fp = (pred & ~labels_b).sum(axis=0).astype(np.int64)
    fn = (~pred & labels_b).sum(axis=0).astype(np.int64)
    tn = (~pred & ~labels_b).sum(axis=0).astype(np.int64)
    count = np.full(tp.shape, scores.shape[0], dtype=np.int64)
    gt_pos = labels_b.sum(axis=0).astype(np.int64)
    gt_neg = count - gt_pos
    pred_pos = tp + fp
    pred_neg = tn + fn
    missing = ~finite
    for column in (tp, fp, tn, fn, pred_pos, pred_neg):
        column[missing] = 0
    precision = _divide(tp, pred_pos)
    recall = _divide(tp, gt_pos)
    specificity = _divide(tn, gt_neg)
    accuracy = _divide(tp + tn, count)
    f1 = _divide(2 * tp, 2 * tp + fp + fn)
    balanced = _pair_mean(recall, specificity)
    for column in (precision, recall, specificity, accuracy, f1, balanced):
        column[missing] = np.nan
    positive_rate = _divide(gt_pos, count)
    ap = _average_precision(scores, labels)
    return {
        "ap": ap,
        "ap_minus_positive_rate": ap - positive_rate,
        "threshold": limit,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "specificity": specificity,
        "positive_rate": positive_rate,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "gt_positive": gt_pos,
        "gt_negative": gt_neg,
        "pred_positive": pred_pos,
        "pred_negative": pred_neg,
        "count": count,
    }


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """计算各属性的平均精确率，缺正负两类时留空。"""
    from torchmetrics.functional.classification import binary_average_precision

    ap = np.full(scores.shape[1], np.nan, dtype=np.float64)
    score_t = torch.as_tensor(scores, dtype=torch.float32)
    label_t = torch.as_tensor(labels, dtype=torch.int64)
    for index in range(scores.shape[1]):
        label = label_t[:, index]
        if int(label.min()) == int(label.max()):
            continue
        ap[index] = float(binary_average_precision(score_t[:, index], label))
    return ap


def metrics_frame(names, rates: dict[str, np.ndarray]) -> pd.DataFrame:
    """把逐属性指标收成按 AP 降序排列的表。

    Args:
        names: 属性列名。
        rates: :func:`metrics_from_scores` 返回的指标。

    Returns:
        每个属性一行的指标表。
    """
    rows = []
    for index, name in enumerate(names):
        row: dict[str, Any] = {"attribute": attribute_display_name(name)}
        for key in _METRIC_DISPLAY_COLUMNS:
            value = float(rates[key][index])
            if np.isnan(value):
                row[key] = None
            elif key == "threshold":
                row[key] = round(value, 2)
            elif key in _COUNT_COLUMNS:
                row[key] = int(rates[key][index])
            else:
                row[key] = round(value, 4)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["ap", "attribute"], ascending=[False, True], na_position="last", kind="mergesort")
    return frame[["attribute", *_METRIC_DISPLAY_COLUMNS]].reset_index(drop=True)


def metric_summary_frame(rates: dict[str, np.ndarray]) -> pd.DataFrame:
    """汇总各属性的宏平均。某个属性分母为 0 时不进入该项平均。计数是各属性相加。

    Args:
        rates: :func:`metrics_from_scores` 返回的指标。

    Returns:
        一行汇总表。
    """
    row: dict[str, Any] = {}
    for key in _RATE_COLUMNS:
        values = np.asarray(rates[key], dtype=np.float64)
        finite = values[np.isfinite(values)]
        row[key] = None if finite.size == 0 else round(float(finite.mean()), 4)
    for key in _COUNT_COLUMNS:
        if key == "count":
            row[key] = int(rates[key][0])
        else:
            row[key] = int(np.asarray(rates[key]).sum())
    columns = list(_RATE_COLUMNS) + list(_COUNT_COLUMNS)
    return pd.DataFrame([row])[columns]


def attribute_review_frame(names, rates: dict[str, np.ndarray], train_positive, train_count: int) -> pd.DataFrame:
    """按 AP 从高到低排列测试指标，并附上训练集阳性数。

    Args:
        names: 属性列名。
        rates: 测试集指标。
        train_positive: 各属性在训练集上的阳性数。
        train_count: 训练集样本数。

    Returns:
        带排名的对照表。
    """
    rows = []
    total = int(train_count)
    for index, name in enumerate(names):
        positive = int(train_positive[index])
        row: dict[str, Any] = {
            "attribute": attribute_display_name(name),
            "train_positive": positive,
            "train_rate": None if total <= 0 else round(positive / total, 4),
        }
        for key in ("ap", "precision", "recall"):
            value = float(rates[key][index])
            row[key] = None if np.isnan(value) else round(value, 4)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["ap", "attribute"], ascending=[False, True], na_position="last", kind="mergesort")
    frame.insert(0, "rank", range(1, len(frame) + 1))
    columns = ["rank", "attribute", "ap", "precision", "recall", "train_positive", "train_rate"]
    return frame[columns].reset_index(drop=True)


def detection_rank_frame(names, rates: dict[str, np.ndarray]) -> pd.DataFrame:
    """按 AP 从高到低排列检测效果。阈值和 F1、精确率、召回率是验证集选出的工作点。

    Args:
        names: 属性列名。
        rates: :func:`metrics_from_scores` 返回的指标。

    Returns:
        带排名的检测效果表。
    """
    rows = []
    for index, name in enumerate(names):
        row: dict[str, Any] = {"attribute": attribute_display_name(name)}
        for key in _RANK_COLUMNS:
            value = float(rates[key][index])
            if np.isnan(value):
                row[key] = None
            elif key == "threshold":
                row[key] = round(value, 2)
            else:
                row[key] = round(value, 4)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["ap", "attribute"], ascending=[False, True], na_position="last", kind="mergesort")
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame.reset_index(drop=True)


def render_detection_rank_chart(frame: pd.DataFrame) -> np.ndarray:
    """把按 AP 排序的检测效果画成表。AP 高的在上，AP 一列按高低着色。

    Args:
        frame: :func:`detection_rank_frame` 返回的表。

    Returns:
        RGB uint8 图。
    """
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    columns = ["rank", "attribute", *_RANK_COLUMNS]
    show = frame.loc[:, columns]
    fig, axis = plt.subplots(figsize=(12.4, max(4.2, 0.28 * len(show) + 0.9)))
    axis.axis("off")
    axis.set_title("detection rank by AP", loc="left", fontsize=11, pad=8)
    cells = []
    for _, row in show.iterrows():
        cells.append(
            [
                str(int(row["rank"])),
                str(row["attribute"]),
                _rank_cell(row["ap"]),
                _rank_cell(row["positive_rate"]),
                _rank_cell(row["ap_minus_positive_rate"]),
                _rank_cell(row["threshold"], digits=2),
                _rank_cell(row["f1"]),
                _rank_cell(row["precision"]),
                _rank_cell(row["recall"]),
            ]
        )
    table = axis.table(cellText=cells, colLabels=columns, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    ap_values = pd.to_numeric(show["ap"], errors="coerce").to_numpy(dtype=np.float64)
    finite = ap_values[np.isfinite(ap_values)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 1.0
    span = max(high - low, 1e-6)
    for row_index, value in enumerate(ap_values, start=1):
        if not np.isfinite(value):
            continue
        shade = (float(value) - low) / span
        table[row_index, 2].set_facecolor((1.0 - 0.55 * shade, 0.93 - 0.25 * shade, 0.75 - 0.55 * shade))
    fig.tight_layout()
    return _rgb_from_matplotlib_figure(fig)


def _rank_cell(value, digits: int = 4) -> str:
    """把排名表里的一个数字收成文本，空值返回空字符串。"""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def _write_operating_tables(root: Path, names, rates) -> None:
    """写出逐属性指标、测试汇总和按 AP 排序的检测效果。"""
    root.mkdir(parents=True, exist_ok=True)
    detail_path = root / "per_attribute_metrics.csv"
    metrics_frame(names, rates).to_csv(detail_path, index=False)
    metric_summary_frame(rates).to_csv(root / "test_metric_summary.csv", index=False)
    rank = detection_rank_frame(names, rates)
    rank_path = root / "test_detection_rank.csv"
    rank.to_csv(rank_path, index=False)
    chart = render_detection_rank_chart(rank)
    cv2.imwrite(str(root / "test_detection_rank.png"), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))
    logger.info(f"逐属性指标已保存到: {detail_path}")
    logger.info(f"按 AP 排序的检测效果已保存到: {rank_path}")


def _write_attribute_review(root: Path, trainer, names, rates) -> None:
    """用训练集阳性数写出属性对照表，读不到训练集时跳过。"""
    datamodule = getattr(trainer, "datamodule", None)
    paths = list(getattr(datamodule, "train_csv_paths", None) or [])
    if not paths:
        logger.warning(f"没有训练集 CSV，跳过属性对照表")
        return
    try:
        counts = _split_positive_counts(paths, list(names))
    except (OSError, ValueError) as exc:
        logger.warning(f"无法读取训练集阳性数，跳过属性对照表，{exc}")
        return
    frame = attribute_review_frame(names, rates, counts[:-1], counts[-1])
    path = root / "test_attribute_review.csv"
    frame.to_csv(path, index=False)
    logger.info(f"属性对照表已保存到: {path}")


def _validation_thresholds(trainer, pl_module) -> np.ndarray | None:
    """用当前权重在验证集上选阈值，不读以前的日志。"""
    datamodule = getattr(trainer, "datamodule", None)
    if datamodule is None or not hasattr(datamodule, "setup") or not hasattr(datamodule, "val_dataloader"):
        logger.warning(f"没有验证集，测试分析表的阈值留空")
        return None
    try:
        datamodule.setup("validate")
        loader = datamodule.val_dataloader()
    except Exception as exc:
        logger.warning(f"无法构建验证集来选择阈值，{exc}")
        return None
    device = _module_device(pl_module)
    was_training = bool(getattr(pl_module, "training", False))
    if hasattr(pl_module, "eval"):
        pl_module.eval()
    scores: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            for batch in loader:
                net_in, net_out = batch
                if not isinstance(net_out, dict) or "attr" not in net_out:
                    continue
                images = model_float_images(stack_batch_images(net_in)).to(device)
                posterior = pl_module.postprocess.run(pl_module(images))
                scores.append(posterior["probs"].detach().float().cpu())
                labels.append(net_out["attr"].detach().cpu())
    except Exception as exc:
        logger.warning(f"验证集前向失败，测试分析表的阈值留空，{exc}")
        return None
    finally:
        if was_training and hasattr(pl_module, "train"):
            pl_module.train()
    if not scores:
        logger.warning(f"验证集没有属性标签，测试分析表的阈值留空")
        return None
    return choose_f1_thresholds(torch.cat(scores).numpy(), torch.cat(labels).numpy())


def _module_device(module) -> torch.device:
    """返回模块参数所在的设备，没有参数时用 CPU。"""
    parameters = getattr(module, "parameters", None)
    if parameters is None:
        return torch.device("cpu")
    try:
        return next(parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _decision_at_thresholds(probs: torch.Tensor, thresholds: np.ndarray | None, fallback: torch.Tensor) -> torch.Tensor:
    """有验证集阈值时按该阈值判定，没有时沿用后处理给出的 0.5 预测。"""
    if thresholds is None:
        return fallback
    scores = probs.detach().cpu().float()
    limit = np.asarray(thresholds, dtype=np.float64)
    if limit.shape[0] != scores.shape[-1]:
        return fallback
    chosen = scores.numpy() >= limit
    missing = ~np.isfinite(limit)
    if np.any(missing):
        chosen[:, missing] = _as_numpy_binary(fallback)[:, missing]
    return torch.from_numpy(chosen.astype(np.float32))


def _order_by_ascending(values: np.ndarray) -> np.ndarray:
    """NaN 放在最后，其余按升序，相同值保持原顺序。"""
    ranked = np.where(np.isfinite(values), values, np.inf)
    return np.argsort(ranked, kind="mergesort")


def _append_csv(path: Path, frame: pd.DataFrame) -> None:
    """把表追加到 CSV，文件不存在时先写表头。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def _panel_grid(panels: list[np.ndarray], nrow: int) -> np.ndarray:
    """把若干属性面板垫成同一尺寸后拼成网格。"""
    height = max(panel.shape[0] for panel in panels)
    width = max(panel.shape[1] for panel in panels)
    tensors = []
    for panel in panels:
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        canvas[: panel.shape[0], : panel.shape[1]] = panel
        tensors.append(convert_img_from_numpy_to_tensor_uint8(canvas).float() / 255.0)
    grid = make_grid(tensors, nrow=nrow)
    return (grid.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()


def _add_image(trainer, pl_module, tag: str, image_rgb: np.ndarray) -> None:
    """把 RGB 图写入支持 ``add_image`` 的 logger。"""
    tensor = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1)
    step = int(getattr(pl_module, "global_step", 0))
    for experiment in _experiments(trainer, pl_module):
        experiment.add_image(tag, tensor, global_step=step)


def _experiments(trainer, pl_module, method: str = "add_image"):
    """依次给出训练器上支持指定方法的 experiment。"""
    loggers = list(getattr(trainer, "loggers", None) or [])
    if not loggers:
        trainer_logger = getattr(trainer, "logger", None) or getattr(pl_module, "logger", None)
        if trainer_logger is not None:
            loggers = [trainer_logger]
    for trainer_logger in loggers:
        experiment = getattr(trainer_logger, "experiment", None)
        if experiment is not None and hasattr(experiment, method):
            yield experiment


def _loader_dataset(loader):
    """取出 dataloader 上的 dataset，列表时取第一个。"""
    if loader is None:
        return None
    if isinstance(loader, (list, tuple)):
        loader = loader[0] if loader else None
    return getattr(loader, "dataset", None)


def _is_rank_zero(trainer) -> bool:
    """当前进程是全局 rank 0，训练器没有该属性时按 rank 0 处理。"""
    return bool(getattr(trainer, "is_global_zero", True))


def _skip_rank_or_sanity(trainer) -> bool:
    """非 rank 0 或正在 sanity check 时跳过记录。"""
    return (not _is_rank_zero(trainer)) or bool(getattr(trainer, "sanity_checking", False))


def _as_binary_tensor(value: torch.Tensor) -> torch.Tensor:
    """把预测或真值收成 CPU 上的布尔张量。"""
    value = value.detach().cpu()
    if value.dtype == torch.bool:
        return value
    return value >= 0.5


def _as_numpy_binary(value) -> np.ndarray:
    """把预测或真值收成布尔数组。"""
    if isinstance(value, torch.Tensor):
        return _as_binary_tensor(value).numpy()
    array = np.asarray(value)
    if array.dtype == np.bool_:
        return array
    return array >= 0.5


def _swatch(image: np.ndarray, x: int, y: int, color: tuple[int, int, int]) -> None:
    """在属性栏上画一块 8 像素的纯色方块。"""
    cv2.rectangle(image, (x, y), (x + 8, y + 8), color, -1)


def _safe_name(name: str) -> str:
    """把属性名收成可以放进路径的一段。"""
    text = str(name).strip() or "unknown"
    return text.replace("/", "_").replace("\\", "_").replace(" ", "_")


def _jpg_path(directory: Path, stem: str) -> Path:
    """返回目录里尚未占用的 ``stem.jpg``。"""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}.jpg"
    if not candidate.exists():
        return candidate
    index = 1
    while True:
        candidate = directory / f"{stem}_{index}.jpg"
        if not candidate.exists():
            return candidate
        index += 1
