# -*- coding: utf-8 -*-
"""
@File    :   classification.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   分类任务的类名表、混淆矩阵和逐类指标。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch


def class_names_for_ids(
    mapping: dict[int, str],
    target_ids: list[int],
    pred_ids: list[int],
) -> list[str]:
    """按最大类别编号补齐类名表。

    Args:
        mapping: 类别编号到类名。
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。

    Returns:
        从 0 到最大编号的类名。映射里没有的编号用编号本身。
    """
    ids = [int(item) for item in [*target_ids, *pred_ids, *mapping.keys()]]
    if not ids:
        return []
    count = max(ids) + 1
    return [str(mapping.get(index, index)) for index in range(count)]


def confusion_counts(
    target_ids: list[int],
    pred_ids: list[int],
    num_classes: int,
) -> np.ndarray:
    """返回行是真值、列是预测的样本数矩阵。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        num_classes: 类别数。

    Returns:
        形状为 ``(num_classes, num_classes)`` 的整数矩阵。
    """
    from torchmetrics.classification import MulticlassConfusionMatrix

    return (
        MulticlassConfusionMatrix(num_classes=num_classes)(
            torch.tensor(pred_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )
        .detach()
        .cpu()
        .to(torch.int64)
        .numpy()
    )


def classification_tables(
    target_ids: list[int],
    pred_ids: list[int],
    class_names: list[str],
    counts: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算逐类精确率、召回率、F1，以及全体准确率和宏平均。

    某类分母为 0 时该项留空，并且不进入宏平均。``support`` 是该类真值数，
    ``predicted`` 是预测成该类的样本数。

    Args:
        target_ids: 真值类别编号。
        pred_ids: 预测类别编号。
        class_names: 与类别编号对齐的类名。
        counts: 已经算好的混淆矩阵。为空时现算。

    Returns:
        逐类表和一行汇总表。
    """
    if counts is None:
        counts = confusion_counts(target_ids, pred_ids, len(class_names))
    rows, precisions, recalls, f1_scores = _per_class_metric_rows(counts, class_names)
    total = len(target_ids)
    correct = int(np.trace(counts))
    summary = pd.DataFrame(
        [
            {
                "accuracy": None if total <= 0 else round(correct / total, 4),
                "macro_precision": _macro_mean(precisions),
                "macro_recall": _macro_mean(recalls),
                "macro_f1": _macro_mean(f1_scores),
                "count": total,
            }
        ]
    )
    return pd.DataFrame(rows), summary


def _per_class_metric_rows(
    counts: np.ndarray,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], list[float | None], list[float | None], list[float | None]]:
    """按混淆矩阵生成逐类指标行，以及对应的精确率、召回率和 F1。"""
    rows: list[dict[str, Any]] = []
    precisions: list[float | None] = []
    recalls: list[float | None] = []
    f1_scores: list[float | None] = []
    for index, name in enumerate(class_names):
        support = int(counts[index].sum())
        predicted = int(counts[:, index].sum())
        true_positive = int(counts[index, index])
        precision = _rate(true_positive, predicted)
        recall = _rate(true_positive, support)
        f1 = _f1(precision, recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        rows.append(
            {
                "class_id": index,
                "class_name": name,
                "precision": _round_rate(precision),
                "recall": _round_rate(recall),
                "f1": _round_rate(f1),
                "support": support,
                "predicted": predicted,
            }
        )
    return rows, precisions, recalls, f1_scores


def _rate(numerator: int, denominator: int) -> float | None:
    """分母为正时返回比率，否则返回空。"""
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _f1(precision: float | None, recall: float | None) -> float | None:
    """由精确率和召回率计算 F1，任一项为空时返回空。"""
    if precision is None or recall is None:
        return None
    total = precision + recall
    if total <= 0:
        return 0.0
    return 2.0 * precision * recall / total


def _round_rate(value: float | None) -> float | None:
    """把有限比率留到小数点后四位，空值和非有限值返回空。"""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), 4)


def _macro_mean(values: list[float | None]) -> float | None:
    """对有限比率做宏平均，没有有限值时返回空。"""
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return None
    return round(float(np.mean(finite)), 4)
