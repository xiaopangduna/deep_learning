# -*- coding: utf-8 -*-
"""
@File    :   class_weighted_random.py
@Time    :   2026/12/21
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按类别目标概率给每一行赋权，再交给 WeightedRandomSampler。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from torch.utils.data import WeightedRandomSampler

logger = logging.getLogger(__name__)


class ClassWeightedRandomSampler(WeightedRandomSampler):
    """按训练类别的目标概率做有放回加权抽样。

    构造时读取 ``dataset.sample_path_table`` 的 ``class_id``，为每一行计算权重。
    ``class_sample_prob`` 为空时，有样本的类别目标概率相同。

    Attributes:
        class_sample_prob: 实际使用的训练 id 到目标概率。
        class_counts: 样本表中每个训练 id 的行数。
    """

    def __init__(
        self,
        dataset,
        class_sample_prob: Sequence[float] | None = None,
        num_samples: int | None = None,
        replacement: bool = True,
    ) -> None:
        """按样本表建行权重，并交给 WeightedRandomSampler。

        Args:
            dataset: 已建好的训练集。须有 ``sample_path_table`` 和 ``class_id`` 列。
            class_sample_prob: 按下标对应训练 id 的目标概率。None 表示有样本的类等概率。
            num_samples: 一个 epoch 抽取次数。None 表示等于 ``len(dataset)``。
            replacement: 为 True 时同一行可以在一个 epoch 里被抽多次。

        Raises:
            ValueError: 样本表缺少 class_id，类别人数为 0，或概率、次数不合法。
            TypeError: replacement 不是 bool。
        """
        class_ids = _class_ids_from_dataset(dataset)
        weights, counts, probs = _row_weights(class_ids, class_sample_prob)
        draw_count = len(dataset) if num_samples is None else num_samples
        super().__init__(weights, draw_count, replacement=replacement)
        self.class_sample_prob = probs
        self.class_counts = counts
        _log_class_draws(counts, probs, draw_count)


def _class_ids_from_dataset(dataset) -> list[int]:
    """从样本表读出每行训练 id。"""
    table = getattr(dataset, "sample_path_table", None)
    if table is None:
        raise ValueError("ClassWeightedRandomSampler 需要 dataset.sample_path_table")
    if "class_id" not in table.columns:
        raise ValueError("样本表缺少 class_id，不能按类别加权抽样")
    class_ids: list[int] = []
    for value in table["class_id"].tolist():
        text = str(value).strip()
        if not text.isdigit():
            raise ValueError(f"样本表含有无法用于抽样的 class_id: {value!r}")
        class_ids.append(int(text))
    if not class_ids:
        raise ValueError("样本表没有可抽样的行")
    return class_ids


def _row_weights(
    class_ids: Sequence[int],
    class_sample_prob: Sequence[float] | None,
) -> tuple[list[float], dict[int, int], dict[int, float]]:
    """按类别目标概率计算每行权重，并返回人数和实际概率。"""
    counts: dict[int, int] = {}
    for class_id in class_ids:
        counts[class_id] = counts.get(class_id, 0) + 1
    probs = _resolve_class_probs(counts, class_sample_prob)
    weights = [probs[class_id] / counts[class_id] for class_id in class_ids]
    if sum(weights) <= 0:
        raise ValueError("按类别概率算出的行权重总和须大于 0")
    return weights, counts, probs


def _resolve_class_probs(
    counts: dict[int, int],
    class_sample_prob: Sequence[float] | None,
) -> dict[int, float]:
    """把目标概率收成训练 id 到概率。空配置时有样本的类等概率。"""
    if class_sample_prob is None:
        share = 1.0 / len(counts)
        return {class_id: share for class_id in counts}
    probs = _as_prob_list(class_sample_prob)
    resolved: dict[int, float] = {}
    for class_id in counts:
        if class_id >= len(probs):
            raise ValueError(
                f"class_sample_prob 长度为 {len(probs)}，覆盖不到训练 id {class_id}"
            )
        resolved[class_id] = probs[class_id]
    if sum(resolved.values()) <= 0:
        raise ValueError("有样本类别上的 class_sample_prob 总和须大于 0")
    return resolved


def _as_prob_list(class_sample_prob: Sequence[float]) -> list[float]:
    """检查目标概率是一维非负有限数列。"""
    if isinstance(class_sample_prob, (str, bytes)) or not isinstance(
        class_sample_prob, Sequence
    ):
        raise TypeError(
            "class_sample_prob 须为数列或 None，"
            f"收到 {type(class_sample_prob)!r}"
        )
    probs: list[float] = []
    for index, value in enumerate(class_sample_prob):
        try:
            prob = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"class_sample_prob[{index}] 不是数字: {value!r}"
            ) from exc
        if prob < 0 or prob != prob or prob == float("inf"):
            raise ValueError(f"class_sample_prob[{index}] 须为非负有限数，收到 {value!r}")
        probs.append(prob)
    if not probs:
        raise ValueError("class_sample_prob 不能为空")
    return probs


def _log_class_draws(
    counts: dict[int, int],
    probs: dict[int, float],
    num_samples: int,
) -> None:
    """记下每类人数、目标概率和本 epoch 期望次数。"""
    total_prob = sum(probs.values())
    parts = []
    for class_id in sorted(counts):
        share = probs[class_id] / total_prob
        expected = num_samples * share
        parts.append(
            f"id {class_id}: n={counts[class_id]}, p={share:.4f}, expect={expected:.1f}"
        )
    logger.info(
        "类别加权采样 num_samples=%d，%s",
        num_samples,
        "；".join(parts),
    )
