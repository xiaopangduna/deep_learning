# -*- coding: utf-8 -*-
"""
@File    :   sample_batch.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   为训练可视化按 epoch 抽取 batch 和图片。
"""

from __future__ import annotations

import math
import random
from typing import Any


def finite_batch_count(num_batches: Any) -> int | None:
    """把 Lightning 的 batch 数收成正整数。

    Args:
        num_batches: Lightning 给出的 batch 数，可能是列表、无穷或空值。

    Returns:
        正整数。0、无穷或空列表时返回 ``None``，表示本 epoch 不记录。
    """
    if isinstance(num_batches, (list, tuple)):
        if not num_batches:
            return None
        num_batches = num_batches[0]
    if isinstance(num_batches, bool) or num_batches is None:
        return None
    if isinstance(num_batches, float) and not math.isfinite(num_batches):
        return None
    if isinstance(num_batches, (int, float)):
        count = int(num_batches)
        return count if count > 0 else None
    return None


class TrainValSamplePicker:
    """为一个 train/val 可视化回调保存本 epoch 抽中的 batch 下标。

    使用回调自己的 ``random.Random``。不调用全局 ``random``、``numpy.random``
    或 ``torch.rand``，因此不会推进数据增强和 Dropout 的随机流。batch 下标和
    图片下标分属两个生成器，图片是否画成功不影响下一个 epoch 抽到哪一批。

    Methods:
        choose_train_batch: 为本 epoch 的训练抽取一个 batch 下标。
        choose_val_batch: 为本 epoch 的验证抽取一个 batch 下标。
        image_indices: 从本 batch 里无放回抽取若干张图。

    Attributes:
        train_batch_idx: 本 epoch 抽中的训练 batch 下标。
        val_batch_idx: 本 epoch 抽中的验证 batch 下标。
    """

    def __init__(self, seed: int = 0) -> None:
        """用两个独立随机源准备抽取。

        Args:
            seed: batch 抽取的种子。图片抽取使用 ``seed + 1``。
        """
        seed = int(seed)
        self._batch_rng = random.Random(seed)
        self._image_rng = random.Random(seed + 1)
        self.train_batch_idx: int | None = None
        self.val_batch_idx: int | None = None

    def choose_train_batch(self, num_batches: Any) -> int | None:
        """为本 epoch 的训练抽取一个 batch 下标。

        Args:
            num_batches: 本 epoch 的训练 batch 数。

        Returns:
            抽中的下标。batch 数无效时为 ``None``。
        """
        self.train_batch_idx = self._choose(num_batches)
        return self.train_batch_idx

    def choose_val_batch(self, num_batches: Any) -> int | None:
        """为本 epoch 的验证抽取一个 batch 下标。

        Args:
            num_batches: 本 epoch 的验证 batch 数。

        Returns:
            抽中的下标。batch 数无效时为 ``None``。
        """
        self.val_batch_idx = self._choose(num_batches)
        return self.val_batch_idx

    def image_indices(self, count: int, max_images: int) -> list[int]:
        """从本 batch 的图片里无放回抽取若干张。

        Args:
            count: 本 batch 的图片数。
            max_images: 最多抽取的张数。

        Returns:
            抽中的图片下标。没有可抽的图时为空列表。
        """
        count = int(count)
        take = min(int(max_images), count)
        if take <= 0:
            return []
        return self._image_rng.sample(range(count), take)

    def _choose(self, num_batches: Any) -> int | None:
        """在有效的 batch 数里随机取一个下标。"""
        count = finite_batch_count(num_batches)
        if count is None:
            return None
        return self._batch_rng.randrange(count)
