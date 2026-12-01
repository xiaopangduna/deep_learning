"""每个 epoch 为训练可视化抽一个 batch，再从该 batch 里抽若干张图。

使用回调自己的 ``random.Random``。不调用全局 ``random``、``numpy.random`` 或
``torch.rand``，因此不会推进数据增强和 Dropout 的随机流。batch 下标和图片下标
分属两个生成器，图片是否画成功不影响下一个 epoch 抽到哪一批。
"""

from __future__ import annotations

import math
import random
from typing import Any


def finite_batch_count(num_batches: Any) -> int | None:
    """把 Lightning 的 batch 数收成正整数。0、无穷或空列表表示本 epoch 不记录。"""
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
    """为一个 train/val 可视化回调保存本 epoch 抽中的 batch 下标。"""

    def __init__(self, seed: int = 0) -> None:
        seed = int(seed)
        self._batch_rng = random.Random(seed)
        self._image_rng = random.Random(seed + 1)
        self.train_batch_idx: int | None = None
        self.val_batch_idx: int | None = None

    def choose_train_batch(self, num_batches: Any) -> int | None:
        self.train_batch_idx = self._choose(num_batches)
        return self.train_batch_idx

    def choose_val_batch(self, num_batches: Any) -> int | None:
        self.val_batch_idx = self._choose(num_batches)
        return self.val_batch_idx

    def image_indices(self, count: int, max_images: int) -> list[int]:
        """从本 batch 的 ``count`` 张图里无放回抽取最多 ``max_images`` 张。"""
        count = int(count)
        take = min(int(max_images), count)
        if take <= 0:
            return []
        return self._image_rng.sample(range(count), take)

    def _choose(self, num_batches: Any) -> int | None:
        count = finite_batch_count(num_batches)
        if count is None:
            return None
        return self._batch_rng.randrange(count)
