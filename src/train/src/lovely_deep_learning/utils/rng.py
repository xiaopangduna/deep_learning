# -*- coding: utf-8 -*-
"""
@File    :   rng.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   独立抽样，以及保存和恢复 Python、NumPy、Torch 随机状态。
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def sample_indices(count: int, max_samples: int, seed: int) -> list[int]:
    """用独立随机源无放回抽取下标。

    Args:
        count: 可选下标个数。
        max_samples: 最多抽取的个数。
        seed: 抽样种子。

    Returns:
        抽中的下标。没有可抽项时为空列表。
    """
    take = min(int(max_samples), int(count))
    if take <= 0:
        return []
    return random.Random(int(seed)).sample(range(int(count)), take)


def seed_rng(seed: int) -> None:
    """把 Python、NumPy 和 Torch 的随机源设成同一个种子。

    Args:
        seed: 随机种子。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def preserve_rng() -> Iterator[None]:
    """保存并在结束后恢复 Python、NumPy 和 Torch 的随机状态。"""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
