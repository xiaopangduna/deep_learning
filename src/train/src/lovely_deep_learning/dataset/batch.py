# -*- coding: utf-8 -*-
"""
@File    :   batch.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   把 (net_in, net_out) 收成 batch，并把 uint8 图像变成 [0, 1] float。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def unwrap_tv_tensor(tensor_or_tv: Any) -> torch.Tensor:
    """取出 tv_tensors 里的底层张量。普通张量原样返回。"""
    if hasattr(tensor_or_tv, "data"):
        return tensor_or_tv.data
    return tensor_or_tv


def prepare_net_in_sample(net_in: dict[str, Any]) -> dict[str, Any]:
    """单样本 net_in 写成 collate 后的形态，并写入 plain img。"""
    net_in = dict(net_in)
    net_in["img"] = unwrap_tv_tensor(net_in["img_tv_transformed"])
    return net_in


def collate_net_in_tuple(
    samples: Sequence[tuple[dict[str, Any], Any]],
) -> tuple[dict[str, Any], ...]:
    """把一批 (net_in, net_out) 中的 net_in 收成元组，并写入 plain img。"""
    net_in_tuple, _ = zip(*samples)
    return tuple(prepare_net_in_sample(net_in) for net_in in net_in_tuple)


def stack_batch_images(net_in: Sequence[dict[str, Any]]) -> torch.Tensor:
    """沿 batch 维堆叠 img。尚未写入 img 时从 img_tv_transformed 取出。"""
    tensors = []
    for sample in net_in:
        if "img" in sample:
            tensors.append(sample["img"])
        else:
            tensors.append(unwrap_tv_tensor(sample["img_tv_transformed"]))
    return torch.stack(tensors, dim=0)


def model_float_images(imgs: torch.Tensor) -> torch.Tensor:
    """uint8 NCHW 变成 [0, 1] float。已经是 float 则原样返回。"""
    if imgs.dtype == torch.uint8:
        return imgs.float().mul_(1.0 / 255.0)
    return imgs
