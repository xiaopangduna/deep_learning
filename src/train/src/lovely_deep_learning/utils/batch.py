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


def collate_stacked_net_in(
    samples: Sequence[tuple[dict[str, Any], Any]],
) -> dict[str, Any]:
    """把一批分类样本的图像堆成 ``[B, C, H, W]``，路径和原图尺寸收成列表。"""
    prepared = [prepare_net_in_sample(net_in) for net_in, _ in samples]
    return {
        "img": torch.stack([sample["img"] for sample in prepared], dim=0),
        "img_path": [sample["img_path"] for sample in prepared],
        "img_shape": [sample["img_shape"] for sample in prepared],
    }


def is_stacked_net_in(net_in: Any) -> bool:
    """分类 collate 后的 net_in：字典里的 ``img`` 已是 ``[B, C, H, W]``。"""
    if not isinstance(net_in, dict):
        return False
    img = net_in.get("img")
    return torch.is_tensor(img) and img.ndim == 4


def batch_image_count(net_in: Any) -> int:
    """返回 batch 里的图像张数。堆叠字典、单张量或逐样本序列都可以。"""
    if torch.is_tensor(net_in):
        return int(net_in.shape[0])
    if is_stacked_net_in(net_in):
        return int(net_in["img"].shape[0])
    return len(net_in)


def net_in_sample(net_in: Any, index: int) -> dict[str, Any]:
    """取出 batch 中第 ``index`` 个样本，供画图和写路径。

    堆叠后的分类 batch 会还原成带 ``img_path``、``img`` 和
    ``img_tv_transformed`` 的单样本字典。逐样本序列则原样返回对应项。
    """
    if is_stacked_net_in(net_in):
        img = net_in["img"][index]
        sample = {
            "img_path": net_in["img_path"][index],
            "img": img,
            "img_tv_transformed": img,
        }
        if "img_shape" in net_in:
            sample["img_shape"] = net_in["img_shape"][index]
        return sample
    return net_in[index]


def stack_batch_images(net_in: Any) -> torch.Tensor:
    """取出 ``[B, C, H, W]`` 图像。已堆叠则直接返回，否则沿 batch 维堆叠。"""
    if torch.is_tensor(net_in):
        return net_in if net_in.ndim == 4 else net_in.unsqueeze(0)
    if isinstance(net_in, dict):
        img = net_in["img"] if "img" in net_in else unwrap_tv_tensor(net_in["img_tv_transformed"])
        return img if img.ndim == 4 else img.unsqueeze(0)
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
