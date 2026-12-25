# -*- coding: utf-8 -*-
"""
@File    :   yolo_optim.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   YOLO 参数分组、线性衰减和热身。
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from lovely_deep_learning.nn.head import Detect


def split_yolo_param_groups(
    root: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """把可训练参数分成卷积权重、Norm 权重和 bias。

    Args:
        root: 要分组的模块。

    Returns:
        三项依次是带权重衰减的权重、不衰减的 Norm 权重、不衰减的 bias。
    """
    g0: list[nn.Parameter] = []
    g1: list[nn.Parameter] = []
    g2: list[nn.Parameter] = []
    bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    # 名称里带 bias 的进第三组，Norm 权重进第二组，其余进第一组。
    for module_name, module in root.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            if "bias" in fullname:
                g2.append(param)
            elif isinstance(module, bn_types):
                g1.append(param)
            else:
                g0.append(param)
    return g0, g1, g2


def build_musgd_param_groups(
    root: nn.Module,
    *,
    lr: float,
    momentum: float,
    weight_decay: float,
    nesterov: bool = True,
    head_lr_gain: float = 3.0,
) -> list[dict]:
    """按 Ultralytics 8.4 的 MuSGD 方式分组。

    二维和四维权重走 Muon，BN 与 bias 只走 SGD。
    分类头参数的学习率再乘 head_lr_gain。空组不放进优化器。

    Args:
        root: 要分组的模块。
        lr: 基础学习率。
        momentum: 动量。
        weight_decay: 权重衰减。BN 和 bias 组为 0。
        nesterov: 是否使用 Nesterov。
        head_lr_gain: 分类头学习率相对基础学习率的倍数。

    Returns:
        可直接交给 MuSGD 的参数组。

    Raises:
        RuntimeError: 没有任何可训练参数。
    """
    boosted = _detect_cls_param_ids(root)
    bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    buckets: dict[str, list[tuple[str, nn.Parameter]]] = {
        "weight": [],
        "bn": [],
        "bias": [],
        "muon": [],
    }
    # 二维、四维权重走 Muon，其余按 bias、Norm、普通权重分开。
    for module_name, module in root.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            if param.ndim in {2, 4}:
                kind = "muon"
            elif "bias" in fullname:
                kind = "bias"
            elif isinstance(module, bn_types):
                kind = "bn"
            else:
                kind = "weight"
            buckets[kind].append((fullname, param))

    groups: list[dict] = []
    # 分类头用更高学习率。空组不放进优化器。
    for kind in ("weight", "bn", "bias", "muon"):
        high: list[nn.Parameter] = []
        low: list[nn.Parameter] = []
        for _name, param in buckets[kind]:
            if id(param) in boosted:
                high.append(param)
            else:
                low.append(param)
        base = {
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "param_group": kind if kind != "muon" else "muon",
            "weight_decay": 0.0 if kind in {"bn", "bias"} else float(weight_decay),
            "use_muon": kind == "muon",
        }
        if high:
            groups.append({"params": high, **base, "lr": float(lr) * float(head_lr_gain)})
        if low:
            groups.append({"params": low, **base, "lr": float(lr)})
    if not groups:
        raise RuntimeError("MuSGD 参数分组为空")
    return groups


def yolo_nbs_accumulate(batch_size: int, nbs: int = 64) -> tuple[int, float]:
    """按官方 ``nbs`` 计算梯度累积步数和权重衰减倍率。

    Args:
        batch_size: 训练微批大小。
        nbs: 名义 batch，官方默认 64。

    Returns:
        ``(accumulate, decay_scale)``。``decay_scale = batch * accumulate / nbs``。
    """
    batch = int(batch_size)
    nominal = int(nbs)
    if batch < 1 or nominal < 1:
        raise ValueError(f"batch_size 和 nbs 须为正，收到 batch_size={batch_size}, nbs={nbs}")
    accumulate = max(round(nominal / batch), 1)
    return accumulate, batch * accumulate / nominal


def yolo_linear_lf(epochs: int, lrf: float) -> Callable[[int], float]:
    """线性学习率系数，公式是 (1 - epoch / epochs) * (1 - lrf) + lrf。

    Args:
        epochs: 总轮数。小于 1 时按 1 计算。
        lrf: 最后一轮的学习率系数。

    Returns:
        接受 epoch 序号、返回该轮学习率系数的函数。
    """
    n = max(int(epochs), 1)
    r = float(lrf)

    def lf(epoch: int) -> float:
        """第 epoch 轮的学习率系数。"""
        return (1.0 - float(epoch) / float(n)) * (1.0 - r) + r

    return lf


def full_epoch_batches(trainer: object) -> int | None:
    """一整轮的 batch 数。

    优先用 train_dataloader 的长度。limit_train_batches 会把 num_training_batches 截短，
    热身长度若跟着变，短跑里学习率会在几十步内升满。

    Args:
        trainer: Lightning Trainer。

    Returns:
        正整数长度。DataLoader 没有长度且 num_training_batches 不可用时为 None。
    """
    loader = getattr(trainer, "train_dataloader", None)
    if isinstance(loader, dict):
        loader = next(iter(loader.values()), None)
    if isinstance(loader, (list, tuple)):
        loader = loader[0] if loader else None
    if loader is not None:
        try:
            length = len(loader)
        except TypeError:
            length = None
        if isinstance(length, bool):
            length = None
        if isinstance(length, int) and length > 0:
            return length
        if isinstance(length, float) and length != float("inf") and length > 0:
            return int(length)
    # DataLoader 没有长度时，才退回可能被 limit 截短的批次数。
    nb = getattr(trainer, "num_training_batches", None)
    if isinstance(nb, bool) or nb is None or nb == float("inf"):
        return None
    if isinstance(nb, (int, float)) and nb > 0:
        return int(nb)
    return None


def apply_yolo_warmup(
    optimizer: torch.optim.Optimizer,
    *,
    ni: int,
    nw: int,
    epoch: int,
    lf: Callable[[int], float],
    warmup_bias_lr: float,
    warmup_momentum: float,
    momentum: float,
) -> None:
    """热身步内把学习率从起点插到本轮目标值。

    带 param_group 的组里，只有 bias 从 warmup_bias_lr 出发。
    没有标记时，第 0 组当作 bias。超过热身或热身步数为负时不改参数组。

    Args:
        optimizer: 要改学习率的优化器。
        ni: 从训练开始累计的步数。
        nw: 热身步数。小于 0 表示不做热身。
        epoch: 当前轮，用来取本轮学习率系数。
        lf: 接受 epoch、返回学习率系数。
        warmup_bias_lr: bias 组的起始学习率。
        warmup_momentum: 起始动量。
        momentum: 热身结束时的动量。
    """
    if nw < 0 or ni > nw:
        return
    target_factor = lf(epoch)
    for j, group in enumerate(optimizer.param_groups):
        initial = float(group.get("initial_lr", group["lr"]))
        # 没有 param_group 标记时，第 0 组是 bias。
        tag = group.get("param_group")
        if tag is None:
            is_bias = j == 0
        else:
            is_bias = tag == "bias"
        start = float(warmup_bias_lr) if is_bias else 0.0
        group["lr"] = interp(float(ni), 0.0, float(nw), start, initial * target_factor)
        if "momentum" in group:
            group["momentum"] = interp(
                float(ni), 0.0, float(nw), float(warmup_momentum), float(momentum)
            )


def interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """在两端之间按 x 线性插值，并截到两端之内。

    Args:
        x: 当前位置。
        x0: 起点位置。
        x1: 终点位置。与 x0 相同时返回 y1。
        y0: 起点的值。
        y1: 终点的值。

    Returns:
        截断后的插值。
    """
    if x1 == x0:
        return float(y1)
    t = (float(x) - float(x0)) / (float(x1) - float(x0))
    t = min(max(t, 0.0), 1.0)
    return float(y0) + t * (float(y1) - float(y0))


def _detect_cls_param_ids(root: nn.Module) -> set[int]:
    """收集 Detect 分类支路 cv3 与 one2one_cv3 的参数 id。"""
    boosted: set[int] = set()
    # cv3 与 one2one_cv3 是 Detect 的分类支路。
    for module in root.modules():
        if not isinstance(module, Detect):
            continue
        for attr in ("cv3", "one2one_cv3"):
            head = getattr(module, attr, None)
            if head is None:
                continue
            for param in head.parameters():
                boosted.add(id(param))
    return boosted
