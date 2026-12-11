"""YOLOv8 参数分组与线性衰减（对齐 Ultralytics ``build_optimizer`` / ``lf``）。"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from lovely_deep_learning.nn.head import Detect


def split_yolo_param_groups(
    root: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """``g0`` conv 权重（有 wd）、``g1`` Norm 权重（无 wd）、``g2`` bias（无 wd）。"""
    g0: list[nn.Parameter] = []
    g1: list[nn.Parameter] = []
    g2: list[nn.Parameter] = []
    bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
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


def _detect_cls_param_ids(root: nn.Module) -> set[int]:
    """Detect 分类支路 ``cv3`` / ``one2one_cv3`` 的参数。Ultralytics 8.4 给这些参数 3 倍学习率。"""
    boosted: set[int] = set()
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


def build_musgd_param_groups(
    root: nn.Module,
    *,
    lr: float,
    momentum: float,
    weight_decay: float,
    nesterov: bool = True,
    head_lr_gain: float = 3.0,
) -> list[dict]:
    """Ultralytics 8.4 ``optimizer=auto`` 走到 MuSGD 时的参数组。

    4 维 / 2 维权重走 Muon，BN 与 bias 只走 SGD。分类头参数的学习率再乘 ``head_lr_gain``。
    空组不放进优化器。
    """
    boosted = _detect_cls_param_ids(root)
    bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    buckets: dict[str, list[tuple[str, nn.Parameter]]] = {
        "weight": [],
        "bn": [],
        "bias": [],
        "muon": [],
    }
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


def yolo_linear_lf(epochs: int, lrf: float) -> Callable[[int], float]:
    """``(1 - epoch/epochs) * (1 - lrf) + lrf``。"""
    n = max(int(epochs), 1)
    r = float(lrf)

    def lf(epoch: int) -> float:
        return (1.0 - float(epoch) / float(n)) * (1.0 - r) + r

    return lf


def interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 == x0:
        return float(y1)
    t = (float(x) - float(x0)) / (float(x1) - float(x0))
    t = min(max(t, 0.0), 1.0)
    return float(y0) + t * (float(y1) - float(y0))


def full_epoch_batches(trainer: object) -> int | None:
    """一整轮的 batch 数。不用 Lightning 的 ``num_training_batches``。

    ``limit_train_batches`` 会把后者截短。热身长度若跟着变，短跑里学习率会在几十步内升满。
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
    """``ni<=nw`` 时插值学习率。

    带 ``param_group`` 的组（MuSGD）里，只有 ``bias`` 从 ``warmup_bias_lr`` 出发。
    没有标记时保持旧约定：第 0 组是 bias。
    """
    if nw < 0 or ni > nw:
        return
    target_factor = lf(epoch)
    for j, group in enumerate(optimizer.param_groups):
        initial = float(group.get("initial_lr", group["lr"]))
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
