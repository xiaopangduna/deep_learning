"""MuSGD：矩阵参数走 Muon 正交化更新，同时叠加一份 SGD。

分组方式和系数对齐 Ultralytics 8.4 ``build_optimizer``：``use_muon=True`` 的组
用 ``muon=0.2``、``sgd=1.0``。偏置和 BN 只走 SGD。
"""

from __future__ import annotations

import torch
from torch import optim


def zeropower_via_newtonschulz5(grad: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """五步 Newton-Schulz，近似把梯度正交化。输入为二维或一批二维矩阵。"""
    if grad.ndim not in {2, 3}:
        raise ValueError(f"Newton-Schulz 需要 2 维或 3 维张量，收到 {tuple(grad.shape)}")
    updated = grad.reshape(-1, grad.size(-2), grad.size(-1)).bfloat16()
    updated = updated / (updated.norm(dim=(-2, -1), keepdim=True) + eps)
    transposed = grad.size(-2) > grad.size(-1)
    if transposed:
        updated = updated.transpose(-2, -1)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        gram = updated @ updated.transpose(-2, -1)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        updated = torch.baddbmm(updated, poly, updated, beta=a)
    if transposed:
        updated = updated.transpose(-2, -1)
    return updated.reshape(grad.shape)


def muon_update(
    grad: torch.Tensor | list[torch.Tensor],
    momentum: torch.Tensor | list[torch.Tensor],
    beta: float = 0.95,
    nesterov: bool = True,
) -> torch.Tensor | list[torch.Tensor]:
    """动量后再正交化。相同列数的矩阵拼成一批，减少 kernel 启动。"""
    single = isinstance(grad, torch.Tensor)
    grads = [grad] if single else list(grad)
    momentums = [momentum] if single else list(momentum)
    torch._foreach_mul_(momentums, beta)
    torch._foreach_add_(momentums, grads, alpha=1 - beta)
    if nesterov:
        updates = list(torch._foreach_mul(momentums, beta))
        torch._foreach_add_(updates, grads, alpha=1 - beta)
    else:
        updates = list(momentums)

    buckets: dict[tuple, list] = {}
    for index, update in enumerate(updates):
        dense = update.is_contiguous()
        channels_last = (
            not dense and update.ndim == 4 and update.is_contiguous(memory_format=torch.channels_last)
        )
        if channels_last:
            matrix = update.permute(0, 2, 3, 1).flatten(1)
        elif update.ndim > 2:
            matrix = update.flatten(1)
        else:
            matrix = update.contiguous()
        scale = max(1.0, grads[index].size(-2) / grads[index].size(-1)) ** 0.5
        stride = update.stride() if dense or channels_last else None
        key = (matrix.size(1), scale, matrix.device, matrix.dtype)
        buckets.setdefault(key, []).append((index, matrix, stride))

    groups: list[tuple] = []
    for key, items in buckets.items():
        items.sort(key=lambda item: -item[1].size(0))
        start = 0
        for end in range(1, len(items) + 1):
            if end == len(items) or items[start][1].size(0) > 16 * items[end][1].size(0):
                groups.append((key, items[start:end]))
                start = end

    for (cols, scale, device, dtype), items in groups:
        stacked = torch.zeros(len(items), items[0][1].size(0), cols, device=device, dtype=dtype)
        torch._foreach_add_(
            [stacked[row, : matrix.size(0)] for row, (_, matrix, _) in enumerate(items)],
            [matrix for _, matrix, _ in items],
        )
        orthogonal = zeropower_via_newtonschulz5(stacked).contiguous()
        orthogonal = orthogonal.to(grads[items[0][0]].dtype).mul_(scale)
        for row, (index, matrix, stride) in enumerate(items):
            piece = orthogonal[row, : matrix.size(0)]
            if stride is None:
                updates[index] = piece.reshape(grads[index].shape)
            else:
                updates[index] = piece.as_strided(grads[index].shape, stride)
    return updates[0] if single else updates


class MuSGD(optim.Optimizer):
    """``use_muon=True`` 的组先做 Muon 步，再做一份缩放后的 SGD。其余组只做 SGD。"""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        use_muon: bool = False,
        muon: float = 0.5,
        sgd: float = 0.5,
    ):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "use_muon": use_muon,
        }
        super().__init__(params, defaults)
        self.muon = float(muon)
        self.sgd = float(sgd)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = [param for param in group["params"] if param.grad is not None]
            if not params:
                continue
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            for param in params:
                state = self.state[param]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                    if group["use_muon"]:
                        state["momentum_buffer_SGD"] = torch.zeros_like(param)
            if group["use_muon"]:
                updates = muon_update(
                    [param.grad for param in params],
                    [self.state[param]["momentum_buffer"] for param in params],
                    beta=beta,
                    nesterov=nesterov,
                )
                torch._foreach_add_(params, updates, alpha=-(lr * self.muon))
                buffers = [self.state[param]["momentum_buffer_SGD"] for param in params]
                lr *= self.sgd
            else:
                buffers = [self.state[param]["momentum_buffer"] for param in params]
            grads = [param.grad for param in params]
            decay = float(group["weight_decay"])
            if decay != 0.0:
                grads = torch._foreach_add(grads, params, alpha=decay)
            torch._foreach_mul_(buffers, beta)
            torch._foreach_add_(buffers, grads)
            if nesterov:
                updates = torch._foreach_add(grads, buffers, alpha=beta)
            else:
                updates = buffers
            torch._foreach_add_(params, updates, alpha=-lr)
        return loss
