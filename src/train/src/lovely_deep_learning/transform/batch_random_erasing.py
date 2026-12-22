# -*- coding: utf-8 -*-
"""
@File    :   batch_random_erasing.py
@Time    :   2026/12/22
@Author  :   xiaopangdun
@Desc    :   面向 GPU/CPU 4D 批次的逐图独立 RandomErasing。
"""

from __future__ import annotations

import math
from typing import Sequence, Union

import torch
from torch import nn


class BatchRandomErasing(nn.Module):
    """对 ``(B, C, H, W)`` 或 ``(C, H, W)`` 张量做逐图独立的 RandomErasing。

    ``torchvision.transforms.v2.RandomErasing`` 传入 4D batch 时只抽一次概率与
    矩形并整批共享；本模块为批内每张图像独立抽样是否擦除及擦除矩形，且全程采用
    向量化张量运算，无 CPU-GPU 同步，适合放在 GPU 侧 ``batch_transform_train``。
    """

    def __init__(
        self,
        p: float = 0.5,
        scale: Sequence[float] = (0.02, 0.33),
        ratio: Sequence[float] = (0.3, 3.3),
        value: Union[float, int, str, Sequence[float]] = 0.0,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p 须在 [0, 1]，收到 {p}")
        if len(scale) != 2 or scale[0] <= 0 or scale[1] < scale[0]:
            raise ValueError(f"scale 须为合法二元组 (min, max)，收到 {scale}")
        if len(ratio) != 2 or ratio[0] <= 0 or ratio[1] < ratio[0]:
            raise ValueError(f"ratio 须为合法二元组 (min, max)，收到 {ratio}")
        if isinstance(value, str) and value != "random":
            raise ValueError(f"字符串 value 只支持 'random'，收到 {value!r}")

        self.p = float(p)
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self._log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        self.value = value
        self.inplace = bool(inplace)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or img.numel() == 0:
            return img
        if img.ndim not in (3, 4):
            raise ValueError(
                f"BatchRandomErasing 仅支持 (C, H, W) 或 (B, C, H, W)，收到 shape={tuple(img.shape)}"
            )

        squeeze = img.ndim == 3
        x = img if self.inplace else img.clone()
        if squeeze:
            x = x.unsqueeze(0)

        bsz, channels, height, width = x.shape
        device = x.device
        selected = torch.rand(bsz, device=device) < self.p

        # 向量化采样 (h, w)，最多重采 3 轮，覆盖绝大多数 (scale, ratio) 组合，零同步。
        area = float(height * width)
        h = torch.zeros(bsz, dtype=torch.long, device=device)
        w = torch.zeros(bsz, dtype=torch.long, device=device)
        valid = torch.zeros(bsz, dtype=torch.bool, device=device)
        s_min, s_max = self.scale
        lr_min, lr_max = self._log_ratio

        for _ in range(3):
            need = selected & ~valid
            erase_area = area * (s_min + (s_max - s_min) * torch.rand(bsz, device=device))
            aspect = torch.exp(lr_min + (lr_max - lr_min) * torch.rand(bsz, device=device))
            cand_h = torch.round(torch.sqrt(erase_area * aspect)).long()
            cand_w = torch.round(torch.sqrt(erase_area / aspect)).long()
            cand_ok = (cand_h > 0) & (cand_w > 0) & (cand_h < height) & (cand_w < width)
            take = need & cand_ok
            h = torch.where(take, cand_h, h)
            w = torch.where(take, cand_w, w)
            valid = valid | take

        max_i = (height - h).clamp(min=1)
        max_j = (width - w).clamp(min=1)
        i = (torch.rand(bsz, device=device) * max_i).long()
        j = (torch.rand(bsz, device=device) * max_j).long()

        ys = torch.arange(height, device=device).view(1, height, 1)
        xs = torch.arange(width, device=device).view(1, 1, width)
        mask = (
            valid[:, None, None]
            & (ys >= i[:, None, None])
            & (ys < (i + h)[:, None, None])
            & (xs >= j[:, None, None])
            & (xs < (j + w)[:, None, None])
        ).unsqueeze(1)

        if isinstance(self.value, str):
            noise = torch.randn(x.shape, dtype=x.dtype, device=device)
            x.copy_(torch.where(mask, noise, x))
        elif isinstance(self.value, (int, float)):
            x.masked_fill_(mask, float(self.value))
        else:
            fill = torch.tensor(self.value, dtype=x.dtype, device=device)
            if fill.numel() == 1:
                x.masked_fill_(mask, float(fill.item()))
            elif fill.numel() == channels:
                fill = fill.view(1, channels, 1, 1)
                x.copy_(torch.where(mask, fill, x))
            else:
                raise ValueError(
                    f"value 长度须为 1 或通道数 {channels}，收到 {fill.numel()}"
                )

        return x.squeeze(0) if squeeze else x
