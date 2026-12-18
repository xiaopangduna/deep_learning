# -*- coding: utf-8 -*-
"""
@File    :   memory_monitor.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   定期把训练进程和子进程的内存写入 CSV。
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl


def _read_vm_rss_kb(pid: int) -> int:
    """读取进程的常驻内存，单位 kB，读不到时返回 0。"""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    # VmRSS 行的格式是 ``VmRSS:   123456 kB``。
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        return 0
    return 0


def _read_available_mem_kb() -> int:
    """读取系统可用内存，单位 kB，读不到时返回 0。"""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except (FileNotFoundError, PermissionError, ValueError):
        return 0
    return 0


def _read_children_pids(pid: int) -> list[int]:
    """读取进程的直接子进程号，读不到时返回空列表。"""
    try:
        with open(f"/proc/{pid}/task/{pid}/children", "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []
    if not raw:
        return []
    pids: list[int] = []
    for token in raw.split():
        try:
            pids.append(int(token))
        except ValueError:
            continue
    return pids


class MemoryMonitorCallback(pl.Callback):
    """定期把 CPU 内存写入 CSV。

    记录训练进程和直接子进程的常驻内存。子进程通常是 DataLoader worker，
    长时间训练结束后可以据此回看内存。

    Methods:
        on_fit_start: 创建 CSV 并写入表头和第一行。
        on_train_batch_end: 按步数间隔追加一行。
        on_fit_end: 训练结束时再写一行。

    Attributes:
        save_dir: CSV 所在目录。
        filename: CSV 文件名。
        log_every_n_steps: 每隔多少个 global step 记录一次。
        csv_path: 已经打开的 CSV 路径。尚未开始训练时为 ``None``。
    """

    def __init__(
        self,
        save_dir: str = "logs/memory",
        filename: str = "memory_usage.csv",
        log_every_n_steps: int = 200,
    ):
        """记下输出位置和记录间隔。

        Args:
            save_dir: CSV 所在目录。
            filename: CSV 文件名。
            log_every_n_steps: 记录间隔。小于 1 时按 1 处理。
        """
        super().__init__()
        self.save_dir = Path(save_dir)
        self.filename = filename
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.csv_path: Path | None = None
        self._last_logged_step = -1

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """创建 CSV，写入表头和训练开始时的一行。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.save_dir / self.filename
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    "timestamp",
                    "epoch",
                    "global_step",
                    "batch_idx",
                    "main_pid",
                    "main_rss_kb",
                    "children_count",
                    "children_total_rss_kb",
                    "children_max_rss_kb",
                    "mem_available_kb",
                ]
            )
        self._write_row(trainer=trainer, batch_idx=-1)

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        """到达记录间隔时追加一行内存。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
            outputs: 本 batch 的 step 输出。本回调不读取它。
            batch: 本 batch 的数据。本回调不读取它。
            batch_idx: 本 batch 在 epoch 里的下标。
        """
        step = trainer.global_step
        if step == self._last_logged_step:
            return
        if step % self.log_every_n_steps != 0:
            return
        self._write_row(trainer=trainer, batch_idx=batch_idx)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """训练结束时再写一行内存。

        Args:
            trainer: 当前训练器。
            pl_module: 当前模块。本回调不读取它。
        """
        self._write_row(trainer=trainer, batch_idx=-1)

    def _write_row(self, trainer: pl.Trainer, batch_idx: int) -> None:
        """把当前进程和子进程的内存追加到 CSV。"""
        if self.csv_path is None:
            return

        main_pid = os.getpid()
        main_rss_kb = _read_vm_rss_kb(main_pid)
        child_rss = [_read_vm_rss_kb(pid) for pid in _read_children_pids(main_pid)]
        child_rss = [value for value in child_rss if value > 0]
        row = [
            datetime.now().isoformat(timespec="seconds"),
            trainer.current_epoch,
            trainer.global_step,
            batch_idx,
            main_pid,
            main_rss_kb,
            len(child_rss),
            sum(child_rss),
            max(child_rss) if child_rss else 0,
            _read_available_mem_kb(),
        ]
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(row)
        self._last_logged_step = trainer.global_step
