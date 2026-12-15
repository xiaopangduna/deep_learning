# -*- coding: utf-8 -*-
"""
@File    :   base.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   dataset的基础类,负责读取CSV文件并生成样本表。
"""

from __future__ import annotations

import csv
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """把一份或多份 CSV 读成一张样本表。

    本类不实现 __getitem__。样本由子类定义。

    Methods:
        __len__: 返回样本表行数。

    Attributes:
        csv_paths: expanduser().resolve() 之后的绝对路径。
        key_map: 列重命名。键是表内列名，值是 CSV 表头。
        transform: 样本变换。本类只保存，由子类调用。None 表示不做变换。
        sample_path_table: 合并并重命名后的表。单元格为字符串，空单元格为 ""。
            子类可以在读取样本前整表替换，__len__ 跟随替换后的行数。

    Note:
        读入使用 dtype=str、keep_default_na=False。表头不可重复。
        重命名后的列名若冲突，本类不合并。
        重命名前，表头以 path 开头（不区分大小写）的列：第一个非空单元格若是相对路径，
        整列按该 CSV 所在目录补成绝对路径；单元格本身已是绝对路径的保持不变。
    """

    def __init__(
        self,
        csv_paths: Sequence[str | Path],
        key_map: dict[str, str],
        transform: Callable | None = None,
    ) -> None:
        """读入 CSV 并保存字段映射。

        Args:
            csv_paths: 至少一张已存在的 CSV。多张表的列名集合必须与第一张相同，列顺序以第一张为准。
            key_map: 键是读入后的列名，值是 CSV 原表头。空字典表示不重命名。
                每个值必须出现在表头中。未出现在值里的列保留原表头。
            transform: 样本变换。本类只保存，由子类在 __getitem__ 中调用。

        Raises:
            ValueError: csv_paths 为空、表头重复，或 key_map 指向不存在的列。
            FileNotFoundError: CSV 路径不是已存在的文件。
        """
        if not csv_paths:
            raise ValueError("csv_paths 不能为空")
        self.csv_paths: list[Path] = [Path(p).expanduser().resolve() for p in csv_paths]
        self.key_map = key_map
        self.transform = transform

        self.sample_path_table: pd.DataFrame = self._generate_sample_path_table()

    def __len__(self) -> int:
        """返回 sample_path_table 的行数。"""
        return len(self.sample_path_table)

    def _generate_sample_path_table(self) -> pd.DataFrame:
        """合并 CSV，补全路径列，并按 key_map 重命名。"""
        if not self.csv_paths:
            raise ValueError("csv_paths 不能为空")

        for path in self.csv_paths:
            if not path.is_file():
                raise FileNotFoundError(f"CSV 文件不存在：{path}")

        # 列集合须与首张表相同，顺序以首张为准。
        ref_headers = self.read_csv_fieldnames(self.csv_paths[0])
        for path in self.csv_paths[1:]:
            headers = self.read_csv_fieldnames(path)
            assert frozenset(ref_headers) == frozenset(headers), (
                f"CSV 列名不一致（忽略顺序后与首张表须相同）：首张 {self.csv_paths[0]} 为 {sorted(frozenset(ref_headers))!r}，"
                f"{path} 为 {sorted(frozenset(headers))!r}"
            )
        fieldnames = list(ref_headers)
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(
                "CSV 首行表头存在重复列名：无法与 key_map、DataFrame 列一一对应（"
                "csv.DictReader 对同名列会覆盖、pandas 可能改名或产生多列）。请先修正表头。"
                f" 当前表头：{fieldnames!r}"
            )

        for inner_field, csv_col in self.key_map.items():
            if csv_col not in fieldnames:
                raise ValueError(
                    f"key_map 中的 CSV 表头 {csv_col!r}（类内字段 {inner_field!r}）不在 CSV 表头中；"
                    f"当前表头：{fieldnames}"
                )

        rename_columns = {csv_col: inner for inner, csv_col in self.key_map.items()}
        col_order = [rename_columns.get(name, name) for name in fieldnames]

        frames: list[pd.DataFrame] = []
        for csv_path in self.csv_paths:
            csv_dir = csv_path.parent
            frame = pd.read_csv(
                csv_path, encoding="utf-8", dtype=str, keep_default_na=False
            )
            frame = frame[fieldnames].copy()
            # 重命名前补全路径，避免 key_map 改掉以 path 开头的原表头。
            self.resolve_relative_path_columns_if_needed(frame, csv_dir, fieldnames)
            frame.rename(columns=rename_columns, inplace=True)
            frame = frame.reindex(columns=col_order)
            frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=col_order)
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def read_csv_fieldnames(csv_path: Path) -> tuple[str, ...]:
        """返回 CSV 表头，顺序与文件中一致。"""
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            return tuple(fieldnames)

    @staticmethod
    def resolve_relative_path_columns_if_needed(
        frame: pd.DataFrame, csv_dir: Path, fieldnames: Sequence[str]
    ) -> None:
        """就地把相对路径补成绝对路径。

        只处理表头以 path 开头（不区分大小写）的列。该列第一个非空单元格已是绝对路径时，整列保持不变。
        """
        for col in fieldnames:
            if col not in frame.columns:
                continue
            if not col.lower().startswith("path"):
                continue
            values = frame[col].fillna("").astype(str)
            nonempty = values[values.str.strip() != ""]
            if nonempty.empty:
                continue
            first = nonempty.iloc[0].strip()
            if os.path.isabs(first):
                continue

            def to_absolute(value: Any) -> str:
                text = str(value).strip() if value is not None else ""
                if text == "" or text.lower() == "nan":
                    return ""
                if os.path.isabs(text):
                    return text
                return str((csv_dir / text).resolve())

            frame[col] = frame[col].apply(to_absolute)
