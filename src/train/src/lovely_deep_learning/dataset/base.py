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

import pandas as pd
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """把一份或多份 CSV 读成一张样本表。

    本类不实现 __getitem__。样本由子类定义。

    Methods:
        __len__: 返回样本表行数。
        refresh_sample_path_table: 每个训练 epoch 取 batch 前调用。默认不改样本表。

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
        拼接按字符串完成，不展开符号链接。
        训练模块在每个 epoch 取 batch 前调用 refresh_sample_path_table。需要重抽样本的子类覆写它。
        传入 sample_path_table 时跳过读 CSV，供分类样本表 cache 命中后直接装表。
    """

    def __init__(
        self,
        csv_paths: Sequence[str | Path],
        key_map: dict[str, str],
        transform: Callable | None = None,
        sample_path_table: pd.DataFrame | None = None,
    ) -> None:
        """读入 CSV 并保存字段映射。

        Args:
            csv_paths: 至少一张已存在的 CSV。多张表的列名集合必须与第一张相同，列顺序以第一张为准。
            key_map: 键是读入后的列名，值是 CSV 原表头。空字典表示不重命名。
                每个值必须出现在表头中。未出现在值里的列保留原表头。
            transform: 样本变换。本类只保存，由子类在 __getitem__ 中调用。
            sample_path_table: 已经建好的样本表。传入时不再读 CSV，但仍检查 CSV 文件存在。
                None 表示按 csv_paths 现场读表。

        Raises:
            ValueError: csv_paths 为空、表头重复，或 key_map 指向不存在的列。
            FileNotFoundError: CSV 路径不是已存在的文件。
        """
        if not csv_paths:
            raise ValueError("csv_paths 不能为空")
        self.csv_paths: list[Path] = [Path(p).expanduser().resolve() for p in csv_paths]
        self.key_map = key_map
        self.transform = transform
        if sample_path_table is None:
            self.sample_path_table = self._generate_sample_path_table()
            return
        self._require_csv_files()
        self.sample_path_table = sample_path_table

    def __len__(self) -> int:
        """返回 sample_path_table 的行数。"""
        return len(self.sample_path_table)

    def refresh_sample_path_table(self) -> None:
        """每个训练 epoch 取 batch 前调用。默认不改样本表。"""
        return

    def _require_csv_files(self) -> None:
        """确认 csv_paths 里的文件都存在。"""
        for path in self.csv_paths:
            if not path.is_file():
                raise FileNotFoundError(f"CSV 文件不存在：{path}")

    def _generate_sample_path_table(self) -> pd.DataFrame:
        """合并 CSV，补全路径列，并按 key_map 重命名。"""
        if not self.csv_paths:
            raise ValueError("csv_paths 不能为空")
        self._require_csv_files()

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
        相对路径按 CSV 目录做字符串拼接，不展开符号链接。

        Args:
            frame: 读入后的表，就地修改路径列。
            csv_dir: CSV 所在目录。
            fieldnames: 要检查的表头，顺序与 CSV 一致。
        """
        base = os.path.abspath(csv_dir)
        prefix = base if base.endswith(os.sep) else base + os.sep
        for col in fieldnames:
            if col not in frame.columns or not str(col).lower().startswith("path"):
                continue
            text = frame[col].fillna("").astype(str).str.strip()
            nonempty = text[text.ne("")]
            if nonempty.empty or os.path.isabs(nonempty.iloc[0]):
                continue
            frame[col] = BaseDataset._join_csv_dir(text, prefix)


    @staticmethod
    def _join_csv_dir(text: pd.Series, prefix: str) -> pd.Series:
        """把相对路径接到 CSV 目录上。绝对路径、空单元格和 nan 保持原规则。"""
        empty = text.eq("") | text.str.lower().eq("nan")
        absolute = BaseDataset._absolute_path_mask(text)
        out = text.mask(empty, "")
        relative = ~empty & ~absolute
        if not bool(relative.any()):
            return out
        rel_text = text.loc[relative]
        # `.`、`..` 和重复斜杠才做词法归一化，普通相对路径直接拼接。
        needs_norm = rel_text.str.contains(
            r"//|(?:^|[/\\])\.\.?(?:[/\\]|$)", regex=True
        ).fillna(False)
        plain = rel_text.index[~needs_norm.to_numpy()]
        if len(plain):
            out.loc[plain] = prefix + rel_text.loc[plain]
        dotted = rel_text.index[needs_norm.to_numpy()]
        if len(dotted):
            base = os.sep if prefix == os.sep else prefix[:-1]
            out.loc[dotted] = [
                os.path.normpath(os.path.join(base, item))
                for item in rel_text.loc[dotted]
            ]
        return out

    @staticmethod
    def _absolute_path_mask(text: pd.Series) -> pd.Series:
        """标出绝对路径。POSIX 下与 os.path.isabs 一致，避免逐格调用。"""
        if os.name == "nt":
            return text.map(os.path.isabs)
        return text.str.startswith(os.sep)
