# -*- coding: utf-8 -*-
"""
@File    :   sample_filter.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   分类样本表的类别重写和框几何过滤。
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ClassGroupResult(NamedTuple):
    """类别过滤结果。"""

    kept: pd.DataFrame
    class_map: dict[int, str]
    n_excluded: int


class BoxGeometryResult(NamedTuple):
    """框几何过滤结果。"""

    kept: pd.DataFrame
    n_invalid_wh: int
    n_short_side: int


def normalize_class_name_map(class_names: Optional[dict[Any, str]]) -> dict[int, str]:
    """把构造参数收成 {int: str}。None 和空字典都是空映射。"""
    if not class_names:
        return {}
    if not isinstance(class_names, dict):
        raise TypeError(
            "map_class_id_to_class_name 须为 dict 或 None，"
            f"收到 {type(class_names)!r}"
        )
    return {int(class_id): str(name) for class_id, name in class_names.items()}


def _check_class_groups(class_groups: dict[Any, Any], background_name: str) -> None:
    """检查分组形状、背景项、连续训练 id，以及原始 id 是否重复。"""
    groups: dict[int, list[int]] = {}
    background_id: Optional[int] = None
    for key, members in class_groups.items():
        group_id = int(key)
        if isinstance(members, str):
            if members != background_name:
                raise ValueError(
                    f"class_groups[{group_id}] 的字符串只能是 {background_name}，收到 {members!r}"
                )
            if background_id is not None:
                raise ValueError(f"class_groups 里有多个 {background_name}")
            background_id = group_id
            continue
        if isinstance(members, (bytes, bytearray)) or not isinstance(members, Sequence):
            raise TypeError(
                f"class_groups[{group_id}] 须为原始 class_id 列表或 {background_name}，"
                f"收到 {members!r}"
            )
        original_ids = [int(member) for member in members]
        if not original_ids:
            raise ValueError(f"class_groups[{group_id}] 为空")
        if len(original_ids) != len(set(original_ids)):
            raise ValueError(f"class_groups[{group_id}] 含重复 id: {original_ids}")
        groups[group_id] = original_ids
    occupied = set(groups)
    if background_id is not None:
        occupied.add(background_id)
    last = max(occupied)
    expected = set(range(last + 1))
    if occupied != expected:
        detail = f"，背景 id {background_id}" if background_id is not None else ""
        raise ValueError(
            f"class_groups 的键须组成连续的 0..{last}，收到 {sorted(groups)}{detail}"
        )
    seen: dict[int, int] = {}
    for group_id, original_ids in groups.items():
        for original_id in original_ids:
            if original_id in seen:
                raise ValueError(
                    f"原始 class_id {original_id} 同时出现在组 {seen[original_id]} 和组 {group_id}"
                )
            seen[original_id] = group_id


def _class_groups_from_config(
    class_groups: dict[Any, Any],
    background_name: str,
) -> tuple[dict[int, list[int]], Optional[int]]:
    """把已经检查过的 class_groups 收成 (分组, 背景训练 id)。"""
    groups: dict[int, list[int]] = {}
    background_id: Optional[int] = None
    for key, members in class_groups.items():
        group_id = int(key)
        if members == background_name:
            background_id = group_id
            continue
        groups[group_id] = [int(member) for member in members]
    return groups, background_id


def parse_class_groups(
    class_groups: Optional[dict[Any, Any]],
    *,
    background_name: str = "background",
) -> tuple[Optional[dict[int, list[int]]], Optional[int]]:
    """返回 (分组, background 的训练 id)。

    None 或空字典表示全部训练，背景 id 为 None。
    值为 background 的键没有原始 id。其余值是原始 class_id 列表。
    分组键和背景 id 合在一起须为 0..max。原始 id 不能重复，组不能为空。
    只有背景、没有原始 id 列表时，分组是空字典，表示不保留任何 CSV 类别。
    """
    if not class_groups:
        return None, None
    _check_class_groups(class_groups, background_name)
    return _class_groups_from_config(class_groups, background_name)


def load_map_class_id_to_class_name_from_csv(path: str | Path) -> dict[int, str]:
    """读取表头为 class_id, class_name 的 CSV，返回 {int: str}。"""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"类别映射 CSV 不存在：{csv_path}")
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV 无表头：{csv_path}")
        lower = {name.lower(): name for name in reader.fieldnames}
        if "class_id" not in lower or "class_name" not in lower:
            raise ValueError(
                f"CSV 须包含 class_id、class_name 列（表头不区分大小写）：{csv_path}"
            )
        id_col, name_col = lower["class_id"], lower["class_name"]
        out: dict[int, str] = {}
        for row in reader:
            raw_id = row.get(id_col)
            if raw_id is None or str(raw_id).strip() == "":
                continue
            class_id = int(str(raw_id).strip())
            name = str(row.get(name_col, "")).strip()
            if class_id in out and out[class_id] != name:
                raise ValueError(
                    f"同一 class_id 在映射 CSV 中对应多个 class_name：id={class_id} "
                    f"{out[class_id]!r} vs {name!r}（{csv_path}）"
                )
            out[class_id] = name
        return out


def names_by_original_id(table: pd.DataFrame) -> dict[int, str]:
    """原始 class_id 到 class_name。同一个 id 出现两个名字则报错。"""
    found: dict[int, str] = {}
    for raw_id, raw_name in zip(table["class_id"], table["class_name"]):
        text = str(raw_id).strip()
        if text == "":
            continue
        original_id = int(text)
        name = str(raw_name).strip()
        previous = found.get(original_id)
        if previous is not None and previous != name:
            raise ValueError(
                f"原始 class_id {original_id} 对应多个 class_name：{previous!r} 与 {name!r}"
            )
        found[original_id] = name
    return found


def group_names(table: pd.DataFrame, groups: dict[int, list[int]]) -> dict[int, str]:
    """分组训练 id 到用 + 拼起来的原名。

    某个原始 id 在当前表里没有行时写警告日志，名字里跳过它。
    """
    names = names_by_original_id(table)
    missing = sorted(
        {
            original_id
            for members in groups.values()
            for original_id in members
            if original_id not in names
        }
    )
    if missing:
        logger.warning("class_groups 中的原始 class_id 在 CSV 里不存在: %s", missing)
    return {
        group_id: "+".join(names[original_id] for original_id in members if original_id in names)
        for group_id, members in groups.items()
    }


def require_merged_samples(table: pd.DataFrame, groups: dict[int, list[int]]) -> None:
    """筛选后没有行的训练 id 只警告。"""
    if not groups:
        return
    present = set()
    if len(table) and "class_id" in table.columns:
        for value in table["class_id"]:
            text = str(value).strip()
            if text:
                present.add(int(text))
    missing = sorted(group_id for group_id in groups if group_id not in present)
    if missing:
        logger.warning("筛选后训练 id %s 没有样本。检查 class_groups", missing)


def rows_in_groups(
    table: pd.DataFrame,
    groups: dict[int, list[int]],
    merged: dict[int, str],
) -> pd.DataFrame:
    """留下分组成员，并把 class_id、class_name 改成训练 id 和组名。"""
    if not groups:
        return table.iloc[0:0].reset_index(drop=True)
    original_to_group = {
        original_id: group_id
        for group_id, members in groups.items()
        for original_id in members
    }
    original_ids = table["class_id"].map(
        lambda value: int(str(value).strip()) if str(value).strip() else -1
    )
    keep = original_ids.isin(original_to_group)
    filtered = table.loc[keep].copy()
    filtered["class_id"] = original_ids.loc[keep].map(original_to_group).astype(int)
    filtered["class_name"] = filtered["class_id"].map(merged)
    return filtered.reset_index(drop=True)


def filter_class_groups(
    table: pd.DataFrame,
    class_groups: Optional[dict[int, list[int]]],
    *,
    has_label: bool,
    allow_background: bool,
    background_id: Optional[int] = None,
    background_name: str = "background",
    given_class_names: Optional[dict[int, str]] = None,
) -> ClassGroupResult:
    """按 class_groups 留行，并改写 class_id、class_name。

    Args:
        table: 样本表。有标签时含 class_id、class_name。
        class_groups: 训练 id 到原始 class_id。None 表示不按类别删行。
            空字典表示不保留任何 CSV 类别。
        has_label: 表中有 class_id 列，且至少一行非空。
        allow_background: 为 False 且 background_id 有值时抛出 ValueError。
        background_id: class_groups 里值为 background 的训练 id。
        background_name: 写入 class_map 的背景名称。
        given_class_names: 没有类别列时使用的训练 id 到名称。

    Returns:
        留下的表、训练 id 到名称、丢掉的行数。

    Raises:
        ValueError: 不允许背景类时 class_groups 声明了 background。
    """
    if background_id is not None and not allow_background:
        raise ValueError("整图分类没有框外区域，不能把 class_groups 的值写成 background")
    if not has_label:
        kept = table
        class_map = dict(given_class_names or {})
        n_excluded = 0
    elif class_groups is None:
        kept = table
        class_map = names_by_original_id(table)
        n_excluded = 0
    else:
        class_map = group_names(table, class_groups)
        kept = rows_in_groups(table, class_groups, class_map)
        n_excluded = len(table) - len(kept)
    if allow_background and background_id is not None:
        class_map = dict(class_map)
        class_map[int(background_id)] = background_name
    return ClassGroupResult(kept, class_map, int(n_excluded))


def normalized_box_mask(table: pd.DataFrame) -> pd.Series:
    """框是有限的归一化 cxcywh：宽高在 (0, 1]，并且和单位图像有交集。

    完全落在图像外面的框为 False。贴着边界、只有一部分在图内的框为 True。
    ``w`` 或 ``h`` 大于 1 视为没有按归一化坐标填写（例如写成了像素）。
    """
    cx = pd.to_numeric(table["cx"], errors="coerce")
    cy = pd.to_numeric(table["cy"], errors="coerce")
    width = pd.to_numeric(table["w"], errors="coerce")
    height = pd.to_numeric(table["h"], errors="coerce")
    finite = cx.notna() & cy.notna() & width.notna() & height.notna()
    sized = (width > 0) & (height > 0) & (width <= 1) & (height <= 1)
    x1 = cx - width / 2.0
    y1 = cy - height / 2.0
    x2 = cx + width / 2.0
    y2 = cy + height / 2.0
    intersects = (x2 > 0) & (y2 > 0) & (x1 < 1) & (y1 < 1)
    return finite & sized & intersects


def filter_box_geometry(table: pd.DataFrame, min_side_px: float) -> BoxGeometryResult:
    """丢掉无效框，以及短边小于 min_side_px 的框。

    无效框包括宽高非正、宽高大于 1、坐标不是数字，以及和图像没有交集的框。

    Args:
        table: 含 cx、cy、w、h、img_w、img_h 的框表。
        min_side_px: 短边阈值。0 表示不按短边删行。

    Returns:
        留下的表，以及无效框、短边过小的行数。短边只在有效框上计数。
    """
    valid_wh = normalized_box_mask(table)
    invalid_wh = ~valid_wh
    if min_side_px > 0:
        box_w = pd.to_numeric(table["w"], errors="coerce")
        box_h = pd.to_numeric(table["h"], errors="coerce")
        img_w = pd.to_numeric(table["img_w"], errors="coerce")
        img_h = pd.to_numeric(table["img_h"], errors="coerce")
        short_side_px = np.minimum(box_w * img_w, box_h * img_h)
        short_side = valid_wh & (short_side_px < min_side_px)
    else:
        short_side = pd.Series(False, index=table.index)
    kept = table.loc[valid_wh & ~short_side].reset_index(drop=True)
    return BoxGeometryResult(kept, int(invalid_wh.sum()), int(short_side.sum()))
