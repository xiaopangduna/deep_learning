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

from typing import NamedTuple, Optional

import numpy as np
import pandas as pd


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
    from .image_classifier import ImageClassifierDataset

    if background_id is not None and not allow_background:
        raise ValueError("整图分类没有框外区域，不能把 class_groups 的值写成 background")
    if not has_label:
        kept = table
        class_map = dict(given_class_names or {})
        n_excluded = 0
    elif class_groups is None:
        kept = table
        class_map = ImageClassifierDataset.names_by_original_id(table)
        n_excluded = 0
    else:
        class_map = ImageClassifierDataset.group_names(table, class_groups)
        kept = ImageClassifierDataset.rows_in_groups(table, class_groups, class_map)
        n_excluded = len(table) - len(kept)
    if allow_background and background_id is not None:
        class_map = dict(class_map)
        class_map[int(background_id)] = background_name
    return ClassGroupResult(kept, class_map, int(n_excluded))


def filter_box_geometry(table: pd.DataFrame, min_side_px: float) -> BoxGeometryResult:
    """丢掉 w 或 h 非正的框，以及短边小于 min_side_px 的框。

    Args:
        table: 含 w、h、img_w、img_h 的框表。
        min_side_px: 短边阈值。0 表示不按短边删行。

    Returns:
        留下的表，以及无效宽高、短边过小的行数。短边只在宽高为正的框上计数。
    """
    width = table["w"].astype(float)
    height = table["h"].astype(float)
    valid_wh = (width > 0) & (height > 0)
    invalid_wh = ~valid_wh
    if min_side_px > 0:
        short_side_px = np.minimum(
            width * table["img_w"].astype(float),
            height * table["img_h"].astype(float),
        )
        short_side = valid_wh & (short_side_px < min_side_px)
    else:
        short_side = pd.Series(False, index=table.index)
    kept = table.loc[valid_wh & ~short_side].reset_index(drop=True)
    return BoxGeometryResult(kept, int(invalid_wh.sum()), int(short_side.sum()))
