# -*- coding: utf-8 -*-
"""
@File    :   io.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   表格导出、路径名、唯一图片路径，以及数字文本格式化。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def _class_display_name_or_id(
    class_names: Mapping[Any, str] | None, class_id: int
) -> str:
    """有映射则用类名字符串，否则用 ``str(class_id)``（键支持 int 或 str）。"""
    if class_names is not None:
        name = class_names.get(class_id, class_names.get(str(class_id)))
        if name is not None:
            return name
    return str(class_id)


def instances_to_json_str(
    xyxy: np.ndarray,
    cls_ids: np.ndarray,
    class_names: Mapping[Any, str] | None,
    scores: np.ndarray | None = None,
) -> str:
    """每张图的目标列表，写入 CSV 的一列（JSON 文本）；``class_name`` 恒为可读标签。"""
    rows: list[dict[str, Any]] = []
    for j in range(xyxy.shape[0]):
        cid = int(cls_ids[j])
        item: dict[str, Any] = {
            "class_id": cid,
            "class_name": _class_display_name_or_id(class_names, cid),
            "bbox_xyxy": [float(xyxy[j, k]) for k in range(4)],
        }
        if scores is not None and j < len(scores):
            item["confidence"] = float(scores[j])
        rows.append(item)
    return json.dumps(rows, ensure_ascii=False)


def write_row_dicts_to_csv_path_skip_if_empty(
    csv_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """
    将「字典行」列表转为 ``DataFrame`` 并写入 ``csv_path``（无行索引列）。

    若 ``rows`` 为空则什么也不做（不创建文件）。写入成功后打印保存路径。
    不创建父目录；调用方需保证 ``csv_path.parent`` 已存在。
    """
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"CSV 已保存: {csv_path}")


def write_rows_csv(path: Path, rows: list[dict[str, Any]], message: str) -> None:
    """把结果行写成 CSV，并记下保存路径。

    Args:
        path: 输出 CSV 路径。
        rows: 逐行字典。
        message: 日志格式，里面用 ``%s`` 接收保存路径。
    """
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info(message, path)


def path_component(name: str, *, replace_space: bool = False) -> str:
    """把文本收成可以放进路径的一段。

    Args:
        name: 原始文本。
        replace_space: 为真时把空格也换成下划线。

    Returns:
        去掉首尾空白后的路径段。空文本返回 ``unknown``。
    """
    text = str(name).strip() or "unknown"
    text = text.replace("/", "_").replace("\\", "_")
    if replace_space:
        text = text.replace(" ", "_")
    return text


def unique_jpg_path(directory: Path, stem: str) -> Path:
    """返回目录里尚未占用的 ``stem.jpg``。

    Args:
        directory: 目标目录。不存在时创建。
        stem: 文件名主干。

    Returns:
        ``stem.jpg``。已存在时依次用 ``stem_1.jpg``、``stem_2.jpg``。
    """
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}.jpg"
    if not candidate.exists():
        return candidate
    index = 1
    while True:
        candidate = directory / f"{stem}_{index}.jpg"
        if not candidate.exists():
            return candidate
        index += 1


def format_optional_float(value: object) -> str:
    """把有限数字收成文本，缺失或非有限时返回空字符串。

    Args:
        value: 待格式化的值。

    Returns:
        去掉末尾 0 的小数文本。无法解析或非有限时为空字符串。
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return format(number, ".6f").rstrip("0").rstrip(".")
