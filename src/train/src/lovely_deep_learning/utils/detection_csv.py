# -*- coding: utf-8 -*-
"""
@File    :   detection_csv.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   复制原表并追加预测列。有 detection_id 时按框对齐，否则按路径和框对齐。
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def score_map_by_detection_id(
    table,
    score_rows: Sequence[Any],
    *,
    log_label: str = "预测表",
) -> dict[str, Any] | None:
    """把筛后表的 ``detection_id`` 对齐到预测行。

    重复的 ``detection_id`` 不写入。行数对不上时返回空。

    Args:
        table: 带 ``detection_id`` 列的筛后表。
        score_rows: 与表行一一对应的预测。
        log_label: 日志里使用的表名。

    Returns:
        ``detection_id`` 到预测的映射。无法对齐时为 ``None``。
    """
    if "detection_id" not in getattr(table, "columns", []):
        logger.warning("测试表没有 detection_id，跳过%s", log_label)
        return None
    if len(table) != len(score_rows):
        logger.warning(
            "预测行数 %s 与筛后框数 %s 不一致，跳过%s",
            len(score_rows),
            len(table),
            log_label,
        )
        return None
    scored: dict[str, Any] = {}
    duplicated: set[str] = set()
    for detection_id, scores in zip(table["detection_id"].astype(str), score_rows):
        if detection_id in duplicated:
            continue
        if detection_id in scored:
            logger.warning("detection_id 重复，该框不写预测: %s", detection_id)
            duplicated.add(detection_id)
            del scored[detection_id]
            continue
        scored[detection_id] = scores
    return scored


def write_expanded_csvs_by_detection_id(
    root: Path,
    csv_paths: Sequence[Path | str],
    scored: dict[str, Any],
    extra_columns: Sequence[str],
    fill_row: Callable[[dict[str, str], Any | None], None],
    *,
    log_label: str = "预测表",
) -> None:
    """按原测试表复制一份并追加预测列，原表不改。

    Args:
        root: 副本写入目录。
        csv_paths: 原始测试表路径。
        scored: ``detection_id`` 到预测。
        extra_columns: 追加的列名。原表已有这些列时跳过该文件。
        fill_row: 按预测填写一行。预测为空时由调用方留空。
        log_label: 日志里使用的表名。
    """
    used_names: set[str] = set()
    for csv_path in csv_paths:
        _write_one_expanded_csv(
            root,
            Path(csv_path),
            scored,
            extra_columns,
            fill_row,
            used_names,
            log_label,
        )


def _expanded_csv_path(
    root: Path,
    csv_path: Path,
    used_names: set[str],
    log_label: str,
) -> Path | None:
    """选出副本路径。与原表相同时拒绝覆盖。"""
    if not csv_path.is_file():
        logger.warning("测试表不存在，跳过%s: %s", log_label, csv_path)
        return None
    out_name = csv_path.name
    if out_name in used_names:
        out_name = f"{csv_path.parent.name}_{csv_path.name}"
    used_names.add(out_name)
    out_path = root / out_name
    if out_path.resolve() == csv_path.resolve():
        logger.warning("%s与原表路径相同，拒绝覆盖: %s", log_label, csv_path)
        return None
    return out_path


def _write_one_expanded_csv(
    root: Path,
    csv_path: Path,
    scored: dict[str, Any],
    extra_columns: Sequence[str],
    fill_row: Callable[[dict[str, str], Any | None], None],
    used_names: set[str],
    log_label: str,
) -> None:
    """写出一张扩列后的测试表副本。"""
    out_path = _expanded_csv_path(root, csv_path, used_names, log_label)
    if out_path is None:
        return
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        source_rows = list(reader)
    if "detection_id" not in fieldnames:
        logger.warning("测试表没有 detection_id，跳过%s: %s", log_label, csv_path)
        return
    collision = [name for name in extra_columns if name in fieldnames]
    if collision:
        logger.warning("测试表已有预测列，跳过: %s", ", ".join(collision))
        return
    for row in source_rows:
        detection_id = (row.get("detection_id") or "").strip()
        fill_row(row, scored.get(detection_id))
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fieldnames, *extra_columns])
        writer.writeheader()
        writer.writerows(source_rows)
    logger.info("%s已保存到: %s", log_label, out_path)


def score_map_for_sample_table(
    table,
    score_rows: Sequence[Any],
    *,
    log_label: str = "预测表",
) -> tuple[str, dict[str, Any]] | None:
    """把筛后表对齐到预测行。

    有 ``detection_id`` 时按框对齐，否则按图像路径和框对齐。

    Args:
        table: 筛后样本表。
        score_rows: 与表行一一对应的预测。
        log_label: 日志里使用的表名。

    Returns:
        ``(对齐方式, 键到预测)``。无法对齐时为 ``None``。
        对齐方式是 ``detection_id`` 或 ``sample``。
    """
    if "detection_id" in getattr(table, "columns", []):
        scored = score_map_by_detection_id(table, score_rows, log_label=log_label)
        return None if scored is None else ("detection_id", scored)
    if len(table) != len(score_rows):
        logger.warning(
            "预测行数 %s 与筛后样本数 %s 不一致，跳过%s",
            len(score_rows),
            len(table),
            log_label,
        )
        return None
    scored: dict[str, Any] = {}
    duplicated: set[str] = set()
    for index, scores in enumerate(score_rows):
        key = _sample_key_from_table_row(table, index)
        if not key:
            logger.warning("样本缺少路径或框，该行不写预测")
            continue
        if key in duplicated:
            continue
        if key in scored:
            logger.warning("样本路径和框重复，该行不写预测: %s", key)
            duplicated.add(key)
            del scored[key]
            continue
        scored[key] = scores
    return "sample", scored


def write_expanded_csvs_for_sample_table(
    root: Path,
    csv_paths: Sequence[Path | str],
    scored: dict[str, Any],
    extra_columns: Sequence[str],
    fill_row: Callable[[dict[str, str], Any | None], None],
    *,
    match_by: str,
    key_map: Mapping[str, str] | None = None,
    log_label: str = "预测表",
) -> None:
    """按原表复制一份并追加预测列，原表不改。

    Args:
        root: 副本写入目录。
        csv_paths: 原始表路径。
        scored: 对齐键到预测。
        extra_columns: 追加的列名。原表已有这些列时跳过该文件。
        fill_row: 按预测填写一行。预测为空时由调用方留空。
        match_by: ``detection_id`` 或 ``sample``。
        key_map: 类内字段到 CSV 表头。按样本对齐时用来找路径列和框列。
        log_label: 日志里使用的表名。
    """
    used_names: set[str] = set()
    for csv_path in csv_paths:
        _write_one_expanded_csv_for_sample_table(
            root,
            Path(csv_path),
            scored,
            extra_columns,
            fill_row,
            used_names,
            match_by,
            key_map,
            log_label,
        )


def _sample_key_from_table_row(table, index: int) -> str:
    """用筛后表的路径和框生成对齐键。缺列时返回空字符串。"""
    columns = getattr(table, "columns", [])
    if "img_path" not in columns:
        return ""
    parts = [str(table.iloc[index]["img_path"]).strip()]
    for name in ("cx", "cy", "w", "h"):
        if name not in columns:
            return ""
        parts.append(str(table.iloc[index][name]).strip())
    if not parts[0]:
        return ""
    return "|".join(parts)


def _sample_key_from_csv_row(
    row: dict[str, str],
    csv_path: Path,
    key_map: Mapping[str, str] | None,
    resolve_relative: bool,
) -> str:
    """用原表一行的路径和框生成对齐键。缺列时返回空字符串。"""
    mapping = key_map or {}
    path_col = mapping.get("img_path", "path_img")
    img_path = _resolved_csv_img_path(row.get(path_col, ""), csv_path, resolve_relative)
    parts = [img_path]
    for name in ("cx", "cy", "w", "h"):
        column = mapping.get(name, name)
        if column not in row:
            return ""
        parts.append(str(row.get(column, "")).strip())
    if not img_path:
        return ""
    return "|".join(parts)


def _resolved_csv_img_path(raw: str, csv_path: Path, resolve_relative: bool) -> str:
    """按数据集同样的规则，把原表相对路径补成绝对路径。"""
    text = str(raw).strip()
    if not text or not resolve_relative or os.path.isabs(text):
        return text
    base = os.path.abspath(csv_path.parent)
    prefix = base if base.endswith(os.sep) else base + os.sep
    needs_norm = ("//" in text) or any(
        part in {".", ".."} for part in text.replace("\\", "/").split("/")
    )
    if needs_norm:
        return os.path.normpath(os.path.join(base, text))
    return prefix + text


def _csv_resolves_relative_paths(csv_path: Path, path_col: str) -> bool:
    """原表路径列第一个非空值是相对路径时，整列按 CSV 目录补全。"""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if path_col not in (reader.fieldnames or []):
            return False
        for row in reader:
            text = (row.get(path_col) or "").strip()
            if text:
                return not os.path.isabs(text)
    return False


def _write_one_expanded_csv_for_sample_table(
    root: Path,
    csv_path: Path,
    scored: dict[str, Any],
    extra_columns: Sequence[str],
    fill_row: Callable[[dict[str, str], Any | None], None],
    used_names: set[str],
    match_by: str,
    key_map: Mapping[str, str] | None,
    log_label: str,
) -> None:
    """写出一张扩列后的原表副本。"""
    out_path = _expanded_csv_path(root, csv_path, used_names, log_label)
    if out_path is None:
        return
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        source_rows = list(reader)
    if match_by == "detection_id" and "detection_id" not in fieldnames:
        logger.warning("原表没有 detection_id，跳过%s: %s", log_label, csv_path)
        return
    collision = [name for name in extra_columns if name in fieldnames]
    if collision:
        logger.warning("原表已有预测列，跳过: %s", ", ".join(collision))
        return
    path_col = (key_map or {}).get("img_path", "path_img")
    resolve_relative = (
        _csv_resolves_relative_paths(csv_path, path_col) if match_by == "sample" else False
    )
    for row in source_rows:
        if match_by == "detection_id":
            key = (row.get("detection_id") or "").strip()
        else:
            key = _sample_key_from_csv_row(row, csv_path, key_map, resolve_relative)
        fill_row(row, scored.get(key) if key else None)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fieldnames, *extra_columns])
        writer.writeheader()
        writer.writerows(source_rows)
    logger.info("%s已保存到: %s", log_label, out_path)
