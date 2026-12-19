# -*- coding: utf-8 -*-
"""
@File    :   box_crop_distribution.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   框级分类样本表的类别、几何分布，以及筛完后的划分对照。
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .plot import ensure_agg_backend, rgb_from_matplotlib_figure
from .sample_filter import normalized_box_mask

# 丢掉的框按互斥顺序计数，三者之和加上保留数等于过滤前行数：
# 1. 无效框：宽高非正、宽高大于 1、坐标不是数字，或框和图像没有交集
# 2. 其余里短边 min(w*img_w, h*img_h) 小于 min_side_px
# 3. 其余里类别不在 class_groups 中。未传分组时这一项为 0
# 几何量只在保留下来的框上计算。short_side_before_filter 是有效框在短边阈值之前的分布。
# 建议损失权重为 n / (k * n_c)，k 是有样本的类别数，均值为 1。

SHORT_SIDE_BINS = (
    ("lt_16", "16 以下", None, 16.0),
    ("16_32", "16-32", 16.0, 32.0),
    ("32_64", "32-64", 32.0, 64.0),
    ("64_128", "64-128", 64.0, 128.0),
    ("128_224", "128-224", 128.0, 224.0),
    ("ge_224", ">=224", 224.0, None),
)

# 开训报告用更细的分箱，方便在 64 和 128 之间选阈值。
SHORT_SIDE_REPORT_BINS = (
    ("lt_16", "<16", None, 16.0),
    ("16_32", "16-32", 16.0, 32.0),
    ("32_48", "32-48", 32.0, 48.0),
    ("48_64", "48-64", 48.0, 64.0),
    ("64_80", "64-80", 64.0, 80.0),
    ("80_96", "80-96", 80.0, 96.0),
    ("96_112", "96-112", 96.0, 112.0),
    ("112_128", "112-128", 112.0, 128.0),
    ("128_160", "128-160", 128.0, 160.0),
    ("160_192", "160-192", 160.0, 192.0),
    ("192_224", "192-224", 192.0, 224.0),
    ("ge_224", ">=224", 224.0, None),
)

_SHORT_SIDE_PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
_BOX_COLUMNS = ("cx", "cy", "w", "h", "img_w", "img_h")
_SPLIT_ORDER = ("train", "val", "test", "predict")
_SPLIT_TITLES = {
    "train": "训练集",
    "val": "验证集",
    "test": "测试集",
    "predict": "预测集",
}
_CHART_COLORS = {
    "train": "#4C78A8",
    "val": "#F58518",
    "test": "#54A24B",
    "predict": "#E45756",
}
MAX_CHART_CLASSES = 30


def _parse_original_class_id(value: object) -> int:
    text = str(value).strip()
    if text == "":
        return -1
    return int(text)


def box_keep_masks(
    table: pd.DataFrame,
    *,
    min_side_px: float,
    has_label: bool,
    class_groups: Optional[dict[int, list[int]]],
) -> dict[str, pd.Series]:
    """返回与 ``table`` 对齐的互斥布尔掩码：``invalid_wh``、``short_side``、``class_excluded``、``keep``。

    ``class_groups is None`` 时不按类别丢掉框。空字典表示没有要保留的原始 id。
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
    remaining = valid_wh & ~short_side
    if has_label and class_groups is not None:
        original_ids = table["class_id"].map(_parse_original_class_id)
        allowed = {
            original_id
            for members in class_groups.values()
            for original_id in members
        }
        class_excluded = remaining & ~original_ids.isin(allowed)
    else:
        class_excluded = pd.Series(False, index=table.index)
    keep = remaining & ~class_excluded
    return {
        "invalid_wh": invalid_wh,
        "short_side": short_side,
        "class_excluded": class_excluded,
        "keep": keep,
    }


def _percentiles(values: np.ndarray) -> dict[str, Optional[float]]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"p5": None, "p50": None, "p95": None}
    p5, p50, p95 = np.percentile(finite, [5, 50, 95])
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95)}


def _short_side_bins(
    short_side_px: np.ndarray,
    bins: Sequence[tuple[str, str, Optional[float], Optional[float]]] = SHORT_SIDE_BINS,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, _label, lower, upper in bins:
        chosen = np.ones(short_side_px.shape, dtype=bool)
        if lower is not None:
            chosen &= short_side_px >= lower
        if upper is not None:
            chosen &= short_side_px < upper
        counts[key] = int(chosen.sum())
    return counts


def short_side_px(table: pd.DataFrame) -> np.ndarray:
    """有效框的短边像素。``min(w*img_w, h*img_h)``，有效框与过滤用的是同一套判断。"""
    valid = normalized_box_mask(table).to_numpy()
    width = pd.to_numeric(table["w"], errors="coerce").to_numpy()
    height = pd.to_numeric(table["h"], errors="coerce").to_numpy()
    short = np.minimum(
        width * pd.to_numeric(table["img_w"], errors="coerce").to_numpy(),
        height * pd.to_numeric(table["img_h"], errors="coerce").to_numpy(),
    )
    return short[valid]


def short_side_population(values: np.ndarray) -> dict[str, Any]:
    """过滤前短边的分位数和分箱。空数组时分位数为 ``None``，分箱为 0。"""
    finite = values[np.isfinite(values)] if values.size else values
    percentiles = {f"p{q}": None for q in _SHORT_SIDE_PERCENTILES}
    if finite.size:
        for q, value in zip(_SHORT_SIDE_PERCENTILES, np.percentile(finite, list(_SHORT_SIDE_PERCENTILES))):
            percentiles[f"p{q}"] = float(value)
    return {
        "n": int(finite.size),
        "percentiles": percentiles,
        "bins": _short_side_bins(finite, SHORT_SIDE_REPORT_BINS),
    }


def geometry_summary(table: pd.DataFrame, box_scale: float) -> Optional[dict[str, Any]]:
    """保留框的短边、宽高比、面积，以及 ``box_scale`` 外扩后贴出图像边界的比例。"""
    if table.empty:
        return None
    img_w = table["img_w"].astype(float).to_numpy()
    img_h = table["img_h"].astype(float).to_numpy()
    box_w = table["w"].astype(float).to_numpy() * img_w
    box_h = table["h"].astype(float).to_numpy() * img_h
    short_side_px = np.minimum(box_w, box_h)
    area_px = box_w * box_h
    aspect = np.divide(box_w, box_h, out=np.full_like(box_w, np.nan), where=box_h > 0)
    abs_w = np.maximum(box_w * box_scale, 1.0)
    abs_h = np.maximum(box_h * box_scale, 1.0)
    abs_cx = table["cx"].astype(float).to_numpy() * img_w
    abs_cy = table["cy"].astype(float).to_numpy() * img_h
    x1 = np.floor(abs_cx - abs_w / 2.0)
    y1 = np.floor(abs_cy - abs_h / 2.0)
    x2 = np.ceil(abs_cx + abs_w / 2.0)
    y2 = np.ceil(abs_cy + abs_h / 2.0)
    clipped = (x1 < 0) | (y1 < 0) | (x2 > img_w) | (y2 > img_h)
    return {
        "short_side_px": _percentiles(short_side_px),
        "short_side_bins": _short_side_bins(short_side_px),
        "aspect": _percentiles(aspect),
        "area_px": _percentiles(area_px),
        "clip_ratio": float(clipped.mean()),
    }


def class_summary(
    table: pd.DataFrame,
    class_map: dict[int, str],
    member_counts: Optional[dict[int, list[dict[str, Any]]]] = None,
) -> tuple[list[dict[str, Any]], list[float], list[int]]:
    """过滤后的类别计数、占比，以及有样本类别上的逆频率权重。"""
    observed: dict[int, int] = {}
    observed_name: dict[int, str] = {}
    if not table.empty and "class_id" in table.columns:
        class_ids = table["class_id"].map(_parse_original_class_id)
        for class_id, class_name in zip(class_ids, table["class_name"].astype(str)):
            if class_id < 0:
                continue
            observed[class_id] = observed.get(class_id, 0) + 1
            observed_name.setdefault(class_id, class_name)
    all_ids = set(class_map) | set(observed)
    n_kept = sum(observed.values())
    positive_ids = [class_id for class_id in sorted(all_ids) if observed.get(class_id, 0) > 0]
    k = len(positive_ids)
    classes: list[dict[str, Any]] = []
    for class_id in sorted(all_ids):
        count = observed.get(class_id, 0)
        weight = None if count == 0 or k == 0 else float(n_kept) / (k * count)
        entry: dict[str, Any] = {
            "class_id": int(class_id),
            "class_name": class_map.get(class_id, observed_name.get(class_id, str(class_id))),
            "count": int(count),
            "ratio": 0.0 if n_kept == 0 else float(count) / n_kept,
            "weight": weight,
        }
        if member_counts is not None and class_id in member_counts:
            entry["members"] = member_counts[class_id]
        classes.append(entry)
    weights = [float(entry["weight"]) for entry in classes if entry["count"] > 0]
    weight_ids = [int(entry["class_id"]) for entry in classes if entry["count"] > 0]
    return classes, weights, weight_ids


def mapping_status(table: pd.DataFrame, class_map: dict[int, str]) -> dict[str, Any]:
    """类别映射是否与过滤后的表一致，以及 ``class_id`` 是否连续。只记录，不中断训练。"""
    warnings: list[str] = []
    if table.empty or "class_id" not in table.columns:
        return {"consistent": True, "continuous": True, "span": None, "warnings": warnings}
    raw = table["class_id"].astype(str).str.strip()
    numeric = pd.to_numeric(raw.where(raw != "", pd.NA), errors="coerce")
    bad_mask = numeric.isna()
    if bad_mask.any():
        bad_values = sorted(set(table.loc[bad_mask, "class_id"].astype(str)))
        warnings.append(f"发现无法转换为整数的 class_id: {bad_values}")
    valid = table.loc[~bad_mask]
    valid_ids = numeric.loc[~bad_mask].astype(int)
    consistent = not bool(bad_mask.any())
    actual = set(int(value) for value in valid_ids.tolist())
    if class_map:
        expected = valid_ids.map(class_map)
        names = valid["class_name"].astype(str)
        mismatch = expected.isna() | (expected.astype(str) != names)
        if bool(mismatch.any()):
            consistent = False
            shown = valid.loc[mismatch.to_numpy(), ["class_id", "class_name"]].drop_duplicates().head(8)
            for class_id, class_name in shown.itertuples(index=False):
                parsed = _parse_original_class_id(class_id)
                mapped = class_map.get(parsed, "（无）")
                warnings.append(
                    f"map_class_id_to_class_name 与实际数据不一致: ID {parsed}, "
                    f"映射中为 {mapped!r}, 实际为 {class_name!r}"
                )
        unused = sorted(set(class_map) - actual)
        if unused:
            warnings.append(f"映射中存在数据中未使用的 ID: {unused}")
    else:
        warnings.append("map_class_id_to_class_name 为空，跳过与映射表的校验")
    continuous = True
    span = None
    if actual:
        min_id, max_id = min(actual), max(actual)
        missing = sorted(set(range(min_id, max_id + 1)) - actual)
        if missing:
            continuous = False
            warnings.append(f"class_id 不连续，缺少 ID: {missing}")
        else:
            span = str(min_id) if min_id == max_id else f"{min_id}-{max_id}"
    return {
        "consistent": consistent,
        "continuous": continuous,
        "span": span,
        "warnings": warnings,
    }


def assemble_distribution(
    *,
    n_raw: int,
    masks: dict[str, pd.Series],
    kept: pd.DataFrame,
    raw: pd.DataFrame,
    box_scale: float,
    min_side_px: float,
    class_map: dict[int, str],
    member_counts: Optional[dict[int, list[dict[str, Any]]]],
    has_label: bool,
) -> dict[str, Any]:
    dropped = {
        "invalid_wh": int(masks["invalid_wh"].sum()),
        "short_side": int(masks["short_side"].sum()),
        "class_excluded": int(masks["class_excluded"].sum()),
    }
    n_kept = int(len(kept))
    n_dropped = sum(dropped.values())
    if n_raw != n_dropped + n_kept:
        raise RuntimeError(
            f"过滤计数对不上: 过滤前 {n_raw}，丢掉 {n_dropped}，过滤后 {n_kept}"
        )
    if has_label:
        classes, weights, weight_ids = class_summary(kept, class_map, member_counts)
        mapping = mapping_status(kept, class_map)
    else:
        classes, weights, weight_ids = [], [], []
        mapping = {"consistent": True, "continuous": True, "span": None, "warnings": []}
    n_images = int(kept["img_path"].astype(str).nunique()) if n_kept else 0
    return {
        "n_raw": int(n_raw),
        "dropped": dropped,
        "n_dropped": int(n_dropped),
        "n_kept": n_kept,
        "n_images": n_images,
        "boxes_per_image": None if n_images == 0 else float(n_kept) / n_images,
        "classes": classes,
        "suggested_weight": weights,
        "suggested_weight_class_ids": weight_ids,
        "geometry": geometry_summary(kept, box_scale),
        "mapping": mapping,
        "min_side_px": float(min_side_px),
        "short_side_before_filter": short_side_population(short_side_px(raw)),
    }


def training_class_rows(classes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """训练日志用的类别行：融合后的 id、名称、留下的框数和占比。"""
    return [
        {
            "class_id": int(entry["class_id"]),
            "class_name": str(entry["class_name"]),
            "count": int(entry["count"]),
            "ratio": float(entry["ratio"]),
        }
        for entry in classes
    ]


def _class_table(classes: Sequence[dict[str, Any]]) -> list[str]:
    if not classes:
        return ["类别: （无）"]
    names = [str(entry["class_name"]) for entry in classes]
    name_width = max(len("class_name"), max(len(name) for name in names))
    lines = [f"{'class_id':>8}  {'class_name':<{name_width}}  {'count':>7}  {'ratio':>6}"]
    for entry in classes:
        lines.append(
            f"{entry['class_id']:>8}  {entry['class_name']:<{name_width}}  "
            f"{entry['count']:>7}  {entry['ratio']:>6.3f}"
        )
    return lines


def _ruled_block(lines: list[str]) -> str:
    width = max([76, *(len(line) for line in lines)])
    bar = "=" * width
    rule = "-" * width
    title, *rest = lines
    return "\n".join([bar, title, rule, *rest, bar])


def _fmt_num(value: Optional[float]) -> str:
    if value is None:
        return "-"
    rounded = round(float(value), 1)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def _filter_lines(split: dict[str, Any]) -> list[str]:
    """有过滤计数字段时，先写漏斗和过滤前短边，再写类别表。"""
    if "dropped" not in split:
        return []
    dropped = split["dropped"]
    n_raw = int(split["n_raw"])
    n_kept = int(split["n_kept"])
    ratio = 0.0 if n_raw == 0 else n_kept / n_raw
    lines = [
        (
            f"过滤前 {n_raw}  无效框 {dropped['invalid_wh']}  "
            f"短边<{_fmt_num(split['min_side_px'])} {dropped['short_side']}  "
            f"类别 {dropped['class_excluded']}  留下 {n_kept} ({ratio:.1%})"
        )
    ]
    population = split.get("short_side_before_filter")
    if not population:
        return lines
    percentiles = population["percentiles"]
    lines.append(
        "短边  "
        f"n={population['n']}  "
        + "  ".join(f"{name}={_fmt_num(percentiles[name])}" for name in ("p5", "p10", "p25", "p50", "p75", "p90", "p95"))
    )
    parts = [f"{label} {population['bins'][key]}" for key, label, _lower, _upper in SHORT_SIDE_REPORT_BINS]
    for start in range(0, len(parts), 6):
        prefix = "短边分箱  " if start == 0 else "          "
        lines.append(prefix + "  ".join(parts[start:start + 6]))
    return lines


def format_distribution_report(payload: dict[str, Any]) -> str:
    """训练和验证各一张表。带过滤字段时先写漏斗和过滤前短边，再写筛完并完成类融合之后的类别。"""
    blocks: list[str] = []
    for split in payload["splits"]:
        paths = ", ".join(str(path) for path in split["csv_paths"])
        lines = [f"{split['title']}  {paths}"]
        lines.extend(_overview_lines(split))
        lines.extend(_filter_lines(split))
        lines.extend(_geometry_lines(split))
        lines.extend(_class_table(split["classes"]))
        lines.extend(split.get("warnings") or [])
        blocks.append(_ruled_block(lines))
    return "\n".join(blocks)


def positive_sample_table(
    table: pd.DataFrame, background_id: Optional[int]
) -> pd.DataFrame:
    """去掉背景行。没有类别列或没有背景 id 时返回原表。"""
    if background_id is None or table.empty or "class_id" not in table.columns:
        return table
    ids = table["class_id"].map(_parse_original_class_id)
    return table.loc[ids != int(background_id)].reset_index(drop=True)


def split_overview(
    table: pd.DataFrame,
    background_id: Optional[int],
    class_map: dict[int, str],
) -> dict[str, Any]:
    """统计筛完后一张样本表的行数、图像数和类别不均衡。"""
    n_samples = int(len(table))
    positives = positive_sample_table(table, background_id)
    n_positive = int(len(positives))
    n_background = n_samples - n_positive
    n_images = 0
    if n_samples and "img_path" in table.columns:
        n_images = int(table["img_path"].astype(str).nunique())
    counts = _class_counts(table, class_map)
    present = [count for count in counts.values() if count > 0]
    imbalance = None
    if present and min(counts.values(), default=0) > 0:
        imbalance = float(max(present)) / float(min(present))
    return {
        "n_samples": n_samples,
        "n_positive": n_positive,
        "n_background": n_background,
        "n_images": n_images,
        "samples_per_image": None if n_images == 0 else float(n_samples) / n_images,
        "n_classes_present": len(present),
        "imbalance": imbalance,
    }


def summarize_kept_dataset(dataset: Any, split: str) -> dict[str, Any]:
    """从已经筛完的分类数据集汇总一个划分的分布。不开图像。"""
    table = dataset.sample_path_table
    background_id = getattr(dataset, "background_id", None)
    raw_map = dict(getattr(dataset, "map_class_id_to_class_name", {}) or {})
    class_map = {int(class_id): str(name) for class_id, name in raw_map.items()}
    box_scale = float(getattr(dataset, "box_scale", 1.0))
    has_label = "class_id" in table.columns
    overview = split_overview(table, background_id, class_map)
    classes: list[dict[str, Any]] = []
    mapping = {"consistent": True, "continuous": True, "span": None, "warnings": []}
    suggested_weight: dict[int, Optional[float]] = {}
    if has_label:
        classes, _weights, _ids = class_summary(table, class_map)
        positives = positive_sample_table(table, background_id)
        positive_map = {
            class_id: name
            for class_id, name in class_map.items()
            if background_id is None or class_id != int(background_id)
        }
        positive_classes, _pos_weights, _pos_ids = class_summary(positives, positive_map)
        suggested_weight = {
            int(entry["class_id"]): entry["weight"] for entry in positive_classes
        }
        mapping_map = class_map
        # 背景只加在训练集。验证和测试的映射里即使有 background，也不算缺类。
        if split != "train" and background_id is not None:
            mapping_map = {
                class_id: name
                for class_id, name in class_map.items()
                if class_id != int(background_id)
            }
        mapping = mapping_status(table, mapping_map)
    geometry = None
    if all(column in table.columns for column in _BOX_COLUMNS):
        geometry = geometry_summary(table, box_scale)
    csv_paths = [str(path) for path in (getattr(dataset, "csv_paths", []) or [])]
    return {
        "split": split,
        "title": _SPLIT_TITLES.get(split, split),
        "csv_paths": csv_paths,
        "classes": training_class_rows(classes) if classes else [],
        "class_entries": classes,
        "suggested_weight": suggested_weight,
        "geometry": geometry,
        "warnings": list(mapping.get("warnings") or []),
        "box_scale": box_scale,
        "min_side_px": float(getattr(dataset, "min_side_px", 0.0)),
        **overview,
    }


def class_distribution_frame(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """把各划分的类别计数收成对照表。建议权重只取训练集正样本。"""
    by_split = {record["split"]: record for record in records}
    class_ids = _union_class_ids(records)
    rows: list[dict[str, Any]] = []
    train_weights = (by_split.get("train") or {}).get("suggested_weight") or {}
    for class_id in class_ids:
        row: dict[str, Any] = {
            "class_id": int(class_id),
            "class_name": _class_name_from_records(records, class_id),
        }
        train_ratio = None
        for split in _SPLIT_ORDER:
            record = by_split.get(split)
            if record is None:
                continue
            count, ratio = _class_count_ratio(record, class_id)
            row[f"{split}_count"] = count
            row[f"{split}_ratio"] = round(ratio, 4)
            if split == "train":
                train_ratio = ratio
        if "val_ratio" in row and train_ratio is not None:
            row["val_minus_train"] = round(float(row["val_ratio"]) - train_ratio, 4)
        if "test_ratio" in row and train_ratio is not None:
            row["test_minus_train"] = round(float(row["test_ratio"]) - train_ratio, 4)
        if "train" in by_split:
            weight = train_weights.get(int(class_id))
            row["suggested_weight"] = None if weight is None else round(float(weight), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def split_summary_frame(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """每个划分一行总览。"""
    rows = []
    for record in records:
        imbalance = record.get("imbalance")
        samples_per_image = record.get("samples_per_image")
        rows.append(
            {
                "split": record["split"],
                "n_samples": record["n_samples"],
                "n_positive": record["n_positive"],
                "n_background": record["n_background"],
                "n_images": record["n_images"],
                "samples_per_image": None
                if samples_per_image is None
                else round(float(samples_per_image), 4),
                "n_classes_present": record["n_classes_present"],
                "imbalance": None if imbalance is None else round(float(imbalance), 4),
            }
        )
    return pd.DataFrame(rows)


def geometry_summary_frame(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """每个划分一行框几何摘要。没有几何量时仍保留划分名。"""
    rows = [_geometry_row(record) for record in records]
    return pd.DataFrame(rows)


def render_class_distribution_chart(frame: pd.DataFrame) -> Optional[np.ndarray]:
    """画出各类在已有划分上的占比。类别过多或没有占比列时返回空。

    Args:
        frame: :func:`class_distribution_frame` 返回的表。

    Returns:
        RGB uint8 图。画不出时返回 ``None``。
    """
    ratio_columns = [
        f"{split}_ratio" for split in _SPLIT_ORDER if f"{split}_ratio" in frame.columns
    ]
    if frame.empty or not ratio_columns or len(frame) > MAX_CHART_CLASSES:
        return None
    ensure_agg_backend()
    import matplotlib.pyplot as plt

    labels = [str(name) for name in frame["class_name"]]
    x = np.arange(len(labels))
    width = 0.8 / len(ratio_columns)
    fig, axis = plt.subplots(figsize=(max(6.4, 0.55 * len(labels) + 1.6), 4.8))
    offset = (len(ratio_columns) - 1) / 2.0
    for index, column in enumerate(ratio_columns):
        split = column[: -len("_ratio")]
        axis.bar(
            x + (index - offset) * width,
            frame[column],
            width,
            label=split,
            color=_CHART_COLORS.get(split, "#4C78A8"),
        )
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("ratio")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axis.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return rgb_from_matplotlib_figure(fig)


def _class_counts(table: pd.DataFrame, class_map: dict[int, str]) -> dict[int, int]:
    """按训练 id 计数。映射里有、表里没有的类记 0。"""
    counts = {int(class_id): 0 for class_id in class_map}
    if table.empty or "class_id" not in table.columns:
        return counts
    for value in table["class_id"]:
        class_id = _parse_original_class_id(value)
        if class_id < 0:
            continue
        counts[class_id] = counts.get(class_id, 0) + 1
    return counts


def _union_class_ids(records: Sequence[dict[str, Any]]) -> list[int]:
    """各划分出现过的训练 id，按编号排序。"""
    class_ids: set[int] = set()
    for record in records:
        for entry in record.get("class_entries") or []:
            class_ids.add(int(entry["class_id"]))
    return sorted(class_ids)


def _class_name_from_records(records: Sequence[dict[str, Any]], class_id: int) -> str:
    """优先用训练集类名，否则用先出现的划分。"""
    fallback = str(class_id)
    for record in records:
        for entry in record.get("class_entries") or []:
            if int(entry["class_id"]) == int(class_id):
                name = str(entry["class_name"])
                if record.get("split") == "train":
                    return name
                fallback = name
    return fallback


def _class_count_ratio(record: dict[str, Any], class_id: int) -> tuple[int, float]:
    """取出一个划分里某个类的人数和占比。"""
    for entry in record.get("class_entries") or []:
        if int(entry["class_id"]) == int(class_id):
            return int(entry["count"]), float(entry["ratio"])
    return 0, 0.0


def _geometry_row(record: dict[str, Any]) -> dict[str, Any]:
    """把一个划分的几何摘要收成一行。"""
    row: dict[str, Any] = {
        "split": record["split"],
        "box_scale": record.get("box_scale"),
        "min_side_px": record.get("min_side_px"),
    }
    geometry = record.get("geometry")
    if not geometry:
        return row
    for key in ("p5", "p50", "p95"):
        row[f"short_side_{key}"] = _round_optional(geometry["short_side_px"].get(key))
        row[f"aspect_{key}"] = _round_optional(geometry["aspect"].get(key))
        row[f"area_{key}"] = _round_optional(geometry["area_px"].get(key))
    for bin_key, count in (geometry.get("short_side_bins") or {}).items():
        row[f"short_side_{bin_key}"] = int(count)
    row["clip_ratio"] = _round_optional(geometry.get("clip_ratio"))
    return row


def _round_optional(value: Optional[float]) -> Optional[float]:
    """空值保持为空，其余保留四位小数。"""
    if value is None:
        return None
    return round(float(value), 4)


def _overview_lines(split: dict[str, Any]) -> list[str]:
    """有样本总览字段时写一行规模。"""
    if "n_samples" not in split:
        return []
    imbalance = split.get("imbalance")
    per_image = split.get("samples_per_image")
    return [
        (
            f"样本 {split['n_samples']}  正样本 {split['n_positive']}  "
            f"背景 {split['n_background']}  图像 {split['n_images']}  "
            f"每图 {_fmt_num(per_image)}  类别 {split['n_classes_present']}  "
            f"不均衡 {_fmt_num(imbalance)}"
        )
    ]


def _geometry_lines(split: dict[str, Any]) -> list[str]:
    """有保留框几何时写短边、宽高比、面积和外扩出界比例。"""
    geometry = split.get("geometry")
    if not geometry:
        return []
    short = geometry["short_side_px"]
    aspect = geometry["aspect"]
    area = geometry["area_px"]
    clip_ratio = geometry.get("clip_ratio")
    clip_text = _fmt_num(None if clip_ratio is None else 100.0 * float(clip_ratio))
    lines = [
        (
            f"短边  p5={_fmt_num(short.get('p5'))}  p50={_fmt_num(short.get('p50'))}  "
            f"p95={_fmt_num(short.get('p95'))}  "
            f"宽高比 p50={_fmt_num(aspect.get('p50'))}  "
            f"面积 p50={_fmt_num(area.get('p50'))}  "
            f"外扩出界 {clip_text}%"
        )
    ]
    bins = geometry.get("short_side_bins") or {}
    parts = [f"{label} {bins.get(key, 0)}" for key, label, _lower, _upper in SHORT_SIDE_BINS]
    lines.append("短边分箱  " + "  ".join(parts))
    return lines
