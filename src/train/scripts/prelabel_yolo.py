#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    :   prelabel_yolo.py
@Time    :   2026/12/26
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按样本表用开放词汇检测器预标注，输出一框一行的预测 CSV。

输入 ``--csv`` 是 ``data_management/scripts/export_boxes_to_csv.py`` 导出的 ``<name>.samples.csv``，
一图一行，列为 ``sample_id, path_img, img_w, img_h``，``path_img`` 相对该 CSV 所在目录。
图片由样本表决定，不再扫描目录，也不写 YOLO txt。

输出 ``--out``，列为::

    sample_id, path_img, img_w, img_h, source, class_id, class_name, cx, cy, w, h, confidence

- ``source=pred``：一框一行。``cx cy w h`` 是归一化中心框，``confidence`` 保留检测分数。
  Florence-2 不出分数，``confidence`` 留空。
- ``source=no_boxes``：检测器明确没有检出，框字段留空。
- 推理失败或图片不存在的样本不写进 ``--out``，写到同目录的 ``<out>.failed.csv``。
  回写时这些样本保持原样。

同目录还会写 ``<out>.json``，记录参数和统计。输出已存在时直接报错，不覆盖。
``path_img`` 相对 ``--out`` 所在目录。``img_w``、``img_h`` 取样本表的值。

``--model``（RTX 4060 8GB、CUDA FP16、CelebA 64 张图单类别 ``head`` 实测最快吞吐）：

    yoloworld-s / m / l        yolov8{s,m,l}-worldv2.pt              文本提示  s: ~83 / m: ~67 / l: ~54 张/s (batch 16, 0.4–0.8 GB, 1万张~2–3分)
    yoloe-s / m / l            yoloe-11{s,m,l}-seg.pt                文本提示  s: ~27 / m: ~59 / l: ~56 张/s (batch 16, 0.6–1.2 GB, 1万张~3–6分)
    yoloe-vp-s / m / l         yoloe-11{s,m,l}-seg.pt                视觉提示  s: ~89 / m: ~58 / l: ~38 张/s (batch 16, 0.6–1.2 GB, 1万张~2–4.4分)
    florence2-base / -large    florence-community/Florence-2-*       文本提示  base: ~17 / large: ~7.6 张/s (batch 8, 2.0–4.4 GB, 1万张~10–22分)
    owlv2-base / owlv2-large   google/owlv2-*-ensemble               文本提示  base: ~13 (batch 16, 1.7 GB, ~13分) / large: ~3.8 张/s (batch 4, 1.5 GB, ~44分)
    gdino-tiny / gdino-base    IDEA-Research/grounding-dino-*        文本提示  tiny: ~5.3 / base: ~4.6 张/s (batch 2, ~2.6 GB, 1万张~32–37分)

YOLOE 只用框，不用掩码。CUDA 下所有模型默认启用 FP16 推理以追求速度。
``gdino-*`` 在 8GB 显卡上建议 ``--batch 2``（batch 8 会超显存换页导致掉速）。

视觉提示（``yoloe-vp-*``）需要 ``--refer-csv``：参考框表，可直接用 ``export_boxes_to_csv.py``
导出的主表 ``<name>.csv``。要有 ``path_img, cx, cy, w, h`` 和 ``--refer-class-column``（默认 ``label``）
这几列，``path_img`` 相对该表所在目录，``cx cy w h`` 是归一化中心框。类别列的值按 ``--classes``
对应类别号，不在 ``--classes`` 里的行跳过；``--classes`` 里每个类别至少要有一个参考框。
多张参考图的视觉嵌入按类别取平均，再拿去检测样本表里的全部图片。

``--imgsz``、``--iou`` 只用于 YOLO 系（yoloworld、yoloe、yoloe-vp）。
``--batch`` 所有模型都用，每次只把一组图送进模型。
transformers 系（gdino、owlv2、florence2）在 CUDA 上用 FP16，输入用模型自带分辨率，忽略 ``--imgsz``，
重合框用 ``--dedupe-cover`` 去掉。OWLv2 的分数普遍偏低，``--conf`` 可从 0.1 试起。
Florence-2 用贪心解码（``num_beams=1``），每个类别单独生成一次，类别越多越慢，``--conf`` 不生效。
transformers 系需要已安装的 ``transformers``，本脚本不安装依赖。

示例::

    uv run python scripts/prelabel_yolo.py \\
        --csv datasets/head/v302/BBM08S_head__train.samples.csv \\
        --out datasets/head/v302/prelabel_owlv2-base.csv \\
        --model owlv2-base \\
        --classes head \\
        --conf 0.1

    uv run python scripts/prelabel_yolo.py \\
        --csv datasets/head/v302/BBM08S_head__train.samples.csv \\
        --out datasets/head/v302/prelabel_yoloe-vp-s.csv \\
        --model yoloe-vp-s \\
        --classes head \\
        --refer-csv datasets/head/v302/BBM08S_head__refer__head.csv

检索记录

2026-12-26，CelebA test。样本表 ``tmp/celeba/test/public_data__celeba_test__head.samples.csv``，
19809 张图，真值 ``head`` 框 19808 个，1 张图没有框。文本提示都是 ``head``。
``yoloe-vp-l`` 用 ``tmp/celeba/test/public_data__refer__head.csv`` 的 4 张 LFWA 参考图、4 个框。
写回按 IoU 0.5 和 FiftyOne 当前真值匹配。召回 = TP / 19808，精确率 = TP / 预测框。

    模型              阈值    预测框   空框图   TP     FN     FP    召回    精确率
    yoloworld-l       0.25   8        19801   4      19804  4     0.02%   50.0%
    yoloe-l           0.25   120      19692   65     19743  55    0.33%   54.2%
    yoloe-vp-l        0.2    12620    9374    7201   12607  5419  36.4%   57.1%
    florence2-large   无分数  19810    1       13248  6560   6562  66.9%   66.9%
    gdino-base        0.25   23415    17      14337  5471   9078  72.4%   61.2%
    owlv2-large       0.1    21442    1321    14320  5488   7122  72.3%   66.8%

不适合这次 ``head`` 检测的模型：

- ``yoloworld-l``、``yoloe-l``：文本 ``head`` 在 CelebA 上分数低于 0.25。前 32 张图上，
  ``yoloworld-l`` 的 ``head`` 最高分 0.088，``face`` 最高分 0.033，``human face`` 最高分 0.225，
  都没有过 0.25。``yoloe-l`` 的 ``head`` 最高分 0.127。``person`` 最高分 0.97，32 张都检出，
  但框的是人，不是头。FP16 和 FP32 结果相同。
- ``yoloe-vp-l``：视觉提示能检出一部分头，召回 36.4%，9374 张图没有框，不能单独用来标 ``head``。

``florence2-large``、``gdino-base``、``owlv2-large`` 能检出大部分头，召回约 67% 到 72%。
漏检和误检仍有几千个，后续按预测字段里的 ``eval_fn`` 和 ``eval_fp_*`` 复核。

"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 1
DEFAULT_DEDUPE_COVER = 0.8
DEFAULT_REFER_CLASS_COLUMN = "label"
FORMAT_VERSION = 1
FLORENCE_TASK = "<OPEN_VOCABULARY_DETECTION>"
FLORENCE_MAX_NEW_TOKENS = 1024
FLORENCE_NUM_BEAMS = 1
ULTRALYTICS_FAMILIES = frozenset({"yoloworld", "yoloe", "yoloe_vp"})
TRANSFORMERS_FAMILIES = frozenset({"gdino", "owlv2", "florence2"})
INPUT_COLUMNS = ("sample_id", "path_img", "img_w", "img_h")
REFER_COLUMNS = ("path_img", "cx", "cy", "w", "h")
BOX_COLUMNS = ("class_id", "class_name", "cx", "cy", "w", "h", "confidence")
OUTPUT_COLUMNS = ("sample_id", "path_img", "img_w", "img_h", "source", *BOX_COLUMNS)
FAILED_COLUMNS = ("sample_id", "path_img", "reason")
# 归一化中心框加置信度：class_id, cx, cy, w, h, confidence。没有分数的模型 confidence 为 None。
Det = tuple[int, float, float, float, float, float | None]
# 检测器原始输出，坐标为像素 xyxy：class_id, x1, y1, x2, y2, confidence
RawDet = tuple[int, float, float, float, float, float | None]
# 参考框，归一化中心框：class_id, cx, cy, w, h
ReferBox = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class ModelSpec:
    """一个可选检测器：家族名和权重名。"""

    family: str
    weights: str


MODELS: dict[str, ModelSpec] = {
    "yoloworld-s": ModelSpec("yoloworld", "yolov8s-worldv2.pt"),
    "yoloworld-m": ModelSpec("yoloworld", "yolov8m-worldv2.pt"),
    "yoloworld-l": ModelSpec("yoloworld", "yolov8l-worldv2.pt"),
    "yoloe-s": ModelSpec("yoloe", "yoloe-11s-seg.pt"),
    "yoloe-m": ModelSpec("yoloe", "yoloe-11m-seg.pt"),
    "yoloe-l": ModelSpec("yoloe", "yoloe-11l-seg.pt"),
    "yoloe-vp-s": ModelSpec("yoloe_vp", "yoloe-11s-seg.pt"),
    "yoloe-vp-m": ModelSpec("yoloe_vp", "yoloe-11m-seg.pt"),
    "yoloe-vp-l": ModelSpec("yoloe_vp", "yoloe-11l-seg.pt"),
    "gdino-tiny": ModelSpec("gdino", "IDEA-Research/grounding-dino-tiny"),
    "gdino-base": ModelSpec("gdino", "IDEA-Research/grounding-dino-base"),
    "owlv2-base": ModelSpec("owlv2", "google/owlv2-base-patch16-ensemble"),
    "owlv2-large": ModelSpec("owlv2", "google/owlv2-large-patch14-ensemble"),
    "florence2-base": ModelSpec("florence2", "florence-community/Florence-2-base"),
    "florence2-large": ModelSpec("florence2", "florence-community/Florence-2-large"),
}


@dataclass(frozen=True)
class Sample:
    """样本表里的一行。``path`` 按样本表所在目录转成绝对路径，不解析符号链接。"""

    sample_id: str
    path_img: str
    path: Path
    img_w: int
    img_h: int


@dataclass
class PrelabelStats:
    """一次预标注的计数。"""

    samples: int = 0
    boxes: int = 0
    empty: int = 0
    failed: int = 0


def comma_names(value: str) -> list[str]:
    """解析逗号分隔的类别名。中英文逗号都可以，名字不能空、不能重复。"""
    names = [part.strip() for part in value.replace("，", ",").split(",") if part.strip()]
    if not names:
        raise argparse.ArgumentTypeError("provide at least one class name")
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("class names must be unique")
    return names


def unit_interval(value: str) -> float:
    """解析 ``[0, 1]`` 里的小数。"""
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return number


def positive_int(value: str) -> int:
    """解析正整数。"""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    """解析非负整数。"""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path, help="export_boxes_to_csv.py 导出的 <name>.samples.csv。")
    parser.add_argument("--out", required=True, type=Path, help="预测框 CSV 输出路径。")
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--classes", required=True, type=comma_names)
    parser.add_argument("--conf", default=DEFAULT_CONF, type=unit_interval)
    parser.add_argument("--iou", default=DEFAULT_IOU, type=unit_interval)
    parser.add_argument("--imgsz", default=DEFAULT_IMGSZ, type=positive_int)
    parser.add_argument("--batch", default=DEFAULT_BATCH, type=positive_int)
    parser.add_argument("--min-side-px", default=0, type=nonnegative_int)
    parser.add_argument(
        "--dedupe-cover",
        default=DEFAULT_DEDUPE_COVER,
        type=unit_interval,
        help="仅 transformers 系。同一类别里，小框有这么多面积落在另一个框内就删掉分低的那个。0 表示不去重。",
    )
    parser.add_argument(
        "--refer-csv",
        type=Path,
        help="仅 yoloe-vp-*。视觉提示的参考框表，可用 export_boxes_to_csv.py 导出的 <name>.csv。",
    )
    parser.add_argument(
        "--refer-class-column",
        default=DEFAULT_REFER_CLASS_COLUMN,
        help="参考框表里与 --classes 对应的列，例如 label 或 label_tag。",
    )
    parser.add_argument("--device", default="", help="交给 Ultralytics 或 PyTorch 的设备，例如 0 或 cpu。空则自动。")
    return parser.parse_args(argv)


def read_csv_rows(csv_path: Path, required: Iterable[str], what: str) -> list[dict[str, str]]:
    """读一张 CSV 的全部行，并检查必需列。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 缺列。
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"缺少{what}：{csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{what}缺少列：{missing}")
        return list(reader)


def read_samples(csv_path: Path) -> list[Sample]:
    """读样本表。``sample_id`` 必须唯一，``path_img`` 相对 CSV 所在目录解析。

    Args:
        csv_path: ``<name>.samples.csv`` 的路径。

    Returns:
        按表内顺序排列的样本。

    Raises:
        FileNotFoundError: 样本表不存在。
        ValueError: 缺列、sample_id 为空或重复、没有任何行。
    """
    rows = read_csv_rows(csv_path, INPUT_COLUMNS, "样本表")
    if not rows:
        raise ValueError(f"样本表没有行：{csv_path}")
    samples: list[Sample] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = row["sample_id"].strip()
        if not sample_id:
            raise ValueError("sample_id 不能为空")
        if sample_id in seen:
            raise ValueError(f"重复 sample_id：{sample_id}")
        seen.add(sample_id)
        path_img = row["path_img"].strip()
        samples.append(Sample(
            sample_id=sample_id,
            path_img=path_img,
            path=Path(os.path.abspath(csv_path.parent / path_img)),
            img_w=int(row["img_w"]),
            img_h=int(row["img_h"]),
        ))
    return samples


def read_refer_boxes(csv_path: Path, classes: list[str], class_column: str) -> dict[Path, list[ReferBox]]:
    """读视觉提示的参考框表，按参考图分组。

    Args:
        csv_path: 参考框表路径。
        classes: ``--classes``，类别列的值按它对应类别号。
        class_column: 与 ``--classes`` 对应的列名。

    Returns:
        参考图绝对路径到参考框列表的映射，按表内首次出现的顺序。

    Raises:
        FileNotFoundError: 参考框表或参考图不存在。
        ValueError: 缺列，或 ``--classes`` 里有类别没有参考框。
    """
    rows = read_csv_rows(csv_path, (*REFER_COLUMNS, class_column), "参考框表")
    class_ids = {name: index for index, name in enumerate(classes)}
    refer: dict[Path, list[ReferBox]] = defaultdict(list)
    skipped = 0
    for row in rows:
        class_id = class_ids.get(row[class_column].strip())
        if class_id is None:
            skipped += 1
            continue
        path = (csv_path.parent / row["path_img"].strip()).resolve()
        refer[path].append((class_id, *(float(row[key]) for key in ("cx", "cy", "w", "h"))))
    if skipped:
        logger.info("参考框表里 %s 行的类别不在 --classes 中，已跳过", skipped)
    covered = {box[0] for boxes in refer.values() for box in boxes}
    lacking = [name for name, index in class_ids.items() if index not in covered]
    if lacking:
        raise ValueError(f"这些类别没有参考框：{lacking}")
    absent = [str(path) for path in refer if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"参考图不存在：{', '.join(absent[:5])}")
    return dict(refer)


def output_paths(out: Path) -> tuple[Path, Path, Path]:
    """返回预测 CSV、失败 CSV 和 JSON 的路径。``.csv`` 后缀会被去掉再拼接。"""
    stem = out.stem if out.suffix.lower() == ".csv" else out.name
    return out, out.with_name(f"{stem}.failed.csv"), out.with_name(f"{stem}.json")


def ensure_outputs_free(paths: Iterable[Path]) -> None:
    """输出文件都不能已存在，避免覆盖上一次的结果。

    Raises:
        FileExistsError: 有任一输出已存在。
    """
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"输出已存在，换 --out 或先删除：{', '.join(existing)}")


def chunks(items: list, size: int) -> Iterator[list]:
    """按 ``size`` 切分。最后一组可能不满。"""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def warn_size(sample: Sample, width: int, height: int) -> None:
    """图片实际尺寸和样本表不一致时提醒。归一化按实际尺寸算，输出的 img_w、img_h 仍是样本表的值。"""
    if (width, height) != (sample.img_w, sample.img_h):
        logger.warning(
            "尺寸与样本表不一致 %s：表 %sx%s，实际 %sx%s",
            sample.path_img, sample.img_w, sample.img_h, width, height,
        )


def normalize_name(value: str) -> str:
    """小写并去掉句点，用来对齐检测器返回的类别文本。"""
    return " ".join(value.lower().replace(".", " ").split())


def grounding_prompt(classes: list[str]) -> str:
    """Grounding DINO 的文本提示，类别之间用 `` . `` 隔开。"""
    return " . ".join(normalize_name(name) for name in classes) + " ."


def match_class_id(label: str, classes: list[str]) -> int | None:
    """把检测器返回的文本对齐到 ``--classes`` 的下标。对不上则丢掉。"""
    key = normalize_name(label)
    if not key:
        return None
    for index, name in enumerate(classes):
        if normalize_name(name) == key:
            return index
    return None


def class_id_from_detection_label(label: object, classes: list[str]) -> int | None:
    """整数下标或类别文本都收。越界和下标文本按类别表判断。"""
    if isinstance(label, bool):
        return None
    if isinstance(label, int):
        return label if 0 <= label < len(classes) else None
    text = str(label).strip()
    if text.isdigit():
        index = int(text)
        return index if 0 <= index < len(classes) else None
    return match_class_id(text, classes)


def clip_xyxy(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int,
) -> tuple[float, float, float, float] | None:
    """把像素框裁进图内。裁完没有面积则返回 None。"""
    x1 = min(max(x1, 0.0), float(img_w))
    y1 = min(max(y1, 0.0), float(img_h))
    x2 = min(max(x2, 0.0), float(img_w))
    y2 = min(max(y2, 0.0), float(img_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def box_area(det: Det) -> float:
    """归一化框的面积。"""
    return det[3] * det[4]


def intersection_over_smaller(a: Det, b: Det) -> float:
    """交集面积除以较小框的面积。一个框套住另一个时接近 1，交并比仍然可以不高。"""
    if a[0] != b[0]:
        return 0.0
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2.0, a[2] - a[4] / 2.0, a[1] + a[3] / 2.0, a[2] + a[4] / 2.0
    bx1, by1, bx2, by2 = b[1] - b[3] / 2.0, b[2] - b[4] / 2.0, b[1] + b[3] / 2.0, b[2] + b[4] / 2.0
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0.0 or height <= 0.0:
        return 0.0
    smaller = min(box_area(a), box_area(b))
    if smaller <= 0.0:
        return 0.0
    return width * height / smaller


def overlap_rank(det: Det) -> tuple[bool, float, float]:
    """去重时的保留优先级：有分数的按分数，没有分数的按面积。"""
    score = det[5]
    return score is not None, score or 0.0, box_area(det)


def suppress_overlapping(dets: list[Det], min_cover: float) -> list[Det]:
    """去掉同一类别里基本重合的框。

    小框有 ``min_cover`` 面积落在已保留的框里，就视为同一个目标，删掉优先级低的那个。
    ``min_cover`` 为 0 时原样返回。
    """
    if min_cover <= 0.0 or len(dets) < 2:
        return list(dets)
    kept: list[Det] = []
    for det in sorted(dets, key=overlap_rank, reverse=True):
        if any(intersection_over_smaller(det, other) >= min_cover for other in kept):
            continue
        kept.append(det)
    return kept


def finalize_dets(
    raw: Iterable[RawDet],
    img_w: int,
    img_h: int,
    n_classes: int,
    min_side_px: float,
    dedupe_cover: float,
) -> list[Det]:
    """像素 xyxy 收成归一化中心框。

    丢掉类别越界、裁完没有面积和短边过小的框，再按同类重合去重。
    """
    dets: list[Det] = []
    for class_id, x1, y1, x2, y2, score in raw:
        if not 0 <= class_id < n_classes:
            continue
        clipped = clip_xyxy(x1, y1, x2, y2, img_w, img_h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        if min_side_px > 0 and min(x2 - x1, y2 - y1) < min_side_px:
            continue
        dets.append((
            class_id,
            (x1 + x2) / 2.0 / img_w,
            (y1 + y2) / 2.0 / img_h,
            (x2 - x1) / img_w,
            (y2 - y1) / img_h,
            score,
        ))
    return suppress_overlapping(dets, dedupe_cover)


def load_ultralytics(spec: ModelSpec, classes: list[str]):
    """加载 YOLO-World 或 YOLOE，并用文本设成这次的类别表。"""
    if spec.family == "yoloworld":
        from ultralytics import YOLOWorld

        model = YOLOWorld(spec.weights)
    elif spec.family == "yoloe":
        from ultralytics import YOLOE

        model = YOLOE(spec.weights)
    else:
        raise ValueError(f"不是文本提示的 Ultralytics 模型：{spec.family}")
    model.set_classes(list(classes))
    # 文本特征已经写进 txt_feats。CLIP 若留在模块里，predict 会把它一起搬上显卡。
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "clip_model", None) is not None:
        inner.clip_model = None
    return model


def refer_image_vpe(model, path: Path, boxes: list[ReferBox], device: str):
    """一张参考图的视觉提示嵌入，形状 ``(类别数, D)``，行按图中类别号从小到大排列。"""
    import numpy as np
    from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
    from ultralytics.utils.patches import imread

    # 用 Ultralytics 自己的读图，提示框和送进模型的图按同一尺寸换算。
    image = imread(str(path))
    if image is None:
        raise ValueError(f"参考图读不出来：{path}")
    height, width = image.shape[:2]
    bboxes = np.array(
        [
            [(cx - w / 2.0) * width, (cy - h / 2.0) * height, (cx + w / 2.0) * width, (cy + h / 2.0) * height]
            for _, cx, cy, w, h in boxes
        ],
        dtype=np.float32,
    )
    cls = np.array([box[0] for box in boxes])
    predictor_cls = YOLOEVPSegPredictor if model.task == "segment" else YOLOEVPDetectPredictor
    predictor = predictor_cls(
        overrides={
            "task": model.task,
            "mode": "predict",
            "save": False,
            "verbose": False,
            "batch": 1,
            "device": device or None,
            "half": False,
        },
        _callbacks=model.callbacks,
    )
    model.model.model[-1].nc = len(set(cls.tolist()))
    predictor.set_prompts({"bboxes": bboxes, "cls": cls})
    predictor.setup_model(model=model.model)
    return predictor.get_vpe(image)[0]


def load_yoloe_vp(spec: ModelSpec, classes: list[str], refer: dict[Path, list[ReferBox]], device: str):
    """加载 YOLOE，用参考框的视觉嵌入设成这次的类别表。多张参考图按类别取平均后归一化。"""
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLOE

    model = YOLOE(spec.weights)
    total = None
    for path, boxes in refer.items():
        vpe = refer_image_vpe(model, path, boxes, device)
        if total is None:
            total = torch.zeros(len(classes), vpe.shape[-1], device=vpe.device, dtype=torch.float32)
        for row, class_id in zip(vpe, sorted({box[0] for box in boxes})):
            total[class_id] += row.float()
    if total is None:
        raise ValueError("视觉提示没有参考框")
    model.set_classes(list(classes), F.normalize(total, dim=-1, p=2).unsqueeze(0))
    logger.info("视觉提示：参考图 %s 张，参考框 %s 个", len(refer), sum(len(boxes) for boxes in refer.values()))
    return model


def dets_from_ultralytics(result: object, n_classes: int, min_side_px: float) -> list[Det]:
    """从 Ultralytics 的一张结果里取检测框，并转成归一化中心框。"""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    img_h, img_w = result.orig_shape
    raw: list[RawDet] = [
        (int(cls), *(float(value) for value in xyxy), float(score))
        for cls, xyxy, score in zip(boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist())
    ]
    return finalize_dets(raw, int(img_w), int(img_h), n_classes, min_side_px, dedupe_cover=0.0)


def ultralytics_kwargs(
    paths: list[str], conf: float, iou: float, imgsz: int, batch: int, device: str, half: bool = False,
) -> dict:
    """Ultralytics predict 参数。路径列表只有一组，内存里同时只有这一组图。"""
    kwargs = {
        "source": paths,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "batch": batch,
        "half": half,
        "workers": 0,
        "stream": False,
        "verbose": False,
        "save": False,
    }
    if device:
        kwargs["device"] = device
    return kwargs


def predict_ultralytics(
    model,
    samples: list[Sample],
    n_classes: int,
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    min_side_px: float,
) -> tuple[dict[str, list[Det]], dict[str, str]]:
    """用已设好类别的 Ultralytics 模型推理，每次送入一组图。

    Returns:
        ``(predicted, failed)``：predicted 是 sample_id 到检测框，failed 是 sample_id 到失败原因。
    """
    use_half = torch_device(device).startswith("cuda")
    predicted: dict[str, list[Det]] = {}
    failed: dict[str, str] = {}
    for index, group in enumerate(chunks(samples, batch), start=1):
        try:
            paths = [str(sample.path) for sample in group]
            results = model.predict(**ultralytics_kwargs(paths, conf, iou, imgsz, batch, device, half=use_half))
        except Exception as exc:
            logger.exception("这一组推理失败，共 %s 张，首张：%s", len(group), group[0].path)
            failed.update({sample.sample_id: f"推理失败：{exc}" for sample in group})
            continue
        by_path = {sample.path.resolve(): sample for sample in group}
        for result in results:
            sample = by_path.get(Path(result.path).resolve())
            if sample is None:
                logger.warning("预测结果找不到样本：%s", result.path)
                continue
            warn_size(sample, int(result.orig_shape[1]), int(result.orig_shape[0]))
            predicted[sample.sample_id] = dets_from_ultralytics(result, n_classes, min_side_px)
        for sample in group:
            if sample.sample_id not in predicted:
                failed[sample.sample_id] = "模型无输出"
        if index % 50 == 0:
            logger.info("已处理 %s 组", index)
    return predicted, failed


def torch_device(device: str) -> str:
    """把 ``--device`` 转成 PyTorch 设备名。空字符串按是否有 CUDA 选择。"""
    import torch

    if not device:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    return device


def load_transformers_model(spec: ModelSpec, device: str):
    """加载 gdino、OWLv2 或 Florence-2。CUDA 上用 FP16。没装 transformers 时直接说明要装什么。"""
    try:
        from transformers import AutoProcessor

        if spec.family == "florence2":
            from transformers import Florence2ForConditionalGeneration as model_cls
        else:
            from transformers import AutoModelForZeroShotObjectDetection as model_cls
    except ImportError as exc:
        raise SystemExit(
            f"{spec.family} 需要支持它的 transformers。在 src/train 下执行：uv add transformers"
        ) from exc
    import torch

    processor = AutoProcessor.from_pretrained(spec.weights)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = model_cls.from_pretrained(spec.weights)
    model.to(device=device, dtype=dtype)
    model.eval()
    return processor, model


def load_rgbs(samples: list[Sample]) -> list:
    """按顺序读成 RGB 的 PIL 图。"""
    from PIL import Image

    rgbs = []
    for sample in samples:
        with Image.open(sample.path) as image:
            rgbs.append(image.convert("RGB"))
    return rgbs


def move_inputs(inputs: dict, device: str, dtype: object) -> dict:
    """浮点张量按模型 dtype 上设备，其余张量只搬设备。"""
    import torch

    moved: dict = {}
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            moved[key] = value
            continue
        if value.is_floating_point():
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device)
    return moved


def postprocess_grounded(
    processor,
    outputs,
    input_ids,
    image_sizes: list[tuple[int, int]],
    conf: float,
    text_labels: list[list[str]] | None = None,
) -> list:
    """兼容不同 transformers 版本的后处理参数名。一张图一个结果，顺序与批次一致。"""
    signature = inspect.signature(processor.post_process_grounded_object_detection)
    kwargs: dict = {}
    if "input_ids" in signature.parameters:
        kwargs["input_ids"] = input_ids
    if "threshold" in signature.parameters:
        kwargs["threshold"] = conf
    elif "box_threshold" in signature.parameters:
        kwargs["box_threshold"] = conf
    if "text_threshold" in signature.parameters:
        kwargs["text_threshold"] = conf
    if "target_sizes" in signature.parameters:
        kwargs["target_sizes"] = image_sizes
    if text_labels is not None and "text_labels" in signature.parameters:
        kwargs["text_labels"] = text_labels
    return list(processor.post_process_grounded_object_detection(outputs, **kwargs))


def detection_labels(result: dict) -> list:
    """取出类别文本。新版字段是 ``text_labels``。"""
    if result.get("text_labels") is not None:
        return list(result["text_labels"])
    return list(result.get("labels") or [])


def dets_from_grounded(
    result: dict,
    classes: list[str],
    img_w: int,
    img_h: int,
    min_side_px: float,
    dedupe_cover: float,
    image_path: Path,
) -> list[Det]:
    """把一张图的 gdino 或 OWLv2 结果收成归一化中心框，并去掉基本重合的框。"""
    labels = detection_labels(result)
    raw_scores = result["scores"].tolist() if result.get("scores") is not None else []
    raw: list[RawDet] = []
    for index, (box, label) in enumerate(zip(result["boxes"].tolist(), labels)):
        class_id = class_id_from_detection_label(label, classes)
        if class_id is None:
            logger.warning("忽略无法对应的类别 %r：%s", label, image_path)
            continue
        score = float(raw_scores[index]) if index < len(raw_scores) else 0.0
        raw.append((class_id, *(float(value) for value in box), score))
    return finalize_dets(raw, img_w, img_h, len(classes), min_side_px, dedupe_cover)


def predict_grounded_chunk(
    samples: list[Sample],
    processor,
    model,
    family: str,
    classes: list[str],
    prompt: str,
    conf: float,
    min_side_px: float,
    device: str,
    dedupe_cover: float,
) -> dict[str, list[Det]]:
    """对一组图跑 gdino 或 OWLv2。返回 sample_id 到检测框。

    gdino 吃一整句提示；OWLv2 每张图吃一组类别名，返回的下标就是类别号。
    """
    import torch

    rgbs = load_rgbs(samples)
    sizes = [(rgb.height, rgb.width) for rgb in rgbs]
    if family == "owlv2":
        text: list = [list(classes) for _ in rgbs]
        text_labels = [list(classes) for _ in rgbs]
    else:
        text, text_labels = [prompt] * len(rgbs), None
    inputs = processor(images=rgbs, text=text, return_tensors="pt")
    inputs = move_inputs(inputs, device, next(model.parameters()).dtype)
    with torch.inference_mode():
        outputs = model(**inputs)
    results = postprocess_grounded(processor, outputs, inputs.get("input_ids"), sizes, conf, text_labels)
    if len(results) != len(samples):
        raise RuntimeError(f"{family} 返回 {len(results)} 条结果，这一组有 {len(samples)} 张图")
    predicted: dict[str, list[Det]] = {}
    for sample, rgb, result in zip(samples, rgbs, results):
        warn_size(sample, rgb.width, rgb.height)
        predicted[sample.sample_id] = dets_from_grounded(
            result, classes, rgb.width, rgb.height, min_side_px, dedupe_cover, sample.path,
        )
    return predicted


def predict_florence2_chunk(
    samples: list[Sample],
    processor,
    model,
    classes: list[str],
    min_side_px: float,
    device: str,
    dedupe_cover: float,
) -> dict[str, list[Det]]:
    """对一组图跑 Florence-2 开放词汇检测。每个类别单独生成一次，框没有分数。"""
    import torch

    rgbs = load_rgbs(samples)
    dtype = next(model.parameters()).dtype
    raws: list[list[RawDet]] = [[] for _ in samples]
    for class_id, name in enumerate(classes):
        inputs = processor(text=[f"{FLORENCE_TASK}{name}"] * len(rgbs), images=rgbs, return_tensors="pt")
        inputs = move_inputs(inputs, device, dtype)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=FLORENCE_MAX_NEW_TOKENS, num_beams=FLORENCE_NUM_BEAMS, do_sample=False,
            )
        texts = processor.batch_decode(generated, skip_special_tokens=False)
        for raw, rgb, text in zip(raws, rgbs, texts):
            parsed = processor.post_process_generation(text=text, task=FLORENCE_TASK, image_size=(rgb.width, rgb.height))
            for box in parsed[FLORENCE_TASK].get("bboxes", []):
                raw.append((class_id, *(float(value) for value in box), None))
    predicted: dict[str, list[Det]] = {}
    for sample, rgb, raw in zip(samples, rgbs, raws):
        warn_size(sample, rgb.width, rgb.height)
        predicted[sample.sample_id] = finalize_dets(
            raw, rgb.width, rgb.height, len(classes), min_side_px, dedupe_cover,
        )
    return predicted


def run_in_groups(
    run: Callable[[list[Sample]], dict[str, list[Det]]],
    samples: list[Sample],
    batch: int,
    device_name: str,
) -> tuple[dict[str, list[Det]], dict[str, str]]:
    """按组调用 ``run``。一组失败就改成逐张；单张失败的样本记下原因。

    Returns:
        ``(predicted, failed)``：predicted 是 sample_id 到检测框，failed 是 sample_id 到失败原因。
    """
    import torch

    predicted: dict[str, list[Det]] = {}
    failed: dict[str, str] = {}
    done = 0
    for group in chunks(samples, batch):
        try:
            predicted.update(run(group))
        except Exception as exc:
            if device_name.startswith("cuda"):
                torch.cuda.empty_cache()
            if len(group) == 1:
                logger.exception("标注失败：%s", group[0].path)
                failed[group[0].sample_id] = f"推理失败：{exc}"
            else:
                logger.exception("这一组失败，改为逐张：%s", ", ".join(sample.path.name for sample in group))
                for sample in group:
                    try:
                        predicted.update(run([sample]))
                    except Exception as single_exc:
                        logger.exception("标注失败：%s", sample.path)
                        failed[sample.sample_id] = f"推理失败：{single_exc}"
        done += len(group)
        if done == len(samples) or done // 200 > (done - len(group)) // 200:
            logger.info("已处理 %s/%s", done, len(samples))
    return predicted, failed


def predict_transformers(
    spec: ModelSpec,
    samples: list[Sample],
    classes: list[str],
    conf: float,
    device: str,
    min_side_px: float,
    dedupe_cover: float,
    batch: int,
) -> tuple[dict[str, list[Det]], dict[str, str]]:
    """加载 transformers 系模型，按组推理。"""
    device_name = torch_device(device)
    processor, model = load_transformers_model(spec, device_name)
    dtype_name = str(next(model.parameters()).dtype).removeprefix("torch.")
    logger.info(
        "%s 设备 %s，%s，batch %s，重合覆盖 %.2f", spec.family, device_name, dtype_name, batch, dedupe_cover,
    )
    common = {
        "processor": processor,
        "model": model,
        "classes": classes,
        "min_side_px": min_side_px,
        "device": device_name,
        "dedupe_cover": dedupe_cover,
    }
    if spec.family == "florence2":
        run = partial(predict_florence2_chunk, **common)
    else:
        prompt = grounding_prompt(classes)
        if spec.family == "gdino":
            logger.info("gdino 提示 %r", prompt)
        run = partial(predict_grounded_chunk, family=spec.family, prompt=prompt, conf=conf, **common)
    return run_in_groups(run, samples, batch, device_name)


def predict(
    spec: ModelSpec,
    samples: list[Sample],
    classes: list[str],
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    min_side_px: float,
    dedupe_cover: float,
    refer: dict[Path, list[ReferBox]] | None = None,
) -> tuple[dict[str, list[Det]], dict[str, str]]:
    """按模型家族分发。"""
    if spec.family in ULTRALYTICS_FAMILIES:
        logger.info("imgsz %s，iou %s，batch %s", imgsz, iou, batch)
        if batch > 1 or imgsz > 640:
            logger.warning("batch %s、imgsz %s 显存占用大。预标注默认是 batch 1、imgsz 640。", batch, imgsz)
        if spec.family == "yoloe_vp":
            model = load_yoloe_vp(spec, classes, refer or {}, device)
        else:
            model = load_ultralytics(spec, classes)
        return predict_ultralytics(model, samples, len(classes), conf, iou, imgsz, batch, device, min_side_px)
    if spec.family in TRANSFORMERS_FAMILIES:
        if imgsz != DEFAULT_IMGSZ:
            logger.warning("%s 使用模型自带分辨率，忽略 --imgsz %s", spec.family, imgsz)
        if iou != DEFAULT_IOU:
            logger.warning("%s 的重合框用 --dedupe-cover，不用 --iou %s", spec.family, iou)
        if spec.family == "florence2" and conf != DEFAULT_CONF:
            logger.warning("Florence-2 没有分数，忽略 --conf %s", conf)
        return predict_transformers(spec, samples, classes, conf, device, min_side_px, dedupe_cover, batch)
    raise ValueError(f"未知模型家族：{spec.family}")


def format_number(value: float) -> str:
    """归一化坐标或分数写成 6 位小数。"""
    return f"{value:.6f}"


def relative_path(path: Path, out_dir: Path) -> str:
    """相对输出 CSV 所在目录的路径，使用正斜杠。"""
    return Path(os.path.relpath(str(path), str(out_dir))).as_posix()


def output_rows(sample: Sample, dets: list[Det], classes: list[str], out_dir: Path) -> list[dict[str, object]]:
    """一张图的输出行。没有检出时只写一行 ``no_boxes``。"""
    base = {
        "sample_id": sample.sample_id,
        "path_img": relative_path(sample.path, out_dir),
        "img_w": sample.img_w,
        "img_h": sample.img_h,
    }
    if not dets:
        return [{**base, "source": "no_boxes", **dict.fromkeys(BOX_COLUMNS, "")}]
    return [
        {
            **base,
            "source": "pred",
            "class_id": class_id,
            "class_name": classes[class_id],
            "cx": format_number(cx),
            "cy": format_number(cy),
            "w": format_number(width),
            "h": format_number(height),
            "confidence": "" if score is None else format_number(score),
        }
        for class_id, cx, cy, width, height, score in dets
    ]


def build_rows(
    samples: list[Sample],
    predicted: dict[str, list[Det]],
    failed: dict[str, str],
    classes: list[str],
    out_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, str]], PrelabelStats]:
    """按样本表顺序整理输出行、失败行和计数。既无结果也无原因的样本记为模型无输出。"""
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    stats = PrelabelStats(samples=len(samples))
    for sample in samples:
        if sample.sample_id in failed or sample.sample_id not in predicted:
            reason = failed.get(sample.sample_id, "模型无输出")
            failures.append({
                "sample_id": sample.sample_id,
                "path_img": relative_path(sample.path, out_dir),
                "reason": reason,
            })
            continue
        dets = predicted[sample.sample_id]
        rows.extend(output_rows(sample, dets, classes, out_dir))
        stats.boxes += len(dets)
        if not dets:
            stats.empty += 1
    stats.failed = len(failures)
    return rows, failures, stats


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """写 CSV，用独占模式打开，文件已存在时报错。"""
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(json_path: Path, settings: dict, stats: PrelabelStats) -> None:
    """写参数和统计。用独占模式打开，文件已存在时报错。"""
    summary = {
        "format_version": FORMAT_VERSION,
        **settings,
        "samples": stats.samples,
        "boxes": stats.boxes,
        "empty": stats.empty,
        "failed": stats.failed,
    }
    with json_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def load_refer(
    spec: ModelSpec, refer_csv: Path | None, classes: list[str], class_column: str,
) -> dict[Path, list[ReferBox]]:
    """视觉提示模型读参考框表；其他模型忽略 ``--refer-csv``。

    Raises:
        ValueError: 视觉提示模型没有给 ``--refer-csv``。
    """
    if spec.family != "yoloe_vp":
        if refer_csv is not None:
            logger.warning("%s 不用视觉提示，忽略 --refer-csv", spec.family)
        return {}
    if refer_csv is None:
        raise ValueError("yoloe-vp-* 需要 --refer-csv")
    return read_refer_boxes(refer_csv.expanduser().absolute(), classes, class_column)


def prelabel(
    csv_path: Path,
    out: Path,
    model_name: str,
    classes: list[str],
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = DEFAULT_BATCH,
    device: str = "",
    min_side_px: float = 0,
    dedupe_cover: float = DEFAULT_DEDUPE_COVER,
    refer_csv: Path | None = None,
    refer_class_column: str = DEFAULT_REFER_CLASS_COLUMN,
) -> PrelabelStats:
    """读样本表，跑模型，写出预测框 CSV、失败 CSV 和 JSON。

    Raises:
        ValueError: 未知模型、样本表或参考框表内容不合法。
        FileNotFoundError: 样本表、参考框表或参考图不存在。
        FileExistsError: 输出已存在。
    """
    spec = MODELS.get(model_name)
    if spec is None:
        raise ValueError(f"未知模型：{model_name}")
    out = out.expanduser().absolute()
    out_csv, failed_csv, json_path = output_paths(out)
    ensure_outputs_free((out_csv, failed_csv, json_path))
    refer = load_refer(spec, refer_csv, classes, refer_class_column)
    samples = read_samples(csv_path.expanduser().absolute())
    failed = {sample.sample_id: f"图片不存在：{sample.path}" for sample in samples if not sample.path.is_file()}
    ready = [sample for sample in samples if sample.sample_id not in failed]
    logger.info("模型 %s 权重 %s 类别 %s", model_name, spec.weights, ",".join(classes))
    predicted, errors = {}, {}
    if ready:
        predicted, errors = predict(
            spec, ready, classes, conf, iou, imgsz, batch, device, min_side_px, dedupe_cover, refer,
        )
    failed.update(errors)
    rows, failures, stats = build_rows(samples, predicted, failed, classes, out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out_csv, OUTPUT_COLUMNS, rows)
    write_csv(failed_csv, FAILED_COLUMNS, failures)
    settings = {
        "source_csv": str(csv_path),
        "out_csv": str(out_csv),
        "failed_csv": str(failed_csv),
        "model": model_name,
        "weights": spec.weights,
        "classes": classes,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "batch": batch,
        "min_side_px": min_side_px,
        "dedupe_cover": dedupe_cover,
        "device": device,
        "refer_csv": str(refer_csv) if refer else None,
        "refer_class_column": refer_class_column if refer else None,
        "refer_images": len(refer),
        "refer_boxes": sum(len(boxes) for boxes in refer.values()),
    }
    write_summary(json_path, settings, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    """命令行入口。有样本失败时返回 1，参数或目录错误返回 2。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # huggingface_hub 下载权重时 httpx 每个请求打一条 INFO，会淹掉进度日志。
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    try:
        stats = prelabel(
            csv_path=args.csv,
            out=args.out,
            model_name=args.model,
            classes=args.classes,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            min_side_px=args.min_side_px,
            dedupe_cover=args.dedupe_cover,
            refer_csv=args.refer_csv,
            refer_class_column=args.refer_class_column,
        )
    except (ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info(
        "样本 %s，框 %s，空标签 %s，失败 %s，输出 %s",
        stats.samples,
        stats.boxes,
        stats.empty,
        stats.failed,
        args.out,
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
