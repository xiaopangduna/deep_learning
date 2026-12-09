#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用开放词汇检测器给一层图片写 YOLO 检测标签。

读 ``--images-dir`` 这一层的图片，按 ``--model`` 检测 ``--classes``，
把框写到 ``--label-dir/<stem>.txt``。不改图片，不写 FiftyOne。
没检出的图写空文件。每行 5 列：``class_id cx cy w h``，类别号是 ``--classes`` 的顺序。
置信度在写文件前过滤，不进 txt。子目录不递归。

``--model``：

    yoloworld-s / m / l     yolov8{s,m,l}-worldv2.pt        约 4 / 6 / 8 GB
    yoloe-s / m / l         yoloe-11{s,m,l}-seg.pt          同级；只用框，不用掩码
    gdino-tiny / gdino-base IDEA-Research/grounding-dino-*  约 4 GB / 8–12 GB

``--imgsz``、``--iou`` 只用于 YOLO-World 和 YOLOE。
``--batch`` 三类模型都用。gdino 在 CUDA 上用 FP16，输入仍是模型默认最短边 800，忽略 ``--imgsz``。
gdino 需要已安装的 ``transformers``，本脚本不安装依赖。

示例::

    uv run python scripts/prelabel_yolo.py \\
        --images-dir /path/to/images/train \\
        --label-dir /path/to/labels/train_yoloworld-s \\
        --model yoloworld-s \\
        --classes head \\
        --conf 0.25
"""

from __future__ import annotations

import argparse
import inspect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 1
DEFAULT_DEDUPE_COVER = 0.8
Box = tuple[int, float, float, float, float]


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
    "gdino-tiny": ModelSpec("gdino", "IDEA-Research/grounding-dino-tiny"),
    "gdino-base": ModelSpec("gdino", "IDEA-Research/grounding-dino-base"),
}


@dataclass
class PrelabelStats:
    """一次预标注的计数。"""

    images: int = 0
    boxes: int = 0
    empty: int = 0
    failed: int = 0
    ignored_subdirs: int = 0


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
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--classes", type=comma_names)
    parser.add_argument("--conf", default=DEFAULT_CONF, type=unit_interval)
    parser.add_argument("--iou", default=DEFAULT_IOU, type=unit_interval)
    parser.add_argument("--imgsz", default=DEFAULT_IMGSZ, type=positive_int)
    parser.add_argument("--batch", default=DEFAULT_BATCH, type=positive_int)
    parser.add_argument("--min-side-px", default=0, type=nonnegative_int)
    parser.add_argument(
        "--dedupe-cover",
        default=DEFAULT_DEDUPE_COVER,
        type=unit_interval,
        help="同一类别里，小框有这么多面积落在另一个框内就删掉分低（或更小）的那个。0 表示不去重。",
    )
    parser.add_argument(
        "--dedupe-from",
        type=Path,
        help="只对这个目录里已有的 YOLO txt 去重，写到 --label-dir。不跑模型。",
    )
    parser.add_argument("--device", default="", help="交给 Ultralytics 的设备，例如 0 或 cpu。空则自动。")
    return parser.parse_args(argv)


def list_images(images_dir: Path) -> tuple[list[Path], int]:
    """返回这一层的图片，以及被忽略的子目录数。"""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"缺少图像目录：{images_dir}")
    images: list[Path] = []
    subdirs = 0
    for path in sorted(images_dir.iterdir(), key=lambda item: item.name):
        if path.is_dir() and not path.is_symlink():
            subdirs += 1
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not path.is_file() and not path.is_symlink():
            continue
        images.append(path)
    return images, subdirs


def ensure_unique_stems(images: Iterable[Path]) -> None:
    """同一层里 stem 必须唯一，否则 txt 会互相覆盖。"""
    seen: dict[str, Path] = {}
    for path in images:
        previous = seen.get(path.stem)
        if previous is not None:
            raise ValueError(f"重复 stem：{path.name} 与 {previous.name}")
        seen[path.stem] = path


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


def clip_normalized(cx: float, cy: float, width: float, height: float) -> tuple[float, float, float, float] | None:
    """把归一化中心框裁进 ``[0, 1]``。裁完没有面积则丢掉。"""
    x1 = min(max(cx - width / 2.0, 0.0), 1.0)
    y1 = min(max(cy - height / 2.0, 0.0), 1.0)
    x2 = min(max(cx + width / 2.0, 0.0), 1.0)
    y2 = min(max(cy + height / 2.0, 0.0), 1.0)
    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0.0 or clipped_h <= 0.0:
        return None
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, clipped_w, clipped_h


def boxes_from_normalized(
    xywhn: Iterable[Iterable[float]],
    class_ids: Iterable[int],
    img_w: int,
    img_h: int,
    n_classes: int,
    min_side_px: float,
) -> list[Box]:
    """归一化 ``cx cy w h`` 收成 YOLO 框。短边小于 ``min_side_px`` 的丢掉；0 表示不筛。"""
    boxes: list[Box] = []
    for raw, class_id in zip(xywhn, class_ids):
        if not 0 <= int(class_id) < n_classes:
            continue
        cx, cy, width, height = (float(value) for value in raw)
        clipped = clip_normalized(cx, cy, width, height)
        if clipped is None:
            continue
        cx, cy, width, height = clipped
        if min_side_px > 0 and min(width * img_w, height * img_h) < min_side_px:
            continue
        boxes.append((int(class_id), cx, cy, width, height))
    return boxes


def boxes_from_xyxy(
    xyxy: Iterable[Iterable[float]],
    class_ids: Iterable[int],
    img_w: int,
    img_h: int,
    n_classes: int,
    min_side_px: float,
) -> list[Box]:
    """绝对坐标 ``x1 y1 x2 y2`` 转成归一化中心框。"""
    if img_w <= 0 or img_h <= 0:
        return []
    normalized: list[list[float]] = []
    kept_ids: list[int] = []
    for raw, class_id in zip(xyxy, class_ids):
        if not 0 <= int(class_id) < n_classes:
            continue
        x1, y1, x2, y2 = (float(value) for value in raw)
        x1 = min(max(x1, 0.0), float(img_w))
        y1 = min(max(y1, 0.0), float(img_h))
        x2 = min(max(x2, 0.0), float(img_w))
        y2 = min(max(y2, 0.0), float(img_h))
        pixel_w = x2 - x1
        pixel_h = y2 - y1
        if pixel_w <= 0.0 or pixel_h <= 0.0:
            continue
        if min_side_px > 0 and min(pixel_w, pixel_h) < min_side_px:
            continue
        normalized.append([
            (x1 + x2) / 2.0 / img_w,
            (y1 + y2) / 2.0 / img_h,
            pixel_w / img_w,
            pixel_h / img_h,
        ])
        kept_ids.append(int(class_id))
    return boxes_from_normalized(normalized, kept_ids, img_w, img_h, n_classes, 0)


def box_area(box: Box) -> float:
    """归一化框的面积。"""
    return box[3] * box[4]


def intersection_over_smaller(a: Box, b: Box) -> float:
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


def suppress_overlapping(
    boxes: list[Box],
    min_cover: float = DEFAULT_DEDUPE_COVER,
    scores: list[float] | None = None,
) -> list[Box]:
    """去掉同一类别里基本重合的框。

    小框面积有 ``min_cover`` 落在另一个框里就视为同一个目标。有分数时留下高分的，
    否则留下较大的。``min_cover`` 为 0 时原样返回。
    """
    if min_cover <= 0.0 or len(boxes) < 2:
        return list(boxes)
    if scores is None:
        order = sorted(range(len(boxes)), key=lambda index: box_area(boxes[index]), reverse=True)
    else:
        order = sorted(range(len(boxes)), key=lambda index: scores[index], reverse=True)
    kept: list[Box] = []
    for index in order:
        box = boxes[index]
        if any(intersection_over_smaller(box, other) >= min_cover for other in kept):
            continue
        kept.append(box)
    return kept


def parse_yolo_boxes(text: str) -> list[Box]:
    """读 5 列 YOLO 文本。空文本返回空列表。"""
    boxes: list[Box] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, width, height = (float(part) for part in parts[1:])
        boxes.append((class_id, cx, cy, width, height))
    return boxes


def dedupe_label_dir(src: Path, dst: Path, min_cover: float = DEFAULT_DEDUPE_COVER) -> tuple[PrelabelStats, int]:
    """把已有 YOLO txt 去掉重合框后写入另一个目录。返回统计和删掉的框数。"""
    if not src.is_dir():
        raise FileNotFoundError(f"缺少标签目录：{src}")
    if src.resolve() == dst.resolve():
        raise ValueError("去重后的目录不能和原目录相同")
    dst.mkdir(parents=True, exist_ok=True)
    stats = PrelabelStats()
    removed = 0
    for path in sorted(src.glob("*.txt")):
        boxes = parse_yolo_boxes(path.read_text(encoding="utf-8"))
        kept = suppress_overlapping(boxes, min_cover)
        removed += len(boxes) - len(kept)
        (dst / path.name).write_text(format_label(kept), encoding="utf-8")
        stats.images += 1
        if kept:
            stats.boxes += len(kept)
        else:
            stats.empty += 1
    return stats, removed


def format_label(boxes: Iterable[Box]) -> str:
    """写成 5 列文本。没有框时是空字符串。"""
    lines = [f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}" for class_id, cx, cy, width, height in boxes]
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def write_labels(images: list[Path], label_dir: Path, predicted: dict[str, list[Box]]) -> PrelabelStats:
    """按 stem 写 txt。没有预测结果的图不写文件，并计为失败。"""
    label_dir.mkdir(parents=True, exist_ok=True)
    stats = PrelabelStats(images=len(images))
    for image in images:
        boxes = predicted.get(image.stem)
        target = label_dir / f"{image.stem}.txt"
        if boxes is None:
            if target.exists():
                target.unlink()
            stats.failed += 1
            logger.error("没有预测结果，不写标签：%s", image)
            continue
        target.write_text(format_label(boxes), encoding="utf-8")
        if boxes:
            stats.boxes += len(boxes)
        else:
            stats.empty += 1
    return stats


def boxes_from_ultralytics_result(result: object, n_classes: int, min_side_px: float) -> list[Box]:
    """从 Ultralytics 的一张结果里取归一化框。"""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    img_h, img_w = result.orig_shape
    class_ids = [int(value) for value in boxes.cls.tolist()]
    return boxes_from_normalized(boxes.xywhn.tolist(), class_ids, int(img_w), int(img_h), n_classes, min_side_px)


def load_ultralytics(spec: ModelSpec, classes: list[str]):
    """加载 YOLO-World 或 YOLOE，并设成这次的类别表。"""
    if spec.family == "yoloworld":
        from ultralytics import YOLOWorld

        model = YOLOWorld(spec.weights)
    elif spec.family == "yoloe":
        from ultralytics import YOLOE

        model = YOLOE(spec.weights)
    else:
        raise ValueError(f"不是 Ultralytics 模型：{spec.family}")
    model.set_classes(list(classes))
    # 文本特征已经写进 txt_feats。CLIP 若留在模块里，predict 会把它一起搬上显卡。
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "clip_model", None) is not None:
        inner.clip_model = None
    return model


def predict_ultralytics(
    spec: ModelSpec,
    images_dir: Path,
    images: list[Path],
    classes: list[str],
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    min_side_px: float,
) -> dict[str, list[Box]]:
    """跑 YOLO-World 或 YOLOE。返回 stem 到框的映射，失败的图不在里面。

    必须传目录。Ultralytics 收到路径列表时会把每张图读进内存并合成一批。
    """
    model = load_ultralytics(spec, classes)
    kwargs = {
        "source": str(images_dir),
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "batch": batch,
        "workers": 0,
        "stream": True,
        "verbose": False,
        "save": False,
    }
    if device:
        kwargs["device"] = device
    by_stem = {path.stem: path for path in images}
    predicted: dict[str, list[Box]] = {}
    for index, result in enumerate(model.predict(**kwargs), start=1):
        stem = Path(result.path).stem
        if stem not in by_stem:
            logger.warning("预测结果找不到原图：%s", result.path)
            continue
        predicted[stem] = boxes_from_ultralytics_result(result, len(classes), min_side_px)
        if index % 200 == 0 or index == len(images):
            logger.info("已处理 %s/%s", index, len(images))
    return predicted


def torch_device(device: str) -> str:
    """把 ``--device`` 转成 PyTorch 设备名。空字符串按是否有 CUDA 选择。"""
    import torch

    if not device:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    return device


def load_gdino(weights: str, device: str):
    """加载 Grounding DINO。CUDA 上用 FP16。没装 transformers 时直接说明要装什么。"""
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            "gdino 需要 transformers。在 src/train 下执行：uv add transformers"
        ) from exc
    import torch

    processor = AutoProcessor.from_pretrained(weights)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForZeroShotObjectDetection.from_pretrained(weights)
    model.to(device=device, dtype=dtype)
    model.eval()
    return processor, model


def postprocess_grounded(processor, outputs, input_ids, image_sizes: list[tuple[int, int]], conf: float) -> list:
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
    return list(processor.post_process_grounded_object_detection(outputs, **kwargs))


def detection_labels(result: dict) -> list:
    """取出类别文本。新版字段是 ``text_labels``。"""
    if result.get("text_labels") is not None:
        return list(result["text_labels"])
    return list(result.get("labels") or [])


def boxes_from_grounded_result(
    result: dict,
    classes: list[str],
    img_w: int,
    img_h: int,
    min_side_px: float,
    dedupe_cover: float,
    image_path: Path,
) -> list[Box]:
    """把一张图的 Grounding DINO 结果收成 YOLO 框，并去掉基本重合的框。"""
    labels = detection_labels(result)
    raw_scores = result["scores"].tolist() if result.get("scores") is not None else []
    pixel_boxes: list[Box] = []
    scores: list[float] = []
    for index, (raw_box, label) in enumerate(zip(result["boxes"].tolist(), labels)):
        class_id = class_id_from_detection_label(label, classes)
        if class_id is None:
            logger.warning("忽略无法对应的类别 %r：%s", label, image_path)
            continue
        x1, y1, x2, y2 = (float(value) for value in raw_box)
        pixel_boxes.append((class_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1))
        scores.append(float(raw_scores[index]) if index < len(raw_scores) else 0.0)
    kept = suppress_overlapping(pixel_boxes, dedupe_cover, scores)
    xyxy = [(cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0) for _, cx, cy, width, height in kept]
    class_ids = [class_id for class_id, *_ in kept]
    return boxes_from_xyxy(xyxy, class_ids, img_w, img_h, len(classes), min_side_px)


def move_gdino_inputs(inputs: dict, device: str, dtype: object) -> dict:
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


def predict_gdino_chunk(
    processor,
    model,
    image_paths: list[Path],
    classes: list[str],
    prompt: str,
    conf: float,
    min_side_px: float,
    device: str,
    dedupe_cover: float,
) -> dict[str, list[Box]]:
    """对一批图跑 Grounding DINO。返回 stem 到框的映射。"""
    import torch
    from PIL import Image

    rgbs: list[Image.Image] = []
    sizes: list[tuple[int, int]] = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
        rgbs.append(rgb)
        sizes.append((rgb.height, rgb.width))
    inputs = processor(images=rgbs, text=[prompt] * len(rgbs), return_tensors="pt")
    dtype = next(model.parameters()).dtype
    inputs = move_gdino_inputs(inputs, device, dtype)
    with torch.inference_mode():
        outputs = model(**inputs)
    results = postprocess_grounded(processor, outputs, inputs.get("input_ids"), sizes, conf)
    if len(results) != len(image_paths):
        raise RuntimeError(f"gdino 返回 {len(results)} 条结果，批次里有 {len(image_paths)} 张图")
    predicted: dict[str, list[Box]] = {}
    for image_path, rgb, result in zip(image_paths, rgbs, results):
        predicted[image_path.stem] = boxes_from_grounded_result(
            result, classes, rgb.width, rgb.height, min_side_px, dedupe_cover, image_path,
        )
    return predicted


def predict_gdino(
    spec: ModelSpec,
    images: list[Path],
    classes: list[str],
    conf: float,
    device: str,
    min_side_px: float,
    dedupe_cover: float,
    batch: int,
) -> dict[str, list[Box]]:
    """按批跑 Grounding DINO。一批失败就改成逐张；单张失败的图不进入结果。"""
    import torch

    device_name = torch_device(device)
    processor, model = load_gdino(spec.weights, device_name)
    prompt = grounding_prompt(classes)
    dtype_name = str(next(model.parameters()).dtype).removeprefix("torch.")
    logger.info(
        "gdino 提示 %r，设备 %s，%s，batch %s，重合覆盖 %.2f",
        prompt, device_name, dtype_name, batch, dedupe_cover,
    )
    predicted: dict[str, list[Box]] = {}
    done = 0
    for start in range(0, len(images), batch):
        chunk = images[start:start + batch]
        try:
            predicted.update(predict_gdino_chunk(
                processor, model, chunk, classes, prompt, conf, min_side_px, device_name, dedupe_cover,
            ))
        except Exception:
            if device_name.startswith("cuda"):
                torch.cuda.empty_cache()
            if len(chunk) == 1:
                logger.exception("标注失败：%s", chunk[0])
            else:
                logger.exception("这一批失败，改为逐张：%s", ", ".join(path.name for path in chunk))
                for image_path in chunk:
                    try:
                        predicted.update(predict_gdino_chunk(
                            processor, model, [image_path], classes, prompt, conf, min_side_px, device_name, dedupe_cover,
                        ))
                    except Exception:
                        logger.exception("标注失败：%s", image_path)
        done += len(chunk)
        if done == len(images) or done // 200 > (done - len(chunk)) // 200:
            logger.info("已处理 %s/%s", done, len(images))
    return predicted


def predict(
    spec: ModelSpec,
    images_dir: Path,
    images: list[Path],
    classes: list[str],
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    min_side_px: float,
    dedupe_cover: float,
) -> dict[str, list[Box]]:
    """按模型家族分发。"""
    if spec.family in {"yoloworld", "yoloe"}:
        logger.info("imgsz %s，iou %s，batch %s", imgsz, iou, batch)
        if batch > 1 or imgsz > 640:
            logger.warning("batch %s、imgsz %s 显存占用大。预标注默认是 batch 1、imgsz 640。", batch, imgsz)
        return predict_ultralytics(
            spec, images_dir, images, classes, conf, iou, imgsz, batch, device, min_side_px,
        )
    if spec.family == "gdino":
        if imgsz != DEFAULT_IMGSZ:
            logger.warning("gdino 使用模型自带分辨率，忽略 --imgsz %s", imgsz)
        if iou != DEFAULT_IOU:
            logger.warning("gdino 的重合框用 --dedupe-cover，不用 --iou %s", iou)
        return predict_gdino(spec, images, classes, conf, device, min_side_px, dedupe_cover, batch)
    raise ValueError(f"未知模型家族：{spec.family}")


def prelabel(
    images_dir: Path,
    label_dir: Path,
    model_name: str,
    classes: list[str],
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = DEFAULT_BATCH,
    device: str = "",
    min_side_px: float = 0,
    dedupe_cover: float = DEFAULT_DEDUPE_COVER,
) -> PrelabelStats:
    """读一层图片，写出 YOLO txt。"""
    spec = MODELS.get(model_name)
    if spec is None:
        raise ValueError(f"未知模型：{model_name}")
    if label_dir.resolve() == images_dir.resolve():
        raise ValueError("标签目录不能和图片目录相同")
    images, subdirs = list_images(images_dir)
    ensure_unique_stems(images)
    if not images:
        raise ValueError(f"这一层没有图片：{images_dir}")
    if subdirs:
        logger.warning("忽略 %s 个子目录，只标注这一层：%s", subdirs, images_dir)
    logger.info("模型 %s 权重 %s 类别 %s", model_name, spec.weights, ",".join(classes))
    predicted = predict(
        spec, images_dir, images, classes, conf, iou, imgsz, batch, device, min_side_px, dedupe_cover,
    )
    stats = write_labels(images, label_dir, predicted)
    stats.ignored_subdirs = subdirs
    return stats


def main(argv: list[str] | None = None) -> int:
    """命令行入口。有图片失败时返回 1，参数或目录错误返回 2。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        if args.dedupe_from is not None:
            stats, removed = dedupe_label_dir(args.dedupe_from, args.label_dir, args.dedupe_cover)
            logger.info(
                "去掉重合框 %s。图片 %s，框 %s，空标签 %s，标签目录 %s",
                removed,
                stats.images,
                stats.boxes,
                stats.empty,
                args.label_dir,
            )
            return 0
        if args.images_dir is None or args.model is None or args.classes is None:
            raise ValueError("预标注需要 --images-dir、--model 和 --classes")
        stats = prelabel(
            images_dir=args.images_dir,
            label_dir=args.label_dir,
            model_name=args.model,
            classes=args.classes,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            min_side_px=args.min_side_px,
            dedupe_cover=args.dedupe_cover,
        )
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info(
        "图片 %s，框 %s，空标签 %s，失败 %s，标签目录 %s",
        stats.images,
        stats.boxes,
        stats.empty,
        stats.failed,
        args.label_dir,
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
