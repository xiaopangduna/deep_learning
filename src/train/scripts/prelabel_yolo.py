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

``--imgsz``、``--iou``、``--batch`` 只用于 YOLO-World 和 YOLOE。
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
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--classes", required=True, type=comma_names)
    parser.add_argument("--conf", default=DEFAULT_CONF, type=unit_interval)
    parser.add_argument("--iou", default=DEFAULT_IOU, type=unit_interval)
    parser.add_argument("--imgsz", default=DEFAULT_IMGSZ, type=positive_int)
    parser.add_argument("--batch", default=DEFAULT_BATCH, type=positive_int)
    parser.add_argument("--min-side-px", default=0, type=nonnegative_int)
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
    """加载 Grounding DINO。没装 transformers 时直接说明要装什么。"""
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            "gdino 需要 transformers。在 src/train 下执行：uv add transformers"
        ) from exc
    processor = AutoProcessor.from_pretrained(weights)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(weights)
    model.to(device)
    model.eval()
    return processor, model


def postprocess_grounded(processor, outputs, input_ids, image_hw: tuple[int, int], conf: float) -> dict:
    """兼容不同 transformers 版本的后处理参数名。"""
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
        kwargs["target_sizes"] = [image_hw]
    results = processor.post_process_grounded_object_detection(outputs, **kwargs)
    return results[0]


def detection_labels(result: dict) -> list:
    """取出类别文本。新版字段是 ``text_labels``。"""
    if result.get("text_labels") is not None:
        return list(result["text_labels"])
    return list(result.get("labels") or [])


def predict_gdino_image(processor, model, image_path: Path, classes: list[str], prompt: str, conf: float, min_side_px: float, device: str) -> list[Box]:
    """对一张图跑 Grounding DINO。"""
    import torch
    from PIL import Image

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        inputs = processor(images=rgb, text=prompt, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    result = postprocess_grounded(processor, outputs, inputs.get("input_ids"), (img_h, img_w), conf)
    labels = detection_labels(result)
    xyxy = []
    class_ids = []
    for box, label in zip(result["boxes"].tolist(), labels):
        class_id = class_id_from_detection_label(label, classes)
        if class_id is None:
            logger.warning("忽略无法对应的类别 %r：%s", label, image_path)
            continue
        xyxy.append(box)
        class_ids.append(class_id)
    return boxes_from_xyxy(xyxy, class_ids, img_w, img_h, len(classes), min_side_px)


def predict_gdino(
    spec: ModelSpec,
    images: list[Path],
    classes: list[str],
    conf: float,
    device: str,
    min_side_px: float,
) -> dict[str, list[Box]]:
    """逐张跑 Grounding DINO。失败的图不进入结果。"""
    device_name = torch_device(device)
    processor, model = load_gdino(spec.weights, device_name)
    prompt = grounding_prompt(classes)
    logger.info("gdino 提示 %r，设备 %s", prompt, device_name)
    predicted: dict[str, list[Box]] = {}
    for index, image_path in enumerate(images, start=1):
        try:
            predicted[image_path.stem] = predict_gdino_image(
                processor, model, image_path, classes, prompt, conf, min_side_px, device_name,
            )
        except Exception:
            logger.exception("标注失败：%s", image_path)
        if index % 200 == 0 or index == len(images):
            logger.info("已处理 %s/%s", index, len(images))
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
            logger.warning("gdino 使用模型自带的框抑制，忽略 --iou %s", iou)
        return predict_gdino(spec, images, classes, conf, device, min_side_px)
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
    predicted = predict(spec, images_dir, images, classes, conf, iou, imgsz, batch, device, min_side_px)
    stats = write_labels(images, label_dir, predicted)
    stats.ignored_subdirs = subdirs
    return stats


def main(argv: list[str] | None = None) -> int:
    """命令行入口。有图片失败时返回 1，参数或目录错误返回 2。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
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
