#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用通用看图模型给已有框预标注一个二分类属性。

读框表，按 ``cx,cy,w,h`` 裁图，只问 ``--question`` 这一句。``--attr`` 是
FiftyOne 里的属性名，例如 ``nose_visible_2``。模型回答 1 就在
``pred_attr_<attr>`` 写 1，否则写 0。阈值列写 0.5。图打不开或框短边小于
``--min-side-px`` 时预测格留空。原有列保留，不新造 ``attr_*`` 真值列。

``--model``：

    qwen2.5-vl-3b    Qwen/Qwen2.5-VL-3B-Instruct    本地，约 7GB
    qwen2.5-vl-7b    Qwen/Qwen2.5-VL-7B-Instruct    本地，约 16GB
    api              OpenAI 兼容接口               另给 --api-base、--api-model

密钥读环境变量 ``PRELABEL_API_KEY``。本脚本不安装依赖。

示例::

    uv run python scripts/prelabel_box_attr.py \\
        --csv datasets/CelebA/public_data_val_celeb_a_head_age0-3.csv \\
        --out datasets/CelebA/public_data_val_celeb_a_head_nose_visible_2.csv \\
        --model qwen2.5-vl-3b \\
        --attr nose_visible_2 \\
        --question "鼻子是否看得见？被挡住或出了画面算看不见。"
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_BOX_SCALE = 1.2
DEFAULT_MIN_SIDE_PX = 64.0
DEFAULT_THRESHOLD = "0.5"
API_KEY_ENV = "PRELABEL_API_KEY"
API_TIMEOUT_S = 60
MAX_NEW_TOKENS = 8
ATTR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
BINARY_TOKEN = re.compile(r"(?<!\d)[01](?!\d)")
REQUIRED_COLUMNS = (
    "sample_id",
    "detection_id",
    "path_img",
    "cx",
    "cy",
    "w",
    "h",
    "img_w",
    "img_h",
)
LOCAL_MODELS = {
    "qwen2.5-vl-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}
MODELS = (*LOCAL_MODELS, "api")


@dataclass
class PrelabelStats:
    """一次属性预标注的计数。"""

    rows: int = 0
    positive: int = 0
    negative: int = 0
    blank: int = 0
    failed: int = 0


def nonempty(value: str) -> str:
    """去掉空白后不能是空字符串。"""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def attr_name(value: str) -> str:
    """FiftyOne 属性名，例如 ``nose_visible_2``。"""
    name = nonempty(value)
    if ATTR_NAME.fullmatch(name) is None:
        raise argparse.ArgumentTypeError("use letters, digits, and underscores")
    return name


def positive_float(value: str) -> float:
    """解析正数。"""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return number


def nonnegative_float(value: str) -> float:
    """解析非负数。"""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def positive_int(value: str) -> int:
    """解析正整数。"""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path, help="带 sample_id、detection_id 和框的 CSV。")
    parser.add_argument("--out", required=True, type=Path, help="写出的预测表，不覆盖 --csv。")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--attr", required=True, type=attr_name, help="FiftyOne 属性名，例如 nose_visible_2。")
    parser.add_argument("--question", required=True, type=nonempty, help="什么情况回答 1。")
    parser.add_argument("--box-scale", default=DEFAULT_BOX_SCALE, type=positive_float)
    parser.add_argument("--min-side-px", default=DEFAULT_MIN_SIDE_PX, type=nonnegative_float)
    parser.add_argument("--limit", type=positive_int, help="只处理前 N 行。")
    parser.add_argument("--device", default="", help="本地模型设备。空字符串按是否有 CUDA 选择，0 表示 cuda:0。")
    parser.add_argument("--api-base", default="", help="OpenAI 兼容接口根地址，以 /v1 结尾。")
    parser.add_argument("--api-model", default="", help="接口上的模型名，例如 qwen-vl-max。")
    args = parser.parse_args(argv)
    if args.model == "api" and (not args.api_base.strip() or not args.api_model.strip()):
        parser.error("api 需要 --api-base 和 --api-model")
    return args


def pred_column(attr: str) -> str:
    """预测概率列名。"""
    return f"pred_attr_{attr}"


def threshold_column(attr: str) -> str:
    """阈值列名。"""
    return f"threshold_attr_{attr}"


def binary_prompt(question: str) -> str:
    """只允许回答 1 或 0 的提问。"""
    return f"只回答一个字符：1 或 0。\n{question}\n符合就回答 1，否则回答 0。"


def parse_binary_answer(text: str) -> str:
    """回复里单独出现 1 就记为 1，其余记为 0。"""
    found = BINARY_TOKEN.findall(text or "")
    if found == ["1"]:
        return "1"
    return "0"


def short_side_px(width: float, height: float, img_w: float, img_h: float) -> float:
    """框的短边像素。宽高用 CSV 里的 ``img_w``、``img_h``。"""
    return min(width * img_w, height * img_h)


def crop_cxcywh(image: Image.Image, cx: float, cy: float, width: float, height: float, box_scale: float) -> Image.Image:
    """按归一化中心框外扩后裁切，至少 1 像素。"""
    img_w, img_h = image.size
    abs_w = max(width * img_w * box_scale, 1.0)
    abs_h = max(height * img_h * box_scale, 1.0)
    abs_cx = cx * img_w
    abs_cy = cy * img_h
    x1 = math.floor(abs_cx - abs_w / 2.0)
    y1 = math.floor(abs_cy - abs_h / 2.0)
    x2 = math.ceil(abs_cx + abs_w / 2.0)
    y2 = math.ceil(abs_cy + abs_h / 2.0)
    x1 = min(max(x1, 0), img_w - 1)
    y1 = min(max(y1, 0), img_h - 1)
    x2 = min(max(x2, x1 + 1), img_w)
    y2 = min(max(y2, y1 + 1), img_h)
    return image.crop((x1, y1, x2, y2))


def finite_float(text: str) -> float | None:
    """解析有限浮点数。失败时返回 ``None``。"""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """读框表。缺列或 ``sample_id,detection_id`` 重复时失败。"""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少列：{', '.join(missing)}")
        rows = []
        seen: dict[tuple[str, str], int] = {}
        for line_no, raw in enumerate(reader, start=2):
            sample_id = (raw.get("sample_id") or "").strip()
            detection_id = (raw.get("detection_id") or "").strip()
            key = (sample_id, detection_id)
            if sample_id and detection_id:
                previous = seen.get(key)
                if previous is not None:
                    raise ValueError(
                        f"sample_id,detection_id 重复，行 {previous} 和 {line_no}：{sample_id},{detection_id}"
                    )
                seen[key] = line_no
            rows.append({column: raw.get(column, "") for column in fieldnames})
    return fieldnames, rows


def output_fieldnames(fieldnames: list[str], attr: str) -> list[str]:
    """原列顺序不变，缺的预测列加在表尾。"""
    columns = list(fieldnames)
    for column in (pred_column(attr), threshold_column(attr)):
        if column not in columns:
            columns.append(column)
    return columns


def torch_device(device: str) -> str:
    """把 ``--device`` 转成 PyTorch 设备名。空字符串按是否有 CUDA 选择。"""
    import torch

    if not device:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    return device


def load_local_predictor(model_name: str, question: str, device: str):
    """加载本地 Qwen2.5-VL，返回吃一张裁图、吐出原文的函数。"""
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise ValueError("本地模型需要 torch 和 transformers。在 src/train 下执行：uv add transformers") from exc
    weights = LOCAL_MODELS[model_name]
    torch_device_name = torch_device(device)
    dtype = torch.bfloat16 if torch_device_name.startswith("cuda") else torch.float32
    logger.info("加载 %s，设备 %s", weights, torch_device_name)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(weights, dtype=dtype)
    model.to(torch_device_name)
    model.eval()
    processor = AutoProcessor.from_pretrained(weights)
    prompt = binary_prompt(question)

    def predict(image: Image.Image) -> str:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        moved = {key: value.to(torch_device_name) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(**moved, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        prompt_width = moved["input_ids"].shape[1]
        text = processor.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)[0]
        return text.strip()

    return predict


def jpeg_data_url(image: Image.Image) -> str:
    """把裁图编成接口用的 data URL。"""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def message_text(content: object) -> str:
    """从聊天补全的 content 里取出文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def load_api_predictor(api_base: str, api_model: str, question: str):
    """连接 OpenAI 兼容接口。密钥来自 ``PRELABEL_API_KEY``。"""
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise ValueError(f"api 需要环境变量 {API_KEY_ENV}")
    url = api_base.strip().rstrip("/") + "/chat/completions"
    prompt = binary_prompt(question)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def predict(image: Image.Image) -> str:
        payload = {
            "model": api_model.strip(),
            "temperature": 0,
            "max_tokens": MAX_NEW_TOKENS,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": jpeg_data_url(image)}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=API_TIMEOUT_S) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise ValueError(f"API 拒绝访问：HTTP {exc.code}") from exc
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise OSError(f"HTTP {exc.code} {detail}") from exc
        content = json.loads(body)["choices"][0]["message"]["content"]
        return message_text(content).strip()

    return predict


def build_predictor(args: argparse.Namespace):
    """按 ``--model`` 建立预测函数。"""
    if args.model == "api":
        return load_api_predictor(args.api_base, args.api_model, args.question)
    return load_local_predictor(args.model, args.question, args.device)


def open_image(path: Path) -> Image.Image:
    """打开图片并转成 RGB。"""
    with Image.open(path) as image:
        return image.convert("RGB")


def predict_row(
    row: dict[str, str],
    root: Path,
    attr: str,
    box_scale: float,
    min_side_px: float,
    predict,
) -> str | None:
    """返回 ``1``、``0``，或 ``None`` 表示这一格留空。

    图打不开或模型调用失败时抛出 ``OSError``。
    """
    geometry = [finite_float(row.get(column, "")) for column in ("cx", "cy", "w", "h", "img_w", "img_h")]
    if any(value is None for value in geometry):
        return None
    cx, cy, width, height, img_w, img_h = geometry
    if width <= 0 or height <= 0 or img_w <= 0 or img_h <= 0:
        return None
    if min_side_px > 0 and short_side_px(width, height, img_w, img_h) < min_side_px:
        return None
    path_img = (row.get("path_img") or "").strip()
    if not path_img:
        raise OSError("path_img 为空")
    image = open_image(root / path_img)
    crop = crop_cxcywh(image, cx, cy, width, height, box_scale)
    return parse_binary_answer(predict(crop))


def prelabel(args: argparse.Namespace, predict=None) -> PrelabelStats:
    """读框表，写出带一列预测的新表。"""
    csv_path = args.csv.expanduser()
    out_path = args.out.expanduser()
    if not csv_path.is_file():
        raise ValueError(f"CSV 不存在：{csv_path}")
    if csv_path.resolve() == out_path.resolve():
        raise ValueError("输出不能和输入是同一个文件")
    fieldnames, rows = read_table(csv_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"CSV 没有数据行：{csv_path}")
    if predict is None:
        predict = build_predictor(args)
    columns = output_fieldnames(fieldnames, args.attr)
    score_column = pred_column(args.attr)
    cut_column = threshold_column(args.attr)
    stats = PrelabelStats(rows=len(rows))
    root = csv_path.parent
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            failed_before = stats.failed
            try:
                score = predict_row(row, root, args.attr, args.box_scale, args.min_side_px, predict)
            except ValueError:
                raise
            except OSError as exc:
                logger.warning("行 %s 失败：%s", index + 1, exc)
                score = None
                stats.failed += 1
            written = dict(row)
            written[score_column] = "" if score is None else score
            written[cut_column] = DEFAULT_THRESHOLD
            if score == "1":
                stats.positive += 1
            elif score == "0":
                stats.negative += 1
            elif stats.failed == failed_before:
                stats.blank += 1
            writer.writerow(written)
            if index % 200 == 0 or index == len(rows):
                logger.info("已处理 %s/%s", index, len(rows))
    return stats


def main(argv: list[str] | None = None) -> int:
    """命令行入口。有行失败时返回 1，参数或表错误返回 2。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        stats = prelabel(args)
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info(
        "行 %s，预测 1 %s，预测 0 %s，留空 %s，失败 %s，输出 %s",
        stats.rows,
        stats.positive,
        stats.negative,
        stats.blank,
        stats.failed,
        args.out,
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
