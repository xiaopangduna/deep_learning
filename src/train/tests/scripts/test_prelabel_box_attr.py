# -*- coding: utf-8 -*-
"""框属性预标注的提问、裁图和预测列。不加载模型。"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "prelabel_box_attr.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("prelabel_box_attr", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def prelabel():
    return _load_script()


def test_model_registry_is_local_qwen_or_api(prelabel):
    assert prelabel.MODELS == ("qwen2.5-vl-3b", "qwen2.5-vl-7b", "api")
    assert prelabel.LOCAL_MODELS["qwen2.5-vl-3b"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert prelabel.LOCAL_MODELS["qwen2.5-vl-7b"] == "Qwen/Qwen2.5-VL-7B-Instruct"


def test_parse_args_defaults_and_api_requirements(prelabel):
    args = prelabel.parse_args([
        "--csv", "boxes.csv",
        "--out", "out.csv",
        "--model", "qwen2.5-vl-3b",
        "--attr", "nose_visible_2",
        "--question", "鼻子是否看得见？",
    ])
    assert args.attr == "nose_visible_2"
    assert args.box_scale == 1.2
    assert args.min_side_px == 64
    assert args.limit is None
    with pytest.raises(SystemExit):
        prelabel.parse_args([
            "--csv", "boxes.csv",
            "--out", "out.csv",
            "--model", "clip-l",
            "--attr", "nose_visible_2",
            "--question", "鼻子是否看得见？",
        ])
    with pytest.raises(SystemExit):
        prelabel.parse_args([
            "--csv", "boxes.csv",
            "--out", "out.csv",
            "--model", "api",
            "--attr", "nose_visible_2",
            "--question", "鼻子是否看得见？",
        ])
    with pytest.raises(SystemExit):
        prelabel.parse_args([
            "--csv", "boxes.csv",
            "--out", "out.csv",
            "--model", "qwen2.5-vl-3b",
            "--attr", "nose-visible",
            "--question", "鼻子是否看得见？",
        ])


def test_binary_prompt_and_answer(prelabel):
    prompt = prelabel.binary_prompt("鼻子是否看得见？")
    assert "鼻子是否看得见？" in prompt
    assert "1" in prompt and "0" in prompt
    assert prelabel.parse_binary_answer("1") == "1"
    assert prelabel.parse_binary_answer("  1\n说明") == "1"
    assert prelabel.parse_binary_answer("0") == "0"
    assert prelabel.parse_binary_answer("yes") == "0"
    assert prelabel.parse_binary_answer("10") == "0"
    assert prelabel.parse_binary_answer("") == "0"


def test_crop_expands_from_the_center(prelabel):
    image = Image.new("RGB", (100, 80), "white")
    crop = prelabel.crop_cxcywh(image, 0.5, 0.5, 0.2, 0.25, 1.0)
    assert crop.size == (20, 20)
    expanded = prelabel.crop_cxcywh(image, 0.5, 0.5, 0.2, 0.25, 2.0)
    assert expanded.size == (40, 40)


def test_prelabel_writes_one_binary_column_and_skips_a_small_box(tmp_path, prelabel):
    image_path = tmp_path / "face.jpg"
    Image.new("RGB", (200, 100), "red").save(image_path)
    source = tmp_path / "boxes.csv"
    write_csv(source, [
        record("a" * 24, "b" * 24, "face.jpg", 0.5, 0.5, 0.5, 0.8, 200, 100),
        record("c" * 24, "d" * 24, "face.jpg", 0.5, 0.5, 0.1, 0.1, 200, 100),
        record("e" * 24, "f" * 24, "missing.jpg", 0.5, 0.5, 0.5, 0.8, 200, 100),
    ])
    seen = []

    def predict(image):
        seen.append(image.size)
        return "1" if len(seen) == 1 else "no"

    out = tmp_path / "out.csv"
    args = prelabel.parse_args([
        "--csv", str(source),
        "--out", str(out),
        "--model", "qwen2.5-vl-3b",
        "--attr", "nose_visible_2",
        "--question", "鼻子是否看得见？",
        "--min-side-px", "64",
    ])
    stats = prelabel.prelabel(args, predict=predict)
    assert stats.rows == 3
    assert stats.positive == 1
    assert stats.negative == 0
    assert stats.blank == 1
    assert stats.failed == 1
    assert seen == [(120, 96)]
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [
        "sample_id",
        "detection_id",
        "path_img",
        "label",
        "cx",
        "cy",
        "w",
        "h",
        "img_w",
        "img_h",
        "attr_age_2",
        "pred_attr_nose_visible_2",
        "threshold_attr_nose_visible_2",
    ]
    assert rows[0]["attr_age_2"] == "1"
    assert rows[0]["pred_attr_nose_visible_2"] == "1"
    assert rows[0]["threshold_attr_nose_visible_2"] == "0.5"
    assert rows[1]["pred_attr_nose_visible_2"] == ""
    assert rows[2]["pred_attr_nose_visible_2"] == ""
    assert rows[0]["cx"] == "0.5"


def test_limit_and_duplicate_and_same_path(tmp_path, prelabel):
    image_path = tmp_path / "face.jpg"
    Image.new("RGB", (80, 80), "blue").save(image_path)
    source = tmp_path / "boxes.csv"
    sample_id = "a" * 24
    detection_id = "b" * 24
    write_csv(source, [
        record(sample_id, detection_id, "face.jpg", 0.5, 0.5, 0.8, 0.8, 80, 80),
        record(sample_id, detection_id, "face.jpg", 0.5, 0.5, 0.8, 0.8, 80, 80),
    ])
    args = prelabel.parse_args([
        "--csv", str(source),
        "--out", str(tmp_path / "out.csv"),
        "--model", "qwen2.5-vl-3b",
        "--attr", "eye_visible_2",
        "--question", "眼睛是否看得见？",
    ])
    with pytest.raises(ValueError, match="重复"):
        prelabel.prelabel(args, predict=lambda image: "0")

    single = tmp_path / "one.csv"
    write_csv(single, [
        record(sample_id, detection_id, "face.jpg", 0.5, 0.5, 0.8, 0.8, 80, 80),
        record("c" * 24, "d" * 24, "face.jpg", 0.5, 0.5, 0.8, 0.8, 80, 80),
    ])
    limited = prelabel.parse_args([
        "--csv", str(single),
        "--out", str(tmp_path / "limited.csv"),
        "--model", "qwen2.5-vl-3b",
        "--attr", "eye_visible_2",
        "--question", "眼睛是否看得见？",
        "--limit", "1",
    ])
    stats = prelabel.prelabel(limited, predict=lambda image: "0")
    assert stats.rows == 1
    assert stats.negative == 1
    with (tmp_path / "limited.csv").open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 1
    assert written[0]["pred_attr_eye_visible_2"] == "0"

    same = prelabel.parse_args([
        "--csv", str(single),
        "--out", str(single),
        "--model", "qwen2.5-vl-3b",
        "--attr", "eye_visible_2",
        "--question", "眼睛是否看得见？",
    ])
    with pytest.raises(ValueError, match="同一个文件"):
        prelabel.prelabel(same, predict=lambda image: "1")


def test_api_predictor_requires_the_key(monkeypatch, prelabel):
    monkeypatch.delenv(prelabel.API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match="PRELABEL_API_KEY"):
        prelabel.load_api_predictor("https://example.com/v1", "qwen-vl-max", "鼻子是否看得见？")


def record(sample_id, detection_id, path_img, cx, cy, width, height, img_w, img_h) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "detection_id": detection_id,
        "path_img": path_img,
        "label": "head",
        "cx": str(cx),
        "cy": str(cy),
        "w": str(width),
        "h": str(height),
        "img_w": str(img_w),
        "img_h": str(img_h),
        "attr_age_2": "1",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
