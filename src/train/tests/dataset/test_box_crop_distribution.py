import logging
from pathlib import Path
from types import SimpleNamespace

import random

import cv2
import numpy as np
import pandas as pd
import pytest

from lovely_deep_learning.data_module.image_classifier import ImageClassifierFromDetectBoxDataModule
from lovely_deep_learning.dataset.image_classifier import ImageClassifierDataset
from lovely_deep_learning.dataset.box_crop_distribution import (
    _short_side_bins,
    assemble_distribution,
    box_keep_masks,
    format_distribution_report,
    training_class_rows,
)
from lovely_deep_learning.module.image_classifier import ImageClassifierModule

PERSON_CAR = {0: [0], 1: [2]}


def _row(path, class_name, class_id, cx, cy, w, h, img_w=100, img_h=100):
    return {
        "path_img": path,
        "class_name": class_name,
        "class_id": class_id,
        "cx": cx,
        "cy": cy,
        "w": w,
        "h": h,
        "img_w": img_w,
        "img_h": img_h,
    }


def _write(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)
    for row in rows:
        image_path = path.parent / row["path_img"]
        if image_path.is_file():
            continue
        image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(image_path),
            np.zeros((int(row["img_h"]), int(row["img_w"]), 3), dtype=np.uint8),
        )


def _train_rows():
    return [
        _row("img_a.jpg", "person", 0, 0.5, 0.5, 0.5, 0.4),
        _row("img_a.jpg", "car", 2, 0.5, 0.5, 0.2, 0.2),
        _row("img_z.jpg", "person", 0, 0.5, 0.5, 0, 0.5),
        _row("img_z.jpg", "person", 0, 0.5, 0.5, 0.1, 0.1),
        _row("img_z.jpg", "dog", 18, 0.5, 0.5, 0.5, 0.5),
        _row("img_b.jpg", "car", 2, 0.05, 0.5, 0.2, 0.2),
        _row("img_z.jpg", "dog", 18, 0.5, 0.5, -0.1, 0.2),
        _row("img_z.jpg", "dog", 18, 0.5, 0.5, 0.05, 0.05),
    ]


def test_distribution_funnel_is_exclusive_and_geometry_matches(tmp_path, capsys):
    csv_path = tmp_path / "train.csv"
    _write(csv_path, _train_rows())
    table = pd.read_csv(csv_path).rename(columns={"path_img": "img_path"})
    masks = box_keep_masks(table, min_side_px=16, has_label=True, class_groups=PERSON_CAR)
    kept = table.loc[masks["keep"]].reset_index(drop=True).copy()
    kept["class_id"] = kept["class_id"].map({0: 0, 2: 1})
    kept["class_name"] = kept["class_id"].map({0: "person", 1: "car"})
    report = assemble_distribution(
        n_raw=len(table),
        masks=masks,
        kept=kept,
        raw=table,
        box_scale=1.2,
        min_side_px=16,
        class_map={0: "person", 1: "car"},
        member_counts=None,
        has_label=True,
    )
    dataset = ImageClassifierDataset(
        [csv_path], key_map=ImageClassifierDataset.DEFAULT_KEY_MAP,
        class_groups=PERSON_CAR,
        min_side_px=16,
        box_scale=1.2,
    )
    assert "map_class_id_to_class_name 为空" not in capsys.readouterr().out
    assert len(dataset) == 3
    assert report["n_raw"] == 8
    assert report["dropped"] == {"invalid_wh": 2, "short_side": 2, "class_excluded": 1}
    assert report["n_kept"] == 3
    assert report["n_images"] == 2
    assert report["boxes_per_image"] == pytest.approx(1.5)
    by_id = {item["class_id"]: item for item in report["classes"]}
    assert by_id[0]["count"] == 1
    assert by_id[1]["count"] == 2
    assert by_id[0]["weight"] == pytest.approx(1.5)
    assert by_id[1]["weight"] == pytest.approx(0.75)
    assert report["suggested_weight_class_ids"] == [0, 1]
    geometry = report["geometry"]
    assert geometry["short_side_px"]["p5"] == pytest.approx(20)
    assert geometry["short_side_px"]["p50"] == pytest.approx(20)
    assert geometry["short_side_px"]["p95"] == pytest.approx(38)
    assert geometry["short_side_bins"] == {
        "lt_16": 0,
        "16_32": 2,
        "32_64": 1,
        "64_128": 0,
        "128_224": 0,
        "ge_224": 0,
    }
    assert geometry["aspect"]["p95"] == pytest.approx(1.225)
    assert geometry["area_px"]["p95"] == pytest.approx(1840)
    assert geometry["clip_ratio"] == pytest.approx(1 / 3)
    assert report["min_side_px"] == 16
    before = report["short_side_before_filter"]
    assert before["n"] == 6
    assert before["percentiles"]["p50"] == pytest.approx(20)
    assert before["bins"]["lt_16"] == 2
    assert before["bins"]["16_32"] == 2
    assert before["bins"]["32_48"] == 1
    assert before["bins"]["48_64"] == 1
    assert before["bins"]["ge_224"] == 0
    assert report["mapping"]["consistent"] is True
    assert report["mapping"]["span"] == "0-1"
    root = csv_path.parent.resolve()
    assert dataset.kept_image_paths == {str(root / "img_a.jpg"), str(root / "img_b.jpg")}


def test_short_side_bin_edges():
    bins = _short_side_bins(np.array([15.9, 16, 31.9, 32, 223.9, 224]))
    assert bins["lt_16"] == 1
    assert bins["16_32"] == 2
    assert bins["32_64"] == 1
    assert bins["128_224"] == 1
    assert bins["ge_224"] == 1
    assert bins["64_128"] == 0


def test_merged_id_dropped_by_short_side_is_warned(tmp_path, caplog):
    csv_path = tmp_path / "train.csv"
    _write(
        csv_path,
        [
            _row("img_a.jpg", "person", 0, 0.5, 0.5, 0.4, 0.4),
            _row("img_b.jpg", "car", 2, 0.5, 0.5, 0.1, 0.1),
        ],
    )
    with caplog.at_level(logging.WARNING):
        dataset = ImageClassifierDataset(
            [csv_path], key_map=ImageClassifierDataset.DEFAULT_KEY_MAP,
            class_groups=PERSON_CAR,
            min_side_px=16,
        )
    assert len(dataset) == 1
    assert "训练 id [1] 没有样本" in caplog.text
    text = format_distribution_report(
        {
            "splits": [
                {
                    "title": "训练集",
                    "csv_paths": [str(csv_path)],
                    "classes": training_class_rows(
                        [
                            {"class_id": 0, "class_name": "person", "count": 1, "ratio": 1.0},
                            {"class_id": 1, "class_name": "car", "count": 0, "ratio": 0.0},
                        ]
                    ),
                }
            ]
        }
    )
    assert "class_id" in text and "class_name" in text and "count" in text and "ratio" in text
    header = next(line for line in text.splitlines() if line.strip().startswith("class_id"))
    assert header.split() == ["class_id", "class_name", "count", "ratio"]
    assert "car" in text
    assert "0.000" in text
    assert "短边" not in text


def test_class_groups_report_member_counts(tmp_path):
    csv_path = tmp_path / "age.csv"
    _write(
        csv_path,
        [
            _row(f"img_{index}.jpg", name, class_id, 0.5, 0.5, 0.4, 0.4)
            for index, (class_id, name) in enumerate(
                [(0, "head-age_0"), (1, "head-age_1"), (2, "head-age_2"), (3, "head-age_3"), (4, "other")]
            )
        ],
    )
    dataset = ImageClassifierDataset(
        [csv_path], key_map=ImageClassifierDataset.DEFAULT_KEY_MAP,
        class_groups={0: [0, 1, 3], 1: [2]},
        min_side_px=16,
    )
    assert len(dataset) == 4
    assert dataset.map_class_id_to_class_name[0] == "head-age_0+head-age_1+head-age_3"
    assert dataset.map_class_id_to_class_name[1] == "head-age_2"
    text = format_distribution_report(
        {
            "splits": [
                {
                    "title": "训练集",
                    "csv_paths": [str(csv_path)],
                    "classes": training_class_rows(
                        [
                            {
                                "class_id": 0,
                                "class_name": "head-age_0+head-age_1+head-age_3",
                                "count": 3,
                                "ratio": 0.75,
                            },
                            {"class_id": 1, "class_name": "head-age_2", "count": 1, "ratio": 0.25},
                        ]
                    ),
                }
            ]
        }
    )
    assert "head-age_0+head-age_1+head-age_3" in text
    assert "head-age_2" in text
    assert "原始" not in text


def test_fit_prints_train_and_val_class_tables(tmp_path, capsys):
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    test_csv = tmp_path / "test.csv"
    _write(train_csv, _train_rows())
    _write(
        val_csv,
        [
            _row("img_a.jpg", "person", 0, 0.5, 0.5, 0.5, 0.4),
            _row("img_c.jpg", "car", 2, 0.5, 0.5, 0.3, 0.3),
        ],
    )
    _write(
        test_csv,
        [
            _row("img_c.jpg", "car", 2, 0.5, 0.5, 0.3, 0.3),
            _row("img_d.jpg", "person", 0, 0.5, 0.5, 0.4, 0.4),
        ],
    )
    log_dir = tmp_path / "logs" / "version_0"
    module = ImageClassifierFromDetectBoxDataModule(
        train_csv_paths=[str(train_csv)], key_map=ImageClassifierDataset.DEFAULT_KEY_MAP,
        val_csv_paths=[str(val_csv)],
        test_csv_paths=[str(test_csv)],
        predict_csv_paths=[str(val_csv)],
        transform_train=None,
        transform_val=None,
        class_groups=PERSON_CAR,
        min_side_px=16,
        box_scale=1.2,
        batch_size=2,
        num_workers=0,
    )
    module.trainer = SimpleNamespace(is_global_zero=True, log_dir=str(log_dir))
    module.setup("fit")
    assert module.test_dataset is None
    assert len(module.train_dataset) == 3
    assert len(module.val_dataset) == 2
    text = capsys.readouterr().out
    assert "过滤前" not in text
    assert not (log_dir / "data_distribution.txt").exists()


def test_background_rows_stay_fixed_until_refresh(tmp_path):
    img_path = tmp_path / "a.jpg"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))
    csv_path = tmp_path / "boxes.csv"
    pd.DataFrame(
        [
            {
                "path_img": str(img_path),
                "class_name": "person",
                "class_id": 0,
                "cx": 0.2,
                "cy": 0.2,
                "w": 0.2,
                "h": 0.2,
                "img_w": 64,
                "img_h": 64,
            },
            {
                "path_img": str(img_path),
                "class_name": "dog",
                "class_id": 2,
                "cx": 0.8,
                "cy": 0.8,
                "w": 0.15,
                "h": 0.15,
                "img_w": 64,
                "img_h": 64,
            },
        ]
    ).to_csv(csv_path, index=False)
    random.seed(0)
    dataset = ImageClassifierDataset(
        [csv_path], key_map=ImageClassifierDataset.DEFAULT_KEY_MAP,
        class_groups={0: [0], 1: "background"},
        min_side_px=1,
        background_ratio=1.0,
        background_iou=0.3,
    )
    assert len(dataset) == 2
    assert dataset._exclusion_boxes[str(img_path)].shape[0] == 2
    assert dataset.sample_path_table.iloc[0]["class_name"] == "person"
    assert dataset.sample_path_table.iloc[1]["class_name"] == "background"
    first = dataset[1][0]["img_tv_transformed"]
    second = dataset[1][0]["img_tv_transformed"]
    assert bool((first == second).all())
    before = tuple(dataset.sample_path_table.iloc[1][["cx", "cy", "w", "h"]])
    random.seed(1)
    ImageClassifierModule.on_train_epoch_start(
        SimpleNamespace(trainer=SimpleNamespace(datamodule=SimpleNamespace(train_dataset=dataset)))
    )
    after = tuple(dataset.sample_path_table.iloc[1][["cx", "cy", "w", "h"]])
    assert len(dataset) == 2
    assert dataset.sample_path_table.iloc[0]["class_name"] == "person"
    assert after != before
