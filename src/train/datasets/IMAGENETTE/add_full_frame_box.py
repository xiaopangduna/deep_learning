#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    :   add_full_frame_box.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   扫描 ImageNette 图像，生成带全图框的训练 CSV。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lovely_deep_learning.data_module.image_nette import generate_imagenette_csvs

logger = logging.getLogger(__name__)

_DATASET_DIR = Path(__file__).resolve().parent / "imagenette2-320"


def parse_args() -> argparse.Namespace:
    """解析命令行。默认扫描脚本旁边的 imagenette2-320。"""
    parser = argparse.ArgumentParser(description="扫描 ImageNette 图像，生成带 cx、cy 的 CSV")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_DATASET_DIR,
        help="含 train/ 与 val/ 的目录。CSV 写到它的父目录",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="train.csv、val.csv、predict.csv 已存在时仍重新生成",
    )
    return parser.parse_args()


def main() -> None:
    """生成 train.csv、val.csv、predict.csv。三个都在且未指定 --overwrite 时跳过。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    generate_imagenette_csvs(args.dataset_dir, overwrite=args.overwrite)
    logger.info("CSV 目录：%s", args.dataset_dir.parent)


if __name__ == "__main__":
    main()
