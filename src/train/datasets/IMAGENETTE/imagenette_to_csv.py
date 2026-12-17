#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    :   imagenette_to_csv.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   扫描已解压的 imagenette2-320，生成带全图框的 CSV。不下载、不解压。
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
    parser = argparse.ArgumentParser(description="扫描 imagenette2-320 的 train/、val/，生成 CSV。不解压")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_DATASET_DIR,
        help="已解压的目录，须含 train/ 与 val/。CSV 写到它的父目录",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="train.csv、val.csv、predict.csv 已存在时仍重新生成",
    )
    return parser.parse_args()


def main() -> None:
    """根据已有图像生成 train.csv、val.csv、predict.csv。不下载、不解压。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    generate_imagenette_csvs(args.dataset_dir, overwrite=args.overwrite)
    logger.info("CSV 目录：%s", args.dataset_dir.parent)


if __name__ == "__main__":
    main()
