# -*- coding: utf-8 -*-
"""
@File    :   image_nette.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   ImageNette 数据模块。扫描图像并生成带全图框的 CSV。
"""

import logging
import tarfile
import urllib.request
from pathlib import Path
from typing import List

import pandas as pd
from PIL import Image

from .image_classifier import ImageClassifierDataModule

logger = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_LABELED_COLUMNS = (
    "path_img",
    "class_name",
    "class_id",
    "cx",
    "cy",
    "w",
    "h",
    "img_w",
    "img_h",
)
_PREDICT_COLUMNS = ("path_img", "cx", "cy", "w", "h", "img_w", "img_h")


def generate_imagenette_csvs(dataset_dir, *, overwrite: bool = False) -> None:
    """扫描图像，在 dataset_dir 的父目录写 train、val、predict CSV。

    path_img 相对 CSV 所在目录。train 与 val 含类别列，predict 只有路径和框列，图像来自 val。
    三个 CSV 都在且 overwrite 为 False 时跳过。

    Args:
        dataset_dir: 含 train/、val/ 的 ImageNette 根目录。
        overwrite: 为 True 时重新生成已存在的 CSV。

    Raises:
        FileNotFoundError: dataset_dir、train 或 val 目录不存在。
        ValueError: 某张图像的宽或高不是正数。
    """
    dataset_dir = Path(dataset_dir).expanduser()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"ImageNette dataset_dir 不存在：{dataset_dir}")
    output_dir = dataset_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = [output_dir / name for name in ("train.csv", "val.csv", "predict.csv")]
    if not overwrite and all(path.is_file() for path in csv_paths):
        logger.info("ImageNette CSV 已存在，跳过生成：%s", ", ".join(str(path) for path in csv_paths))
        return
    class_to_idx = _class_name_to_idx(dataset_dir)
    if not (dataset_dir / "val").is_dir():
        raise FileNotFoundError(f"ImageNette val 目录不存在：{dataset_dir / 'val'}")
    tables = (
        (_LABELED_COLUMNS, _split_rows(dataset_dir, "train", class_to_idx, with_label=True)),
        (_LABELED_COLUMNS, _split_rows(dataset_dir, "val", class_to_idx, with_label=True)),
        (_PREDICT_COLUMNS, _split_rows(dataset_dir, "val", class_to_idx, with_label=False)),
    )
    for csv_path, (columns, rows) in zip(csv_paths, tables):
        pd.DataFrame(rows, columns=list(columns)).to_csv(csv_path, index=False)
        logger.info("已写入 %s，%d 行", csv_path, len(rows))


def _class_name_to_idx(dataset_dir: Path) -> dict[str, int]:
    """类别 id 按 train 下文件夹名字典序。"""
    train_dir = dataset_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"ImageNette train 目录不存在：{train_dir}")
    classes = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    return {name: index for index, name in enumerate(classes)}


def _split_rows(dataset_dir: Path, split: str, class_to_idx: dict[str, int], *, with_label: bool) -> list[dict]:
    """扫描一个划分。整张图写成 cx=cy=0.5、w=h=1。"""
    prefix = dataset_dir.name
    rows: list[dict] = []
    for class_name, class_id in class_to_idx.items():
        folder = dataset_dir / split / class_name
        if not folder.is_dir():
            continue
        for image_path in folder.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            width, height = _image_wh(image_path)
            row = {
                "path_img": f"{prefix}/{split}/{class_name}/{image_path.name}",
                "cx": 0.5,
                "cy": 0.5,
                "w": 1,
                "h": 1,
                "img_w": width,
                "img_h": height,
            }
            if with_label:
                row["class_name"] = class_name
                row["class_id"] = class_id
            rows.append(row)
    return rows


def _image_wh(path: Path) -> tuple[int, int]:
    """只读文件头，返回图像的像素宽高。"""
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"图像尺寸无效：{path}")
    return int(width), int(height)


class ImageNetteDataModule(ImageClassifierDataModule):
    """下载 ImageNette 2-320，生成带全图框的 CSV，再沿用图像分类流程。

    prepare_data 在 dataset_dir 不存在时下载并解压，然后在其父目录写三个 CSV。
    类别 id 按 train 下文件夹名字典序。整张图写成 cx=cy=0.5、w=h=1。

    Methods:
        prepare_data: 下载、解压，并生成或跳过 CSV。

    Attributes:
        dataset_dir: 含 train/、val/ 的 ImageNette 根目录。

    Note:
        path_img 相对 CSV 所在目录，形如 imagenette2-320/train/...。
        三个 CSV 都在则跳过生成。tar 下载到 dataset_dir 的父目录。
        key_map 必须包含框列。整图默认 min_side_px 为 0、background_ratio 为 0。
    """

    def __init__(
        self,
        train_csv_paths: List[str],
        val_csv_paths: List[str],
        test_csv_paths: List[str],
        predict_csv_paths: List[str],
        transform_train,
        transform_val,
        transform_test=None,
        transform_predict=None,
        batch_size: int = 32,
        num_workers: int = 4,
        key_map=None,
        predict_key_map=None,
        norm_mean=None,
        norm_std=None,
        class_groups=None,
        box_scale: float = 1.2,
        min_side_px: float = 0.0,
        background_ratio: float = 0.0,
        background_iou: float = 0.3,
        dataset_dir="datasets/IMAGENETTE/imagenette2-320",
    ) -> None:
        """记下分类配置和 ImageNette 根目录。

        Args:
            train_csv_paths: 训练集 CSV。须与 prepare_data 写出的位置一致。
            val_csv_paths: 验证集 CSV。
            test_csv_paths: 测试集 CSV。
            predict_csv_paths: 预测集 CSV。
            transform_train: 训练集变换。
            transform_val: 验证集变换。
            transform_test: 测试集变换。None 时沿用 transform_val。
            transform_predict: 预测集变换。None 时沿用 transform_val。
            batch_size: 各 DataLoader 的 batch。
            num_workers: DataLoader 的 worker 数。
            key_map: 列名映射，必须包含框列。整图框是 cx=cy=0.5、w=h=1。
            predict_key_map: 预测表列名映射。None 时沿用 key_map。
            norm_mean: 可视化反归一化的均值。
            norm_std: 可视化反归一化的方差。
            class_groups: 训练 id 到原始 class_id。None 表示全部训练。
            box_scale: 裁剪前按中心外扩的倍数。
            min_side_px: 短边小于该像素的框丢掉。整图默认 0。
            background_ratio: 训练集背景块比例。整图默认 0。
            background_iou: 背景块与禁区的重叠达到该值则重抽。
            dataset_dir: 含 train/、val/ 的根目录。tar 和 CSV 写在其父目录。
        """
        super().__init__(
            key_map=key_map,
            predict_key_map=predict_key_map,
            norm_mean=norm_mean,
            norm_std=norm_std,
            class_groups=class_groups,
            box_scale=box_scale,
            min_side_px=min_side_px,
            background_ratio=background_ratio,
            background_iou=background_iou,
            train_csv_paths=train_csv_paths,
            val_csv_paths=val_csv_paths,
            test_csv_paths=test_csv_paths,
            predict_csv_paths=predict_csv_paths,
            transform_train=transform_train,
            transform_val=transform_val,
            transform_test=transform_test,
            transform_predict=transform_predict,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self.dataset_dir = Path(dataset_dir)

    def prepare_data(self) -> None:
        """下载并解压 ImageNette 2-320，再生成 CSV。目录已在则跳过下载。

        Raises:
            FileNotFoundError: 解压后的 train 或 val 目录不存在。
            ValueError: 某张图像的宽或高不是正数。
        """
        parent_dir = self.dataset_dir.parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        imagenette_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
        imagenette_tar = parent_dir / "imagenette2-320.tgz"
        if not self.dataset_dir.exists():
            logger.info("下载 ImageNette 到 %s", imagenette_tar)
            urllib.request.urlretrieve(imagenette_url, str(imagenette_tar))
            logger.info("解压 %s", imagenette_tar)
            with tarfile.open(imagenette_tar, "r:gz") as tar:
                tar.extractall(path=str(parent_dir))
            logger.info("ImageNette 下载并解压完成")
        else:
            logger.info("ImageNette 已存在，跳过下载")
        generate_imagenette_csvs(self.dataset_dir)
