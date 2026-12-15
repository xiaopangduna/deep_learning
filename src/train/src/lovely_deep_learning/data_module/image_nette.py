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
from pathlib import Path
from typing import List

import urllib.request
import tarfile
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


def _image_wh(path: Path) -> tuple[int, int]:
    """返回图像的像素宽高。只读文件头。"""
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"图像尺寸无效：{path}")
    return int(width), int(height)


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


def generate_imagenette_csvs(dataset_dir, *, overwrite: bool = False) -> None:
    """扫描图像，在 ``dataset_dir`` 的父目录写 train、val、predict CSV。

    ``path_img`` 相对 CSV 所在目录。train 与 val 含类别列，predict 只有路径和框列，图像来自 val。
    三个 CSV 都在且 ``overwrite`` 为 False 时跳过。

    Args:
        dataset_dir: 含 ``train/``、``val/`` 的 ImageNette 根目录。
        overwrite: 为 True 时重新生成已存在的 CSV。

    Raises:
        FileNotFoundError: ``dataset_dir``、train 或 val 目录不存在。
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


class ImageNetteDataModule(ImageClassifierDataModule):
    """ImageNette 2-320：下载数据、生成 CSV，并沿用图像分类 DataModule 的训练 / 验证 / 测试 / 预测流程。

    使用顺序
    --------
    1. 构造时传入 ``dataset_dir`` 以及各阶段 CSV 路径、``transform_*``、``key_map`` 等（见下方参数）。
    2. ``trainer.fit`` 之前 Lightning 会调用 ``prepare_data``：若 ``dataset_dir`` 不存在则下载并解压，
       然后在 ``dataset_dir.parent`` 下写入 train/val/predict 三个 CSV。类别 id 按 ``train`` 下文件夹名字典序分配。
       整张图写成 ``cx=cy=0.5``、``w=h=1``，``img_w`` 与 ``img_h`` 读图像文件。三个 CSV 都在则跳过生成。
    3. ``setup`` 由父类完成，按 CSV 构建 ``ImageClassifierDataset``。

    路径约定
    --------
    - ``dataset_dir`` 默认为 ``datasets/IMAGENETTE/imagenette2-320``，即内含 ``train/``、``val/``
      类别子目录的根目录（与 fast.ai 发布的目录结构一致）。
    - 生成的 CSV 中 ``path_img`` 为相对路径（如 ``imagenette2-320/train/...``），相对 **CSV 文件所在目录**
      解析；因此 YAML 里 ``train_csv_paths`` 等应列为 ``datasets/IMAGENETTE/train.csv`` 这类与解压布局
      一致的路径。

    构造参数见 ``__init__``（显式列出 ``BaseDataModule`` / ``ImageClassifierDataModule`` 的全部字段，
    便于类型检查与 IDE 补全）。类别 id 按 ``train`` 下类别文件夹名字典序分配。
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
    ):
        """
        Parameters
        ----------
        train_csv_paths, val_csv_paths, test_csv_paths, predict_csv_paths
            各阶段 CSV 路径列表；须与 ``prepare_data`` 生成文件位置一致。详见 ``BaseDataModule``。
        transform_train, transform_val
            训练、验证集变换。详见 ``BaseDataModule``。
        transform_test, transform_predict
            测试、预测变换；默认 ``None`` 时父类回退为 ``transform_val``。
        batch_size, num_workers
            各 ``DataLoader`` 批量与 worker 数。
        key_map, predict_key_map, norm_mean, norm_std, class_groups
            图像分类 DataModule 与 Dataset 共用配置；语义见 ``ImageClassifierDataModule``。
            ``key_map`` 必须包含框列。整图 CSV 的框是 ``cx=cy=0.5``、``w=h=1``。
        box_scale, min_side_px, background_ratio, background_iou
            裁剪和背景参数。整图默认 ``min_side_px=0``、``background_ratio=0``。
        dataset_dir : str or pathlib.Path
            ImageNette 解压后的根目录（含 ``train/``、``val/``）。tar 下载至其父目录，CSV 亦写在父目录下。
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

    def prepare_data(self):
        """下载并解压 ImageNette 2-320（若 ``dataset_dir`` 尚不存在），再生成或跳过已存在的 CSV。

        解压目录为 ``dataset_dir`` 的父目录；``self.dataset_dir`` 指向含 ``train``/``val`` 的数据根。
        """
        parent_dir = self.dataset_dir.parent
        parent_dir.mkdir(parents=True, exist_ok=True)

        imagenette_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
        imagenette_tar = parent_dir / "imagenette2-320.tgz"

        if not self.dataset_dir.exists():
            print(f"Downloading ImageNette dataset to {imagenette_tar} ...")
            urllib.request.urlretrieve(imagenette_url, str(imagenette_tar))

            print(f"Extracting {imagenette_tar} ...")
            with tarfile.open(imagenette_tar, "r:gz") as tar:
                tar.extractall(path=str(parent_dir))  # 解压到父目录

            print("Download and extraction complete.")
        else:
            print("ImageNette dataset already exists, skipping download.")

        generate_imagenette_csvs(self.dataset_dir)
