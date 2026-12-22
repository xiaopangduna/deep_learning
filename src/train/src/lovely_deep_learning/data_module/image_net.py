# -*- coding: utf-8 -*-
"""
@File    :   image_net.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按 ILSVRC 列表生成带全图框的 ImageNet 分类 CSV。不下载整库。
"""

import logging
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import pandas as pd

from ..utils.image import image_file_wh
from .image_classifier import ImageClassifierDataModule

logger = logging.getLogger(__name__)

_REL_DATA = Path("ILSVRC/Data/CLS-LOC")
_REL_ANN = Path("ILSVRC/Annotations/CLS-LOC")
_REL_SETS = Path("ILSVRC/ImageSets/CLS-LOC")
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
_FULL_FRAME = {"cx": 0.5, "cy": 0.5, "w": 1, "h": 1}
_PLACEHOLDER_WH = (1, 1)
_WH_WORKERS = 16


def generate_imagenet_csvs(dataset_dir, *, overwrite: bool = False) -> None:
    """按 ImageSets 和 val XML 在 dataset_dir 下写 train、val、test、predict CSV。

    整张图写成 cx=cy=0.5、w=h=1。图像已解开时读文件头写 img_w、img_h。
    dataset_dir/ILSVRC 可以是软链接。path_img 仍相对 dataset_dir。
    四个 CSV 都在且 overwrite 为 False 时跳过写入，但仍检查 ImageSets 和 val 标注。

    Args:
        dataset_dir: 含 ILSVRC/ 的目录。CSV 写在这一层。
        overwrite: 为 True 时重新生成已存在的 CSV。

    Raises:
        FileNotFoundError: dataset_dir 不存在。
        FileNotFoundError: ILSVRC 软链接断开。
        FileNotFoundError: 缺少 val 标注目录或 ImageSets 文件。
    """
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ImageNet dataset_dir not found: {root}")
    _check_ilsvrc_link(root)
    _require_imagenet_metadata(root)
    csv_paths = _imagenet_csv_paths(root)
    if not overwrite and all(path.exists() for path in csv_paths):
        _log_imagenet_csvs("已存在，跳过生成", csv_paths)
        return

    sets_dir = root / _REL_SETS
    synset_to_idx = _class_synset_to_idx(sets_dir / "train_cls.txt")
    train_rows = _with_full_frame_boxes(root, _train_rows(sets_dir / "train_cls.txt", synset_to_idx))
    val_rows, skipped_val = _val_rows(sets_dir / "val.txt", root / _REL_ANN / "val", synset_to_idx)
    if skipped_val:
        logger.warning("跳过 %d 条 val（XML 缺失、解析失败或未知 synset）", skipped_val)
    val_rows = _with_full_frame_boxes(root, val_rows)
    test_rows = _with_full_frame_boxes(root, _test_rows(sets_dir / "test.txt"))
    _write_imagenet_tables(csv_paths, train_rows, val_rows, test_rows)
    counts = (len(train_rows), len(val_rows), len(test_rows), len(test_rows))
    _log_imagenet_csvs("已写入", csv_paths, counts)


def _imagenet_csv_paths(root: Path) -> tuple[Path, Path, Path, Path]:
    """返回 train、val、test、predict 四个 CSV 路径。"""
    return (
        root / "train.csv",
        root / "val.csv",
        root / "test.csv",
        root / "predict.csv",
    )


def _log_imagenet_csvs(action: str, csv_paths: tuple[Path, ...], counts: tuple[int, ...] | None = None) -> None:
    """记下四份 CSV 是跳过还是写入。"""
    if counts is None:
        detail = ", ".join(str(path) for path in csv_paths)
        logger.info("ImageNet CSV %s：%s", action, detail)
        return
    for path, count in zip(csv_paths, counts):
        logger.info("%s %s，%d 行", action, path, count)


def _train_rows(train_cls_txt: Path, synset_to_idx: dict[str, int]) -> list[dict]:
    """按 train_cls.txt 写训练行。未知 synset 跳过。"""
    rows = []
    with open(train_cls_txt, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rel, _ = line.split(None, 1)
            synset, _, _ = rel.partition("/")
            if synset not in synset_to_idx:
                continue
            rows.append(
                {
                    "path_img": f"{_REL_DATA.as_posix()}/train/{rel}.JPEG",
                    "class_name": synset,
                    "class_id": synset_to_idx[synset],
                }
            )
    return rows


def _val_rows(val_txt: Path, val_ann_dir: Path, synset_to_idx: dict[str, int]) -> tuple[list[dict], int]:
    """按 val.txt 和 XML 写验证行，并返回跳过的条数。"""
    rows = []
    skipped = 0
    with open(val_txt, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stem, _ = line.split(None, 1)
            synset = _first_synset_from_val_xml(val_ann_dir / f"{stem}.xml")
            if synset is None or synset not in synset_to_idx:
                skipped += 1
                continue
            rows.append(
                {
                    "path_img": f"{_REL_DATA.as_posix()}/val/{stem}.JPEG",
                    "class_name": synset,
                    "class_id": synset_to_idx[synset],
                }
            )
    return rows, skipped


def _test_rows(test_txt: Path) -> list[dict]:
    """按 test.txt 写只有 path_img 的行。预测表用同一份。"""
    rows = []
    with open(test_txt, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stem, _ = line.split(None, 1)
            rows.append({"path_img": f"{_REL_DATA.as_posix()}/test/{stem}.JPEG"})
    return rows


def _write_imagenet_tables(
    csv_paths: tuple[Path, Path, Path, Path],
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
) -> None:
    """把四份表写到磁盘。test 和 predict 带全图框，没有类别列。"""
    train_csv, val_csv, test_csv, predict_csv = csv_paths
    pd.DataFrame(train_rows, columns=list(_LABELED_COLUMNS)).to_csv(train_csv, index=False)
    pd.DataFrame(val_rows, columns=list(_LABELED_COLUMNS)).to_csv(val_csv, index=False)
    pd.DataFrame(test_rows, columns=list(_PREDICT_COLUMNS)).to_csv(test_csv, index=False)
    pd.DataFrame(test_rows, columns=list(_PREDICT_COLUMNS)).to_csv(predict_csv, index=False)


def _with_full_frame_boxes(root: Path, rows: list[dict]) -> list[dict]:
    """给每行补上整图框。图像在时读文件头宽高，否则写占位宽高。"""
    if not rows:
        return rows
    sizes = _read_image_sizes([root / row["path_img"] for row in rows])
    boxed = []
    for row, (width, height) in zip(rows, sizes):
        item = dict(row)
        item.update(_FULL_FRAME)
        item["img_w"] = width
        item["img_h"] = height
        boxed.append(item)
    return boxed


def _read_image_sizes(paths: list[Path]) -> list[tuple[int, int]]:
    """并行读取图像宽高。打不开时返回占位宽高。"""
    workers = min(_WH_WORKERS, max(1, len(paths)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_image_wh_or_placeholder, paths, chunksize=256))


def _image_wh_or_placeholder(path: Path) -> tuple[int, int]:
    """读一张图转正后的宽高。文件不存在或解不开时用占位值。"""
    size = image_file_wh(str(path))
    return _PLACEHOLDER_WH if size is None else size


def _check_ilsvrc_link(root: Path) -> None:
    """断掉的 ILSVRC 软链接直接报错，完好时记下指向。"""
    ilsvrc = root / "ILSVRC"
    if not ilsvrc.is_symlink():
        return
    link = os.readlink(ilsvrc)
    if not ilsvrc.exists():
        raise FileNotFoundError(f"ImageNet ILSVRC symlink is broken: {ilsvrc} -> {link}")
    logger.info("ImageNet: ILSVRC -> %s", ilsvrc.resolve())


def _require_imagenet_metadata(root: Path) -> None:
    """检查 val 标注目录和三份 ImageSets，缺一则报错。"""
    ann_dir = root / _REL_ANN / "val"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"ImageNet val annotation directory not found: {ann_dir}")
    for name in ("train_cls.txt", "val.txt", "test.txt"):
        path = root / _REL_SETS / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing ImageSets file: {path}")


def _class_synset_to_idx(train_cls_txt: Path) -> dict[str, int]:
    """class_id 取 train_cls.txt 中 synset 的字典序，不列出图片目录。"""
    synsets: set[str] = set()
    with open(train_cls_txt, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rel = line.split(None, 1)[0]
            synset, _, _ = rel.partition("/")
            if synset:
                synsets.add(synset)
    return {name: index for index, name in enumerate(sorted(synsets))}


def _first_synset_from_val_xml(xml_path: Path) -> str | None:
    """读 XML 里第一个物体名，文件坏了或没有名字时返回 None。"""
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        return None
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is not None and name_el.text:
            return name_el.text.strip()
    return None


class ImageNetDataModule(ImageClassifierDataModule):
    """用本地 ILSVRC 生成分类 CSV，再沿用图像分类流程。不下载整库。

    prepare_data 调用 generate_imagenet_csvs。synset id 按 train_cls.txt 的字典序。
    类别名在 setup 里从带标签的 CSV 推导。

    Methods:
        prepare_data: 根据本地标注和 ImageSets 生成 CSV。

    Attributes:
        dataset_dir: 含压缩包、ILSVRC/ 和 CSV 的目录。

    Note:
        生成 CSV 需要 ILSVRC/Annotations/CLS-LOC/val/*.xml，以及
        ImageSets/CLS-LOC 下的 train_cls.txt、val.txt、test.txt。
        图片目录可以还没解压。path_img 仍写成 ILSVRC/Data/CLS-LOC/...。
        整张图写成 cx=cy=0.5、w=h=1。图像已解开时 img_w、img_h 来自文件头。
        train.csv、val.csv 带类别列。test.csv 和 predict.csv 没有类别列，来自 test.txt。
        key_map 必须包含框列。整图默认 min_side_px 为 0、background_ratio 为 0。
    """

    _REL_DATA = _REL_DATA
    _REL_ANN = _REL_ANN
    _REL_SETS = _REL_SETS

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
        prefetch_factor: int = 4,
        persistent_workers: bool = False,
        key_map=None,
        predict_key_map=None,
        norm_mean=None,
        norm_std=None,
        class_groups=None,
        box_scale: float = 1.0,
        min_side_px: float = 0.0,
        background_ratio: float = 0.0,
        background_iou: float = 0.3,
        dataset_dir="datasets/IMAGENET/imagenet",
    ) -> None:
        """记下分类配置和 ImageNet 根目录。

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
            key_map: 列名映射，必须包含框列。
            predict_key_map: 预测表列名映射。None 时沿用 key_map。
            norm_mean: 可视化反归一化的均值。
            norm_std: 可视化反归一化的方差。
            class_groups: 训练 id 到原始 class_id。None 表示全部训练。
            box_scale: 裁剪前按中心外扩的倍数。
            min_side_px: 短边小于该像素的框丢掉。整图默认 0。
            background_ratio: 训练集背景块比例。整图默认 0。
            background_iou: 背景块与禁区的重叠达到该值则重抽。
            dataset_dir: 含 ILSVRC/ 和 CSV 的目录。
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
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        )
        self.dataset_dir = Path(dataset_dir)

    def prepare_data(self) -> None:
        """根据本地 ILSVRC 生成 CSV。不下载整库。

        Raises:
            FileNotFoundError: dataset_dir 不存在，或标注、ImageSets 缺失。
            FileNotFoundError: ILSVRC 软链接断开。
        """
        generate_imagenet_csvs(self.dataset_dir)
