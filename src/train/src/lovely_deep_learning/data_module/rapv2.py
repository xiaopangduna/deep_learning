# -*- coding: utf-8 -*-
"""
@File    :   rapv2.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   RAP v2 属性表转 CSV。不下载图像。
"""

from __future__ import annotations

import logging
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from lovely_deep_learning.data_module.lfwa import attribute_column

logger = logging.getLogger(__name__)

_RELEASE_IMAGE_COUNT = 84_928
_RELEASE_FEMAL_UNKNOWN = 161
RAPV2_IMAGE_COUNT = _RELEASE_IMAGE_COUNT
RAPV2_ATTR_COUNT = 54
RAPV2_EXPAND_COUNT = 44
RAPV2_SPLIT_COUNT = 5
RAPV2_SPLIT_COUNTS = {"train": 50_957, "val": 16_986, "test": 16_985}
RAPV2_ANNOTATION_NAME = "rapv2_expand.pkl"
RAPV2_IMAGE_DIR = "RAP_dataset"
RAPV2_GENDER_ATTR = "Femal"
RAPV2_UNKNOWN_LABEL = 2
RAPV2_FEMAL_UNKNOWN = _RELEASE_FEMAL_UNKNOWN
RAPV2_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RAPV2_CLASS_NAME = "person"
RAPV2_CLASS_ID = 0
_CSV_STEMS = ("train", "val", "test")


def generate_rapv2_csvs(
    dataset_dir,
    *,
    overwrite: bool = False,
    split_index: int = 0,
) -> Path:
    """写出 train.csv、val.csv、test.csv。

    每张表先放 54 个实验属性，再放 44 个颜色和遮挡属性。path_img 相对返回的数据目录。
    每一行的 class_name 是 person，class_id 是 0。框是整张图。
    三个 CSV 都在且 overwrite 为 False 时跳过写入，但仍检查 pkl 和这一组划分。
    换划分时要加 overwrite，文件名里不带组号。

    Args:
        dataset_dir: 含 rapv2_expand.pkl 和 RAP_dataset/ 的目录。
        overwrite: 为 True 时重新生成已存在的 CSV。
        split_index: 使用 pkl 里的第几组划分，从 0 到 4。

    Returns:
        实际写入的数据目录。

    Raises:
        FileNotFoundError: 找不到 pkl 或行人图。
        RuntimeError: 划分、属性或标签形状不合法。
    """
    root = Path(dataset_dir).expanduser().resolve()
    annotation = load_rapv2_annotation(root / RAPV2_ANNOTATION_NAME)
    grouped = split_indexes(annotation["partition"], annotation["image_count"], split_index)
    outputs = _csv_paths(root)
    if not overwrite and all(path.is_file() for path in outputs.values()):
        logger.info("RAP v2 CSV 已在，跳过生成:")
        for path in outputs.values():
            logger.info(f"  - {path}")
        return root

    columns = annotation["attr_columns"] + annotation["expand_columns"]
    if len(columns) != len(set(columns)):
        raise RuntimeError("实验属性和颜色、遮挡属性的列名重复")
    label = np.concatenate([annotation["label"], annotation["expand_label"]], axis=0)
    sizes = _image_sizes(root, annotation["filenames"])
    _write_split_csvs(root, annotation["filenames"], sizes, columns, label, grouped)
    return root


def load_rapv2_annotation(path: Path) -> dict:
    """读取 rapv2_expand.pkl。

    返回文件名、两组属性列名，以及形状为 (属性, 图像) 的 0/1 标签。
    2 只允许出现在 Femal，并改成 0。

    Args:
        path: rapv2_expand.pkl。

    Returns:
        文件名、属性列、标签和划分。

    Raises:
        FileNotFoundError: 文件不存在。
        RuntimeError: 字段缺失、张数不对，或标签里出现了不该有的 2。
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 {path}。v2 标注放 OpenPAR 的 rapv2_expand.pkl。"
            "目录里的 RAP_annotation.zip 是 RAP v1。"
        )
    payload = _load_pickle(path)
    filenames = _filenames(payload, path)
    attr_names = _name_list(payload, "attr_name", RAPV2_ATTR_COUNT, path)
    expand_names = _phrase_list(payload, RAPV2_EXPAND_COUNT, path)
    label = _binary_label(
        payload,
        "label",
        filenames,
        attr_names,
        path,
        allow_unknown_on=RAPV2_GENDER_ATTR,
    )
    expand_label = _binary_label(
        payload,
        "expand_label",
        filenames,
        expand_names,
        path,
        allow_unknown_on=None,
    )
    partition = payload.get("partition")
    if not isinstance(partition, dict):
        raise RuntimeError(f"{path} 缺少 partition")
    return {
        "filenames": filenames,
        "attr_columns": _columns(attr_names, path),
        "expand_columns": _columns(expand_names, path),
        "label": label,
        "expand_label": expand_label,
        "partition": partition,
        "image_count": len(filenames),
    }


def split_indexes(
    partition: dict,
    image_count: int,
    split_index: int,
) -> dict[str, np.ndarray]:
    """取出一组划分的图像下标。三组互斥，并且盖住全部图像。

    Args:
        partition: pkl 里的 partition。
        image_count: 图像总数。
        split_index: 使用第几组，从 0 到 4。

    Returns:
        train、val、test 到图像下标。

    Raises:
        RuntimeError: 组号越界、某一组张数不对、下标重复，或三组没有正好盖住全部图像。
    """
    if split_index < 0 or split_index >= RAPV2_SPLIT_COUNT:
        raise RuntimeError(
            f"split_index 应在 0 到 {RAPV2_SPLIT_COUNT - 1} 之间，收到 {split_index}"
        )
    indexes: dict[str, np.ndarray] = {}
    pieces: list[np.ndarray] = []
    for stem, expected in RAPV2_SPLIT_COUNTS.items():
        raw = partition.get(stem)
        if not isinstance(raw, (list, tuple)) or len(raw) != RAPV2_SPLIT_COUNT:
            raise RuntimeError(f"partition[{stem!r}] 应有 {RAPV2_SPLIT_COUNT} 组下标")
        index = np.asarray(raw[split_index], dtype=np.int64).reshape(-1)
        if index.size != expected:
            raise RuntimeError(f"{stem} 应有 {expected} 张，收到 {index.size} 张")
        if index.size and (int(index.min()) < 0 or int(index.max()) >= image_count):
            raise RuntimeError(f"{stem} 的图像下标超出 0 到 {image_count - 1}")
        if len(set(index.tolist())) != index.size:
            raise RuntimeError(f"{stem} 的图像下标重复")
        indexes[stem] = index
        pieces.append(index)
    covered = np.concatenate(pieces) if pieces else np.array([], dtype=np.int64)
    if covered.size != image_count or len(set(covered.tolist())) != image_count:
        raise RuntimeError("训练、验证、测试没有正好盖住全部图像")
    return indexes


def png_size(path: Path) -> tuple[int, int]:
    """读 PNG 的 IHDR 宽高，不解码像素。

    Args:
        path: PNG 文件。

    Returns:
        (宽, 高)。

    Raises:
        RuntimeError: 不是 PNG，或读不到合法宽高。
    """
    with path.open("rb") as handle:
        if handle.read(8) != RAPV2_PNG_SIGNATURE:
            raise RuntimeError(f"不是 PNG: {path}")
        length_bytes = handle.read(4)
        tag = handle.read(4)
        payload = handle.read(8)
    if tag != b"IHDR" or len(length_bytes) < 4 or len(payload) < 8:
        raise RuntimeError(f"PNG 读不到宽高: {path}")
    width = int.from_bytes(payload[:4], "big")
    height = int.from_bytes(payload[4:8], "big")
    if width <= 0 or height <= 0:
        raise RuntimeError(f"PNG 宽高非法: {path}")
    return width, height


def image_relpath(filename: str) -> str:
    """把不带目录的 png 文件名收成 RAP_dataset/ 下的相对路径。

    Args:
        filename: 不带目录的 png 文件名。

    Returns:
        RAP_dataset/<文件名>。

    Raises:
        RuntimeError: 文件名带目录，或不是 png。
    """
    name = Path(filename).name
    if name != filename or Path(name).suffix.lower() != ".png":
        raise RuntimeError(f"图像名应为不带目录的 png，收到 {filename!r}")
    return f"{RAPV2_IMAGE_DIR}/{name}"


def _load_pickle(path: Path):
    """读 pkl。没有 easydict 时用普通 dict 接住 EasyDict。"""
    _install_easydict()
    with path.open("rb") as handle:
        try:
            return pickle.load(handle)
        except Exception as exc:
            raise RuntimeError(f"无法读取 {path}: {exc}") from exc


class _EasyDict(dict):
    """没有安装 easydict 时，用来接住 pkl 里的 EasyDict。"""


def _install_easydict() -> None:
    """没有装 easydict 时，用普通 dict 接住 pkl 里的 EasyDict。"""
    module = sys.modules.get("easydict")
    if module is not None and hasattr(module, "EasyDict"):
        return
    module = types.ModuleType("easydict")
    _EasyDict.__module__ = "easydict"
    _EasyDict.__qualname__ = "EasyDict"
    module.EasyDict = _EasyDict
    sys.modules["easydict"] = module


def _filenames(payload, path: Path) -> list[str]:
    """取出图像名，并核对张数和文件名。"""
    stored = payload.get("image_name")
    if stored is None:
        raise RuntimeError(f"{path} 缺少 image_name")
    filenames = [str(name) for name in stored]
    if len(filenames) != RAPV2_IMAGE_COUNT:
        raise RuntimeError(f"{path} 应有 {RAPV2_IMAGE_COUNT} 张图，收到 {len(filenames)} 张")
    if len(filenames) != len(set(filenames)):
        raise RuntimeError(f"{path} 图像名重复")
    for name in filenames:
        image_relpath(name)
    return filenames


def _name_list(payload, key: str, expected: int, path: Path) -> list[str]:
    """取出指定个数、互不重复的名字列表。"""
    raw = payload.get(key)
    if raw is None:
        raise RuntimeError(f"{path} 缺少 {key}")
    names = [str(name) for name in raw]
    if len(names) != expected:
        raise RuntimeError(f"{path} 的 {key} 应有 {expected} 个，收到 {len(names)} 个")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path} 的 {key} 有重复名字")
    return names


def _phrase_list(payload, expected: int, path: Path) -> list[str]:
    """扩展属性用英文短语做列名。pkl 里的 expand_attr_name 和短语对不上，短语本身是齐的。"""
    raw = payload.get("expand_attributes")
    if raw is None:
        raise RuntimeError(f"{path} 缺少 expand_attributes")
    names = [str(name) for name in raw]
    if len(names) != expected:
        raise RuntimeError(f"{path} 的扩展属性应有 {expected} 个，收到 {len(names)} 个")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path} 的扩展属性名重复")
    return names


def _binary_label(
    payload,
    key: str,
    filenames: list[str],
    names: list[str],
    path: Path,
    *,
    allow_unknown_on: str | None,
) -> np.ndarray:
    """把标签收成 0/1。2 只允许出现在指定属性上，并改成 0。"""
    raw = payload.get(key)
    if raw is None:
        raise RuntimeError(f"{path} 缺少 {key}")
    label = np.asarray(raw)
    expected = (len(filenames), len(names))
    if label.shape != expected:
        raise RuntimeError(f"{path} 的 {key} 形状是 {label.shape}，期望 {expected}")
    if not np.isin(label, (0, 1, RAPV2_UNKNOWN_LABEL)).all():
        raise RuntimeError(f"{path} 的 {key} 只能是 0、1 或 2")
    unknown = label == RAPV2_UNKNOWN_LABEL
    allowed = np.zeros(len(names), dtype=bool)
    if allow_unknown_on is not None:
        if allow_unknown_on not in names:
            raise RuntimeError(f"{path} 缺少属性 {allow_unknown_on}")
        allowed[names.index(allow_unknown_on)] = True
        if len(filenames) == _RELEASE_IMAGE_COUNT:
            found = int(unknown[:, names.index(allow_unknown_on)].sum())
            if found != _RELEASE_FEMAL_UNKNOWN:
                raise RuntimeError(
                    f"{allow_unknown_on} 的不确定标注应有 {_RELEASE_FEMAL_UNKNOWN} 个，收到 {found} 个"
                )
    bad = [names[index] for index in range(len(names)) if unknown[:, index].any() and not allowed[index]]
    if bad:
        raise RuntimeError(f"{path} 的 {key} 里这些属性出现了 2: {bad}")
    binary = np.array(label, dtype=np.int64, copy=True)
    binary[unknown] = 0
    return binary.T


def _columns(names: list[str], path: Path) -> list[str]:
    """把属性名收成互不重复的 attr_ 列名。"""
    columns = [attribute_column(name) for name in names]
    if len(columns) != len(set(columns)):
        raise RuntimeError(f"{path} 属性列名重复")
    return columns


def _csv_paths(root: Path) -> dict[str, Path]:
    """返回 train、val、test 三个 CSV 路径。"""
    return {stem: root / f"{stem}.csv" for stem in _CSV_STEMS}


def _image_sizes(root: Path, filenames: list[str]) -> list[tuple[int, int]]:
    """读行人 PNG 宽高，缺文件则报错，每约 10% 记一条进度。"""
    sizes: list[tuple[int, int]] = []
    step = max(len(filenames) // 10, 1)
    for index, filename in enumerate(filenames):
        path = root / image_relpath(filename)
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到行人图: {path}。先把 RAP_dataset.zip 解到 {root / RAPV2_IMAGE_DIR}。"
            )
        sizes.append(png_size(path))
        done = index + 1
        if done == len(filenames) or done % step == 0:
            logger.info(f"  读取 PNG 宽高 {done}/{len(filenames)}")
    return sizes


def _write_split_csvs(
    root: Path,
    filenames: list[str],
    sizes: list[tuple[int, int]],
    columns: list[str],
    label: np.ndarray,
    grouped: dict[str, np.ndarray],
) -> None:
    """按划分写出三份 CSV，并记下每个文件的行数。"""
    for stem, index in grouped.items():
        dest = root / f"{stem}.csv"
        _write_attribute_csv(dest, filenames, sizes, columns, label, index)
        logger.info(f"写出 {dest}，{len(index)} 行")


def _write_attribute_csv(
    dest: Path,
    filenames: list[str],
    sizes: list[tuple[int, int]],
    columns: list[str],
    label: np.ndarray,
    index: np.ndarray,
) -> None:
    """把一个划分写成整图框的属性 CSV。"""
    chosen = index.tolist()
    frame = pd.DataFrame(
        {
            "path_img": [image_relpath(filenames[i]) for i in chosen],
            "class_name": RAPV2_CLASS_NAME,
            "class_id": RAPV2_CLASS_ID,
            "cx": "0.5",
            "cy": "0.5",
            "w": "1",
            "h": "1",
            "img_w": [sizes[i][0] for i in chosen],
            "img_h": [sizes[i][1] for i in chosen],
        }
    )
    for column_index, column in enumerate(columns):
        frame[column] = label[column_index, index]
    frame.to_csv(dest, index=False)
