"""CelebA 属性文本转 CSV。

标注在 ``Anno/``、``Eval/``。对齐 JPEG 在 ``Img/img_align_celeba/``，
官方划分写成 ``train.csv`` / ``val.csv`` / ``test.csv``，框是整张图。
原图在 ``Img/img_celeba/img_celeba/``，框在 ``Anno/list_bbox_celeba.txt``，
写成 ``wild_train.csv`` / ``wild_val.csv`` / ``wild_test.csv``。
属性取值 ``1`` / ``-1`` 写成 ``1`` / ``0``。DataModule 用现成的
``AttributeFromDetectBoxDataModule``，本模块不下载。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lovely_deep_learning.data_module.lfwa import attribute_column, jpeg_size

CELEBA_IMAGE_COUNT = 202_599
CELEBA_ATTR_COUNT = 40
CELEBA_IDENTITY_COUNT = 10_177
CELEBA_SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}
CELEBA_SPLIT_COUNTS = {"train": 162_770, "val": 19_867, "test": 19_962}
CELEBA_ATTR_FILE = Path("Anno/list_attr_celeba.txt")
CELEBA_PARTITION_FILE = Path("Eval/list_eval_partition.txt")
CELEBA_IDENTITY_FILE = Path("Anno/identity_CelebA.txt")
CELEBA_IMAGE_DIR = Path("Img/img_align_celeba")
CELEBA_IMAGE_SIZE = (178, 218)
CELEBA_BBOX_FILE = Path("Anno/list_bbox_celeba.txt")
CELEBA_WILD_IMAGE_DIR = Path("Img/img_celeba/img_celeba")
CELEBA_CLASS_NAME = "head"
CELEBA_CLASS_ID = 0
_BBOX_HEADER = ["image_id", "x_1", "y_1", "width", "height"]
_NORM_DECIMALS = 8


def resolve_celeba_root(dataset_dir) -> Path:
    """找到同时放着 ``Anno/``、``Eval/``、``Img/`` 的目录。

    ``dataset_dir`` 自己有属性表就用它。浏览器整包解开后多一层 ``CelebA/`` 时，用里面那层。
    """
    path = Path(dataset_dir).expanduser()
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"CelebA dataset_dir 不存在: {path}")
    root = path.resolve()
    if _has_annotations(root):
        return root
    nested = root / "CelebA"
    if _has_annotations(nested):
        return nested
    raise FileNotFoundError(
        f"在 {root} 和 {nested} 都找不到 {CELEBA_ATTR_FILE}。"
        "先按 datasets/CelebA/README.md 解开网盘整包和对齐 JPEG。"
    )


def generate_celeba_csvs(dataset_dir, *, overwrite: bool = False) -> Path:
    """写出 40 个属性的 ``train.csv``、``val.csv``、``test.csv``。

    ``path_img`` 相对返回的数据目录。每一行的 ``class_name`` 是 ``head``，
    ``class_id`` 是 ``0``。三个 CSV 都在且 ``overwrite`` 为 False 时跳过写入，
    但仍检查属性表、划分和身份。返回实际写入的数据目录。
    """
    root = resolve_celeba_root(dataset_dir)
    names, filenames, label = load_attribute_table(root / CELEBA_ATTR_FILE)
    partition = load_partition(root / CELEBA_PARTITION_FILE)
    identity = load_identity(root / CELEBA_IDENTITY_FILE)
    grouped = align_celeba_tables(filenames, partition, identity)
    outputs = {stem: root / f"{stem}.csv" for stem in CELEBA_SPLIT_COUNTS}
    if not overwrite and all(path.is_file() for path in outputs.values()):
        print("CelebA CSV 已在，跳过生成:")
        for path in outputs.values():
            print(f"  - {path}")
        return root

    columns = [attribute_column(name) for name in names]
    if len(columns) != len(set(columns)):
        raise RuntimeError("40 个属性列名重复")
    sizes = _image_sizes(root, filenames)
    for code, stem in CELEBA_SPLIT_NAMES.items():
        index = grouped[code]
        dest = outputs[stem]
        _write_attribute_csv(dest, filenames, sizes, columns, label, index)
        print(f"写出 {dest}，{len(index)} 行")
    return root


def generate_celeba_wild_csvs(dataset_dir, *, overwrite: bool = False) -> Path:
    """写出原图上的框和 40 个属性。

    ``path_img`` 相对返回的数据目录，指向 ``Img/img_celeba/img_celeba/``。
    框来自 ``list_bbox_celeba.txt`` 的像素 ``x_1 y_1 width height``，裁进图像后
    写成相对中心。宽或高裁完不是正数的图不写入。三个 ``wild_*.csv`` 都在且
    ``overwrite`` 为 False 时跳过写入，但仍检查属性表、划分、身份和框表。
    """
    root = resolve_celeba_root(dataset_dir)
    names, filenames, label = load_attribute_table(root / CELEBA_ATTR_FILE)
    partition = load_partition(root / CELEBA_PARTITION_FILE)
    identity = load_identity(root / CELEBA_IDENTITY_FILE)
    grouped = align_celeba_tables(filenames, partition, identity)
    boxes = load_bbox(root / CELEBA_BBOX_FILE)
    if set(boxes) != set(filenames):
        raise RuntimeError("框表和属性表的图像名不一致")
    outputs = {stem: root / f"wild_{stem}.csv" for stem in CELEBA_SPLIT_COUNTS}
    if not overwrite and all(path.is_file() for path in outputs.values()):
        print("CelebA 原图 CSV 已在，跳过生成:")
        for path in outputs.values():
            print(f"  - {path}")
        return root

    columns = [attribute_column(name) for name in names]
    if len(columns) != len(set(columns)):
        raise RuntimeError("40 个属性列名重复")
    sizes = _wild_image_sizes(root, filenames)
    for code, stem in CELEBA_SPLIT_NAMES.items():
        index = grouped[code]
        dest = outputs[stem]
        written, skipped, clipped = _write_wild_csv(
            dest, filenames, sizes, boxes, columns, label, index
        )
        print(f"写出 {dest}，{written} 行，跳过 {skipped} 张，裁进图像 {clipped} 张")
    return root


def load_bbox(path: Path) -> dict[str, tuple[int, int, int, int]]:
    """读取原图框。文件名映射到像素 ``x_1, y_1, width, height``。"""
    lines = _nonempty_lines(path)
    if len(lines) < 3:
        raise RuntimeError(f"{path} 至少要有图像数、表头和一行框")
    declared = _declared_count(path, lines[0])
    header = lines[1].split()
    if header != _BBOX_HEADER:
        raise RuntimeError(f"{path} 表头应为 {' '.join(_BBOX_HEADER)}，收到 {lines[1]}")
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for row_index, line in enumerate(lines[2:], start=3):
        parts = line.split()
        if len(parts) != 5:
            raise RuntimeError(f"{path}:{row_index} 应为图像名和 x_1 y_1 width height")
        filename = _image_filename(parts[0], path)
        if filename in boxes:
            raise RuntimeError(f"{path} 图像名重复: {filename}")
        try:
            x_1, y_1, width, height = (int(part) for part in parts[1:])
        except ValueError as exc:
            raise RuntimeError(f"{path}:{row_index} 框坐标应为整数") from exc
        if min(x_1, y_1, width, height) < 0:
            raise RuntimeError(f"{path}:{row_index} 框坐标不能为负: {filename}")
        boxes[filename] = (x_1, y_1, width, height)
    if declared != len(boxes):
        raise RuntimeError(f"{path} 声明 {declared} 行，实际 {len(boxes)} 行")
    return boxes


def normalized_celeba_box(
    box: tuple[int, int, int, int],
    size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """原图像素框裁进图像后，写成相对中心 ``cx cy w h``。

    裁完宽或高不是正数时返回 ``None``。是否动过边用 ``clipped_celeba_box``。
    """
    x_1, y_1, width, height = _clipped_box(box, size)
    img_w, img_h = size
    if width <= 0 or height <= 0 or img_w <= 0 or img_h <= 0:
        return None
    return (
        (x_1 + width / 2) / img_w,
        (y_1 + height / 2) / img_h,
        width / img_w,
        height / img_h,
    )


def clipped_celeba_box(
    box: tuple[int, int, int, int],
    size: tuple[int, int],
) -> bool:
    """框有正面积，但有边落在图像外面。"""
    _, _, width, height = box
    if width <= 0 or height <= 0:
        return False
    return _clipped_box(box, size) != box


def wild_image_relpath(filename: str) -> str:
    """``000001.jpg`` → ``Img/img_celeba/img_celeba/000001.jpg``。"""
    return f"{CELEBA_WILD_IMAGE_DIR.as_posix()}/{_image_filename(filename, Path('filename'))}"


def load_attribute_table(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """读取属性表。返回属性名、文件名，以及形状 ``(属性, 图像)`` 的 0/1 标签。"""
    lines = _nonempty_lines(path)
    if len(lines) < 3:
        raise RuntimeError(f"{path} 至少要有图像数、属性名和一行标注")
    declared = _declared_count(path, lines[0])
    names = lines[1].split()
    if len(names) != CELEBA_ATTR_COUNT:
        raise RuntimeError(f"{path} 应有 {CELEBA_ATTR_COUNT} 个属性，收到 {len(names)} 个")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path} 属性名重复")
    filenames: list[str] = []
    label = np.empty((CELEBA_ATTR_COUNT, len(lines) - 2), dtype=np.int64)
    for row_index, line in enumerate(lines[2:]):
        parts = line.split()
        if len(parts) != 1 + CELEBA_ATTR_COUNT:
            raise RuntimeError(
                f"{path}:{row_index + 3} 应有文件名和 {CELEBA_ATTR_COUNT} 个值"
            )
        filenames.append(_image_filename(parts[0], path))
        for column, raw in enumerate(parts[1:]):
            if raw == "1":
                label[column, row_index] = 1
            elif raw == "-1":
                label[column, row_index] = 0
            else:
                raise RuntimeError(f"{path}:{row_index + 3} 属性值只能是 1 或 -1，收到 {raw}")
    if declared != len(filenames):
        raise RuntimeError(f"{path} 声明 {declared} 行，实际 {len(filenames)} 行")
    if len(filenames) != len(set(filenames)):
        raise RuntimeError(f"{path} 图像名重复")
    return names, filenames, label


def load_partition(path: Path) -> dict[str, int]:
    """读取划分。文件名映射到 ``0`` 训练、``1`` 验证、``2`` 测试。"""
    partition: dict[str, int] = {}
    for line_no, line in enumerate(_nonempty_lines(path), start=1):
        parts = line.split()
        if len(parts) != 2 or parts[1] not in {"0", "1", "2"}:
            raise RuntimeError(f"{path}:{line_no} 应为 <图像名> 0、1 或 2")
        filename = _image_filename(parts[0], path)
        if filename in partition:
            raise RuntimeError(f"{path} 图像名重复: {filename}")
        partition[filename] = int(parts[1])
    return partition


def load_identity(path: Path) -> dict[str, str]:
    """读取身份。文件名映射到身份编号。"""
    identity: dict[str, str] = {}
    for line_no, line in enumerate(_nonempty_lines(path), start=1):
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            raise RuntimeError(f"{path}:{line_no} 应为 <图像名> <身份编号>")
        filename = _image_filename(parts[0], path)
        if filename in identity:
            raise RuntimeError(f"{path} 图像名重复: {filename}")
        identity[filename] = parts[1]
    return identity


def align_celeba_tables(
    filenames: list[str],
    partition: dict[str, int],
    identity: dict[str, str],
) -> dict[int, np.ndarray]:
    """对齐三张表。返回各划分在属性表里的下标，并检查人数和身份不跨划分。"""
    names = set(filenames)
    if names != set(partition) or names != set(identity):
        raise RuntimeError("属性表、划分表和身份表的图像名不一致")
    if len(identity) != CELEBA_IMAGE_COUNT:
        raise RuntimeError(f"应有 {CELEBA_IMAGE_COUNT} 张图，收到 {len(identity)} 张")
    if len(set(identity.values())) != CELEBA_IDENTITY_COUNT:
        raise RuntimeError(
            f"应有 {CELEBA_IDENTITY_COUNT} 个身份，收到 {len(set(identity.values()))} 个"
        )
    grouped: dict[int, list[int]] = {0: [], 1: [], 2: []}
    people: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}
    for index, filename in enumerate(filenames):
        code = partition[filename]
        grouped[code].append(index)
        people[code].add(identity[filename])
    for left, right in ((0, 1), (0, 2), (1, 2)):
        shared = people[left] & people[right]
        if shared:
            raise RuntimeError(
                f"划分 {CELEBA_SPLIT_NAMES[left]} 和 {CELEBA_SPLIT_NAMES[right]} "
                f"有 {len(shared)} 个相同身份"
            )
    indexes: dict[int, np.ndarray] = {}
    for code, stem in CELEBA_SPLIT_NAMES.items():
        expected = CELEBA_SPLIT_COUNTS[stem]
        if len(grouped[code]) != expected:
            raise RuntimeError(f"{stem} 应有 {expected} 张，收到 {len(grouped[code])} 张")
        indexes[code] = np.asarray(grouped[code], dtype=np.int64)
    return indexes


def image_relpath(filename: str) -> str:
    """``000001.jpg`` → ``Img/img_align_celeba/000001.jpg``。"""
    return f"{CELEBA_IMAGE_DIR.as_posix()}/{_image_filename(filename, Path('filename'))}"


def _clipped_box(
    box: tuple[int, int, int, int],
    size: tuple[int, int],
) -> tuple[int, int, int, int]:
    x_1, y_1, width, height = box
    img_w, img_h = size
    x_2 = min(img_w, x_1 + width)
    y_2 = min(img_h, y_1 + height)
    x_1 = max(0, x_1)
    y_1 = max(0, y_1)
    return x_1, y_1, x_2 - x_1, y_2 - y_1


def _format_coord(value: float) -> str:
    return f"{value:.8f}"


def _formatted_box_inside(cx: str, cy: str, width: str, height: str) -> bool:
    """和 FiftyOne 导入同一条界：相对框离开图像不超过 1e-6。"""
    center_x = float(cx)
    center_y = float(cy)
    box_w = float(width)
    box_h = float(height)
    x_1 = center_x - box_w / 2
    y_1 = center_y - box_h / 2
    return min(x_1, y_1, box_w, box_h) >= -1e-6 and max(x_1 + box_w, y_1 + box_h) <= 1 + 1e-6


def _wild_image_sizes(root: Path, filenames: list[str]) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    step = max(len(filenames) // 10, 1)
    for index, filename in enumerate(filenames):
        path = root / CELEBA_WILD_IMAGE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到原图 JPEG: {path}。先解开 Img/img_celeba.7z。"
            )
        sizes.append(jpeg_size(path))
        done = index + 1
        if done == len(filenames) or done % step == 0:
            print(f"  读取原图 JPEG 宽高 {done}/{len(filenames)}")
    return sizes


def _write_wild_csv(
    dest: Path,
    filenames: list[str],
    sizes: list[tuple[int, int]],
    boxes: dict[str, tuple[int, int, int, int]],
    columns: list[str],
    label: np.ndarray,
    index: np.ndarray,
) -> tuple[int, int, int]:
    kept: list[int] = []
    coords: list[tuple[str, str, str, str]] = []
    skipped = 0
    clipped = 0
    for row in index.tolist():
        filename = filenames[row]
        raw = boxes[filename]
        size = sizes[row]
        if clipped_celeba_box(raw, size):
            clipped += 1
        normalized = normalized_celeba_box(raw, size)
        if normalized is None:
            skipped += 1
            print(f"  跳过 {filename}：框宽高不是正数")
            continue
        formatted = tuple(_format_coord(value) for value in normalized)
        if not _formatted_box_inside(*formatted):
            raise RuntimeError(f"{filename} 的相对框落在图像外: {formatted}")
        kept.append(row)
        coords.append(formatted)
    chosen = np.asarray(kept, dtype=np.int64)
    frame = pd.DataFrame(
        {
            "path_img": [wild_image_relpath(filenames[i]) for i in kept],
            "class_name": CELEBA_CLASS_NAME,
            "class_id": CELEBA_CLASS_ID,
            "cx": [item[0] for item in coords],
            "cy": [item[1] for item in coords],
            "w": [item[2] for item in coords],
            "h": [item[3] for item in coords],
            "img_w": [sizes[i][0] for i in kept],
            "img_h": [sizes[i][1] for i in kept],
        }
    )
    for column_index, column in enumerate(columns):
        frame[column] = label[column_index, chosen]
    frame.to_csv(dest, index=False)
    return len(kept), skipped, clipped


def _image_sizes(root: Path, filenames: list[str]) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    step = max(len(filenames) // 10, 1)
    for index, filename in enumerate(filenames):
        path = root / CELEBA_IMAGE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到对齐 JPEG: {path}。先解开 Img/img_align_celeba.zip。"
            )
        size = jpeg_size(path)
        if size != CELEBA_IMAGE_SIZE:
            raise RuntimeError(
                f"{path} 宽高是 {size[0]}×{size[1]}，期望 "
                f"{CELEBA_IMAGE_SIZE[0]}×{CELEBA_IMAGE_SIZE[1]}"
            )
        sizes.append(size)
        done = index + 1
        if done == len(filenames) or done % step == 0:
            print(f"  读取 JPEG 宽高 {done}/{len(filenames)}")
    return sizes


def _write_attribute_csv(
    dest: Path,
    filenames: list[str],
    sizes: list[tuple[int, int]],
    columns: list[str],
    label: np.ndarray,
    index: np.ndarray,
) -> None:
    chosen = index.tolist()
    frame = pd.DataFrame(
        {
            "path_img": [image_relpath(filenames[i]) for i in chosen],
            "class_name": CELEBA_CLASS_NAME,
            "class_id": CELEBA_CLASS_ID,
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


def _has_annotations(root: Path) -> bool:
    return (root / CELEBA_ATTR_FILE).is_file()


def _nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _declared_count(path: Path, text: str) -> int:
    try:
        return int(text)
    except ValueError as exc:
        raise RuntimeError(f"{path} 第一行应是图像数，收到 {text!r}") from exc


def _image_filename(filename: str, path: Path) -> str:
    name = Path(filename).name
    stem = name[:-4]
    if not name.lower().endswith(".jpg") or len(stem) != 6 or not stem.isdigit():
        raise RuntimeError(f"{path} 图像名应为 000001.jpg 这种 6 位编号: {filename}")
    return name
