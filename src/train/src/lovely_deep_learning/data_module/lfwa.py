# -*- coding: utf-8 -*-
"""
@File    :   lfwa.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   LFW 图像包下载，以及属性 mat 转 CSV。
"""

from __future__ import annotations

import logging
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LFW_GDRIVE_PAGE = (
    "https://drive.google.com/file/d/1JIgAXYqXrH-RbUvcsB3B6LXctLU9ijBA/view?usp=sharing"
)
LFW_TGZ_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1JIgAXYqXrH-RbUvcsB3B6LXctLU9ijBA&export=download&confirm=t"
)
LFW_ARCHIVE_NAME = "lfw.tgz"
LFW_ARCHIVE_BYTES = 180_566_744
LFW_IMAGE_COUNT = 13_233
LFW_IDENTITY_COUNT = 5_749
LFW_IMAGE_ROOT = "lfw"
LFW_ATTR_NAME = "list_attr_lfwa.txt"
LFW_ATTR_FOLDER = (
    "https://drive.google.com/drive/folders/0B7EVK8r0v71pQ3NzdzRhVUhSams"
    "?resourcekey=0-Kpdd6Vctf-AdJYfS55VULA"
)
LFW_ATTR_COUNT = 40
LFW_ATTR73_COUNT = 73
LFW_TRAIN_COUNT = 6_263
LFW_ATT40_NAME = "lfw_att_40.mat"
LFW_ATT73_NAME = "lfw_att_73.mat"
LFW_SPLIT_NAME = "indices_train_test.mat"
LFW_VAL_IMAGE_TARGET = 626
LFW_VAL_SEED = 0
LFW_CSV_SPLITS = ("train", "val", "test")
LFW_CLASS_NAME = "head"
LFW_CLASS_ID = 0

_LABEL_SUFFIXES = {".txt", ".csv", ".tsv", ".json", ".xml"}
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class LfwArchiveInfo:
    """压缩包里数出来的图像、身份和标注文件。

    Attributes:
        images: JPEG 张数。
        identities: 身份目录数。
        label_names: 标注文件在包内的路径。
    """

    images: int
    identities: int
    label_names: tuple[str, ...]


def inspect_lfw_tgz(archive: Path) -> LfwArchiveInfo:
    """统计 gzip tar 里的 JPEG、身份目录和标注文件，不把内容解出来。

    Args:
        archive: lfw.tgz。

    Returns:
        图像张数、身份数和标注文件路径。

    Raises:
        tarfile.TarError: 压缩包打不开。
    """
    images = 0
    identities: set[str] = set()
    labels: list[str] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name
            suffix = Path(name).suffix.lower()
            if suffix in {".jpg", ".jpeg"}:
                images += 1
                parts = Path(name).parts
                if len(parts) >= 3 and parts[0] == LFW_IMAGE_ROOT:
                    identities.add(parts[1])
            elif suffix in _LABEL_SUFFIXES:
                labels.append(name)
    return LfwArchiveInfo(images, len(identities), tuple(labels))


def download_lfw_tgz(dest: Path, url: str = LFW_TGZ_URL) -> None:
    """下载 lfw.tgz。大小已经是官方包时跳过，半截文件按 Range 续传。

    url 默认是网盘文件的直链。分享页会返回 HTML 确认页，不能直接当压缩包下。

    Args:
        dest: 保存路径。
        url: 下载地址。

    Raises:
        RuntimeError: 响应为空、不是 gzip，或大小和官方包不一致。
        urllib.error.URLError: 下载失败。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == LFW_ARCHIVE_BYTES:
        logger.info("LFW 图像包已在，跳过下载: %s", dest)
        return

    existing = dest.stat().st_size if dest.is_file() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if 0 < existing < LFW_ARCHIVE_BYTES:
        headers["Range"] = f"bytes={existing}-"
        logger.info("续传 LFW 图像包，已有 %d 字节: %s", existing, dest)
    else:
        existing = 0
        logger.info("下载 LFW 图像包到 %s", dest)

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", None) or response.getcode()
        appending = bool(existing and status == 206)
        mode = "ab" if appending else "wb"
        done = existing if appending else 0
        next_percent = 10
        first = response.read(_CHUNK)
        if not first:
            raise RuntimeError(f"LFW 图像包下载为空: {url}")
        if not appending and not first.startswith(b"\x1f\x8b"):
            raise RuntimeError(
                "下载结果不是 gzip。分享页返回的是确认页，请用直链 "
                f"{LFW_TGZ_URL}"
            )
        with dest.open(mode) as handle:
            handle.write(first)
            done += len(first)
            next_percent = _print_percent(dest.name, done, next_percent)
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                next_percent = _print_percent(dest.name, done, next_percent)

    size = dest.stat().st_size
    if size != LFW_ARCHIVE_BYTES:
        raise RuntimeError(
            f"LFW 图像包大小不符: {size} 字节，期望 {LFW_ARCHIVE_BYTES}"
        )


def extract_lfw_tgz(archive: Path, dataset_dir: Path) -> None:
    """把 lfw/ 解到 dataset_dir。成员路径不能逃出这个目录。

    Args:
        archive: lfw.tgz。
        dataset_dir: 解压根目录。

    Raises:
        RuntimeError: 成员路径非法，或读不出某个文件成员。
    """
    root = dataset_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            relative = member.name.rstrip("/")
            if relative in ("", "."):
                continue
            dest = _safe_dest(root, relative)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"LFW 图像包读不出成员: {member.name}")
            with source, dest.open("wb") as handle:
                while True:
                    chunk = source.read(_CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)


def prepare_lfw_images(dataset_dir, *, url: str = LFW_TGZ_URL) -> LfwArchiveInfo:
    """保证 dataset_dir/lfw.tgz 和 dataset_dir/lfw/ 就位。

    图像张数或身份数对不上就停下，不把残包解进去。包里没有属性文件时只在终端说明，
    不把它当成失败。

    Args:
        dataset_dir: LFW 根目录。不存在会创建。
        url: lfw.tgz 的直链。

    Returns:
        压缩包里数出来的图像、身份和标注文件。

    Raises:
        FileNotFoundError: dataset_dir 是断掉的软链接。
        RuntimeError: 图像张数或身份数和官方发布不一致，或解压后 JPEG 不够。
    """
    root = _dataset_root(dataset_dir)
    archive = root / LFW_ARCHIVE_NAME
    download_lfw_tgz(archive, url)
    info = inspect_lfw_tgz(archive)
    if info.images != LFW_IMAGE_COUNT or info.identities != LFW_IDENTITY_COUNT:
        raise RuntimeError(
            "LFW 图像包内容不符: "
            f"{info.images} 张图像、{info.identities} 个身份，"
            f"期望 {LFW_IMAGE_COUNT} 张、{LFW_IDENTITY_COUNT} 个身份"
        )
    if _images_ready(root):
        logger.info("LFW 图像已解压，跳过: %s", root / LFW_IMAGE_ROOT)
    else:
        logger.info("解压 %s", archive)
        extract_lfw_tgz(archive, root)
        if not _images_ready(root):
            raise RuntimeError(f"解压后不足 {LFW_IMAGE_COUNT} 张 JPEG: {root / LFW_IMAGE_ROOT}")
    _print_label_status(info)
    return info


def generate_lfwa_csvs(
    dataset_dir,
    *,
    overwrite: bool = False,
    val_image_target: int = LFW_VAL_IMAGE_TARGET,
    val_seed: int = LFW_VAL_SEED,
) -> None:
    """从三个 ``.mat`` 写出 40 属性与 73 属性的 ``train`` / ``val`` / ``test`` CSV。

    两套表的 ``path_img``、类别和框列相同，属性列分开。每一行的
    ``class_name`` 是 ``head``，``class_id`` 是 ``0``。40 与 73 有 38 个名字在加上
    ``attr_`` 前缀后会撞车，所以不写进同一个文件。划分用
    ``indices_train_test.mat`` 的图像下标。测试集原样留下。训练集按身份留出
    验证集：身份名字排序后用 ``RandomState(val_seed)`` 打乱，按这个顺序加人，
    加到图像数达到 ``val_image_target`` 为止。同一个人只进入一个文件。

    path_img 相对 dataset_dir。LFWA 的图已经是脸，框是整张图。
    六个 CSV 都在且 overwrite 为 False 时跳过写入，但仍检查三个 mat。

    Args:
        dataset_dir: 含三个 mat 和 lfw/ 的目录。
        overwrite: 为 True 时重新生成已存在的 CSV。
        val_image_target: 从训练集按身份留出的验证图像数。
        val_seed: 打乱身份顺序的随机种子。

    Raises:
        FileNotFoundError: dataset_dir 不可用，或三个 mat 缺一。
        RuntimeError: 两份属性表的图像顺序不一致，属性列名重复，或验证集留空。
    """
    root = _dataset_root(dataset_dir)
    outputs = _csv_paths(root)
    names40, paths40, label40 = load_attribute_mat(root / LFW_ATT40_NAME, LFW_ATTR_COUNT)
    names73, paths73, label73 = load_attribute_mat(root / LFW_ATT73_NAME, LFW_ATTR73_COUNT)
    if paths40 != paths73:
        raise RuntimeError("lfw_att_40.mat 与 lfw_att_73.mat 的图像顺序不一致")
    train_index, test_index = load_split_mat(root / LFW_SPLIT_NAME, image_count=len(paths40))
    if not overwrite and all(path.is_file() for path in outputs.values()):
        logger.info("LFWA CSV 已在，跳过生成: %s", ", ".join(str(path) for path in outputs.values()))
        return

    train_kept, val_index = split_train_val(
        paths40, train_index, val_image_target=val_image_target, seed=val_seed
    )
    sizes = [jpeg_size(root / relative) for relative in paths40]
    splits = {"train": train_kept, "val": val_index, "test": test_index}
    for count, names, label in (
        (LFW_ATTR_COUNT, names40, label40),
        (LFW_ATTR73_COUNT, names73, label73),
    ):
        columns = [attribute_column(name) for name in names]
        if len(columns) != len(set(columns)):
            raise RuntimeError(f"{count} 个属性列名重复")
        for stem, index in splits.items():
            dest = outputs[f"{stem}_{count}"]
            _write_attribute_csv(dest, paths40, sizes, columns, label, index)
            logger.info("写出 %s，%d 行", dest, len(index))


def load_attribute_mat(path: Path, attr_count: int) -> tuple[list[str], list[str], np.ndarray]:
    """读取属性 ``.mat``。返回属性名、``path_img`` 列表、形状 ``(属性, 图像)`` 的 0/1 标签。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    h5py = _import_h5py()
    with h5py.File(path, "r") as handle:
        names = _matlab_strings(handle, "AttrName")
        stored = _matlab_strings(handle, "name")
        label = np.asarray(handle["label"])
    if len(names) != attr_count:
        raise RuntimeError(f"{path} 应有 {attr_count} 个属性，收到 {len(names)} 个")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path} 属性名重复")
    if label.shape != (attr_count, len(stored)):
        raise RuntimeError(f"{path} 标签形状是 {label.shape}，期望 {(attr_count, len(stored))}")
    if not np.isin(label, (0, 1)).all():
        raise RuntimeError(f"{path} 标签只能是 0 或 1")
    paths = [mat_image_relpath(name) for name in stored]
    if len(paths) != len(set(paths)):
        raise RuntimeError(f"{path} 图像路径重复")
    return names, paths, label.astype(np.int64, copy=False)


def load_split_mat(path: Path, *, image_count: int) -> tuple[np.ndarray, np.ndarray]:
    """读取图像划分。返回从 0 开始、按 ``.mat`` 顺序排列的训练和测试下标。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    h5py = _import_h5py()
    with h5py.File(path, "r") as handle:
        train = _matlab_indices(handle["indices_img_train"], image_count, "indices_img_train")
        test = _matlab_indices(handle["indices_img_test"], image_count, "indices_img_test")
    if set(train.tolist()) & set(test.tolist()):
        raise RuntimeError(f"{path} 训练和测试图像下标重叠")
    covered = np.concatenate([train, test])
    if covered.size != image_count or set(covered.tolist()) != set(range(image_count)):
        raise RuntimeError(f"{path} 图像下标没有盖住全部 {image_count} 张有标签的图")
    return train, test


def split_train_val(
    paths: list[str],
    train_index: np.ndarray,
    *,
    val_image_target: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """从训练下标里按人留出验证集。返回仍按原下标顺序排列的训练、验证下标。"""
    if val_image_target <= 0 or val_image_target >= len(train_index):
        raise RuntimeError(
            f"验证图像数 {val_image_target} 应在 1 到 {len(train_index) - 1} 之间"
        )
    grouped: dict[str, list[int]] = {}
    for index in train_index.tolist():
        grouped.setdefault(_identity(paths[index]), []).append(index)
    order = np.random.RandomState(seed).permutation(len(grouped))
    chosen: list[int] = []
    for position in order:
        if len(chosen) >= val_image_target:
            break
        chosen.extend(grouped[sorted(grouped)[int(position)]])
    val_set = set(chosen)
    if not val_set or len(val_set) == len(train_index):
        raise RuntimeError("验证集留空了训练集或验证集")
    val_index = np.array([index for index in train_index.tolist() if index in val_set], dtype=np.int64)
    kept = np.array([index for index in train_index.tolist() if index not in val_set], dtype=np.int64)
    return kept, val_index


def attribute_column(name: str) -> str:
    """``Middle Aged`` → ``attr_Middle_Aged``。空白换成下划线，其余字符保留。"""
    column = "attr_" + "_".join(name.split())
    if column == "attr_":
        raise RuntimeError(f"属性名为空: {name!r}")
    return column


def mat_image_relpath(stored: str) -> str:
    """``Aaron_Eckhart\\Aaron_Eckhart_0001.jpg`` → ``lfw/Aaron_Eckhart/Aaron_Eckhart_0001.jpg``。"""
    normalized = stored.replace("\\", "/")
    filename = Path(normalized).name
    relative = image_relpath(filename)
    folder = Path(normalized).parent.name
    if folder and folder != _identity(relative):
        raise RuntimeError(f"属性表里的目录和文件名对不上: {stored}")
    return relative


def jpeg_size(path: Path) -> tuple[int, int]:
    """读 JPEG 的 SOF 宽高，不解码像素。返回 ``(宽, 高)``。"""
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise RuntimeError(f"不是 JPEG: {path}")
        while True:
            if handle.read(1) != b"\xff":
                raise RuntimeError(f"JPEG 标记损坏: {path}")
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if marker == b"":
                raise RuntimeError(f"JPEG 读不到宽高: {path}")
            code = marker[0]
            if code == 0x01 or code in (0xD8, 0xD9) or 0xD0 <= code <= 0xD7:
                continue
            length_bytes = handle.read(2)
            if len(length_bytes) < 2:
                raise RuntimeError(f"JPEG 读不到宽高: {path}")
            length = int.from_bytes(length_bytes, "big")
            if length < 2:
                raise RuntimeError(f"JPEG 标记损坏: {path}")
            if code in (0xC0, 0xC1, 0xC2):
                payload = handle.read(5)
                if len(payload) < 5:
                    raise RuntimeError(f"JPEG 读不到宽高: {path}")
                height = int.from_bytes(payload[1:3], "big")
                width = int.from_bytes(payload[3:5], "big")
                if width <= 0 or height <= 0:
                    raise RuntimeError(f"JPEG 宽高非法: {path}")
                return width, height
            handle.seek(length - 2, 1)


def parse_list_attr_lfwa(
    path: Path,
    *,
    expected_images: int = LFW_IMAGE_COUNT,
    train_count: int = LFW_TRAIN_COUNT,
) -> tuple[list[str], list[tuple[str, list[int]]]]:
    """读取 LFWA 属性表。返回属性名，以及 ``(文件名, 0/1 列表)``。"""
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 {path}。{LFW_ATTR_NAME} 不在 lfw.tgz 里，"
            f"官方目录 {LFW_ATTR_FOLDER} 里是 lfw_att_40.mat，没有这份 txt。"
            "手动下载见 datasets/LFWA/README.md。"
        )
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 3:
        raise RuntimeError(f"{path} 至少要有图像数、属性名和一行标注")
    try:
        declared = int(lines[0])
    except ValueError as exc:
        raise RuntimeError(f"{path} 第一行应是图像数，收到 {lines[0]!r}") from exc
    names = lines[1].split()
    if len(names) != LFW_ATTR_COUNT:
        raise RuntimeError(f"{path} 应有 {LFW_ATTR_COUNT} 个属性，收到 {len(names)} 个")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path} 属性名重复")
    rows: list[tuple[str, list[int]]] = []
    for line_no, line in enumerate(lines[2:], start=3):
        parts = line.split()
        if len(parts) != 1 + LFW_ATTR_COUNT:
            raise RuntimeError(f"{path}:{line_no} 应有文件名和 {LFW_ATTR_COUNT} 个值")
        values: list[int] = []
        for raw in parts[1:]:
            if raw == "1":
                values.append(1)
            elif raw == "-1":
                values.append(0)
            else:
                raise RuntimeError(f"{path}:{line_no} 属性值只能是 1 或 -1，收到 {raw}")
        rows.append((parts[0], values))
    if declared != len(rows):
        raise RuntimeError(f"{path} 声明 {declared} 行，实际 {len(rows)} 行")
    if expected_images is not None and len(rows) != expected_images:
        raise RuntimeError(f"{path} 有 {len(rows)} 行，期望 {expected_images} 行")
    if not 0 < train_count < len(rows):
        raise RuntimeError(f"训练行数 {train_count} 不在 1 到 {len(rows) - 1} 之间")
    return names, rows


def image_relpath(filename: str) -> str:
    """``George_HW_Bush_0001.jpg`` → ``lfw/George_HW_Bush/George_HW_Bush_0001.jpg``。"""
    name = Path(filename).name
    if not name.lower().endswith(".jpg"):
        raise RuntimeError(f"LFWA 文件名应以 .jpg 结尾: {filename}")
    identity, separator, number = name[:-4].rpartition("_")
    if not separator or not identity or len(number) != 4 or not number.isdigit():
        raise RuntimeError(f"LFWA 文件名应为 <身份>_0001.jpg: {filename}")
    return f"{LFW_IMAGE_ROOT}/{identity}/{name}"


def _csv_paths(root: Path) -> dict[str, Path]:
    """返回 40 属性和 73 属性各三份 CSV 的路径。"""
    paths = {}
    for count in (LFW_ATTR_COUNT, LFW_ATTR73_COUNT):
        for stem in LFW_CSV_SPLITS:
            paths[f"{stem}_{count}"] = root / f"{stem}_{count}.csv"
    return paths


def _write_attribute_csv(
    dest: Path,
    paths: list[str],
    sizes: list[tuple[int, int]],
    columns: list[str],
    label: np.ndarray,
    index: np.ndarray,
) -> None:
    """把一个划分写成整图框的属性 CSV。"""
    chosen = index.tolist()
    frame = pd.DataFrame(
        {
            "path_img": [paths[i] for i in chosen],
            "class_name": LFW_CLASS_NAME,
            "class_id": LFW_CLASS_ID,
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


def _matlab_strings(handle, key: str) -> list[str]:
    """从 MATLAB 7.3 的引用数组里读出字符串。"""
    if key not in handle:
        raise RuntimeError(f"MATLAB 文件缺少 {key}")
    values = []
    for ref in handle[key][()].reshape(-1):
        chars = handle[ref][()].reshape(-1)
        values.append("".join(chr(int(char)) for char in chars))
    return values


def _matlab_indices(dataset, image_count: int, key: str) -> np.ndarray:
    """把 MATLAB 的 1 起始下标收成不重复的 0 起始下标。"""
    raw = np.asarray(dataset).reshape(-1)
    if raw.size == 0 or not np.equal(raw, np.floor(raw)).all():
        raise RuntimeError(f"{key} 应是正整数下标")
    index = raw.astype(np.int64) - 1
    if (index < 0).any() or (index >= image_count).any() or len(set(index.tolist())) != index.size:
        raise RuntimeError(f"{key} 下标超出 1 到 {image_count} 或有重复")
    return index


def _identity(relative: str) -> str:
    """从 lfw/<身份>/<文件名> 取出身份。"""
    parts = Path(relative).parts
    if len(parts) != 3 or parts[0] != LFW_IMAGE_ROOT:
        raise RuntimeError(f"图像路径应为 lfw/<身份>/<文件名>: {relative}")
    return parts[1]


def _import_h5py():
    """导入 h5py，没安装时说明要在 src/train 下用 uv 装上。"""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "读取 MATLAB 7.3 需要 h5py。在 src/train 下执行 "
            "uv run --with h5py python datasets/LFWA/lfwa_attr_to_csv.py"
        ) from exc
    return h5py


def _dataset_root(dataset_dir) -> Path:
    """解析 LFW 根目录，不存在就创建，断掉的软链接则报错。"""
    path = Path(dataset_dir).expanduser()
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"LFW dataset_dir 不存在: {path}")
    path.mkdir(parents=True, exist_ok=True)
    root = path.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LFW dataset_dir 不存在: {root}")
    return root


def _images_ready(root: Path) -> bool:
    """lfw/ 下的 JPEG 张数正好是官方发布的张数。"""
    image_root = root / LFW_IMAGE_ROOT
    if not image_root.is_dir():
        return False
    count = 0
    for identity in image_root.iterdir():
        if not identity.is_dir():
            continue
        count += sum(
            1
            for path in identity.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        )
    return count == LFW_IMAGE_COUNT


def _print_label_status(info: LfwArchiveInfo) -> None:
    """在终端说明图像包里有没有属性标签。"""
    # 这段给操作者看，测试也按 stdout 核对「没有属性标签」。
    print("=" * 76)
    if info.label_names:
        print("LFW 图像包里有这些标注文件:")
        for name in info.label_names:
            print(f"  - {name}")
    else:
        print("LFW 图像包里没有属性标签。")
        print("LFWA 的 40 个二值属性在单独的 list_attr_lfwa.txt，这份 tgz 不含该文件。")
    print("=" * 76)


def _print_percent(name: str, done: int, next_percent: int) -> int:
    """下载每过 10% 在终端打一行，并返回下一次要打的百分比。"""
    percent = done * 100 // LFW_ARCHIVE_BYTES
    while percent >= next_percent and next_percent <= 100:
        print(f"  {name}  {next_percent}%")
        next_percent += 10
    return next_percent


def _safe_dest(root: Path, relative: str) -> Path:
    """把压缩包内相对路径解析到 root 之下，绝对路径或 .. 直接报错。"""
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise RuntimeError(f"LFW 图像包路径非法: {relative}")
    dest = (root / relative_path).resolve()
    if not dest.is_relative_to(root):
        raise RuntimeError(f"LFW 图像包路径非法: {relative}")
    return dest
