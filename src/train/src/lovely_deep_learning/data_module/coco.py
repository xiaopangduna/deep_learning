# -*- coding: utf-8 -*-
"""
@File    :   coco.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   COCO8 与 COCO 2017 的检测数据模块。下载、解压并生成 CSV。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, List

import pandas as pd

from .object_detect import ObjectDetectDataModule

logger = logging.getLogger(__name__)

# COCO 检测 80 类名称（id 0–79），与 Ultralytics / YOLO COCO 配置一致
COCO80_CLASS_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

COCO8_DOWNLOAD_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"
)

COCO2017_LABELS_ZIP_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
    "coco2017labels.zip"
)
COCO_TRAIN2017_IMAGES_ZIP_URL = "http://images.cocodataset.org/zips/train2017.zip"
COCO_VAL2017_IMAGES_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_TEST2017_IMAGES_ZIP_URL = "http://images.cocodataset.org/zips/test2017.zip"

ZIP_COCO2017_LABELS = "coco2017labels.zip"
ZIP_TRAIN2017_IMAGES = "train2017.zip"
ZIP_VAL2017_IMAGES = "val2017.zip"
ZIP_TEST2017_IMAGES = "test2017.zip"

_COCO_LABEL_PREFIX = "coco/"
_COCO_IMAGE_ZIPS = (
    (ZIP_TRAIN2017_IMAGES, "train2017", COCO_TRAIN2017_IMAGES_ZIP_URL),
    (ZIP_VAL2017_IMAGES, "val2017", COCO_VAL2017_IMAGES_ZIP_URL),
    (ZIP_TEST2017_IMAGES, "test2017", COCO_TEST2017_IMAGES_ZIP_URL),
)
_COCO_SPLIT_LISTS = {"train2017": "train2017.txt", "val2017": "val2017.txt"}
_COCO_TEST_LIST = "test-dev2017.txt"
_COCO_READY_DIRS = (
    Path("labels/train2017"),
    Path("labels/val2017"),
    Path("images/train2017"),
    Path("images/val2017"),
    Path("images/test2017"),
)
_COCO_BAR = "=" * 70

class COCO8DataModule(ObjectDetectDataModule):
    """下载并解压 COCO8，生成检测 CSV，再沿用目标检测流程。

    图像目录不存在时从 download_url 下载 zip，解压到 dataset_dir 的父目录。
    三个主 CSV 都在则跳过生成；只缺类别映射时补写映射。映射是 COCO 80 类。

    Methods:
        prepare_data: 下载、解压，并生成或跳过 CSV。

    Attributes:
        dataset_dir: 含 images/、labels/ 的 COCO8 根目录。
        download_url: 数据集 zip 地址。

    Note:
        path_img 和 path_label_detect_yolo 相对 CSV 所在目录，形如 coco8/images/train/...。
        predict.csv 只有 path_img，图像来自验证集。
        setup 由父类完成。类别映射在 setup 时解析。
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
        map_class_id_to_class_name=None,
        norm_mean=None,
        norm_std=None,
        mosaic: float = 0.0,
        mosaic_size: int = 640,
        channels: int = 3,
        dataset_dir: str = "datasets/COCO8/coco8",
        download_url: str | None = None,
    ) -> None:
        """记下检测配置、COCO8 目录和下载地址。

        Args:
            train_csv_paths: 训练集 CSV。须与 prepare_data 写出的位置一致。
            val_csv_paths: 验证集 CSV。
            test_csv_paths: 测试集 CSV。
            predict_csv_paths: 预测集 CSV。
            transform_train: 训练集变换。拼图在数据集内完成，这里只处理拼完后的一张图。
            transform_val: 验证集变换。
            transform_test: 测试集变换。None 时沿用 transform_val。
            transform_predict: 预测集变换。None 时沿用 transform_val。
            batch_size: 各 DataLoader 的 batch。
            num_workers: DataLoader 的 worker 数。
            key_map: 训练、验证、测试的列名映射。None 用数据集默认映射。
            predict_key_map: 预测表列名映射。
            map_class_id_to_class_name: None、dict，或类别映射 CSV 路径。setup 时解析。
            norm_mean: 可视化反归一化的均值。
            norm_std: 可视化反归一化的方差。
            mosaic: 训练集拼图概率，0 到 1。
            mosaic_size: 拼图前每张图的长边。
            channels: 读图通道数，1 或 3。
            dataset_dir: 含 images/、labels/ 的根目录。zip 下载到其父目录。
            download_url: zip 地址。None 时用 COCO8_DOWNLOAD_URL。
        """
        super().__init__(
            key_map=key_map,
            predict_key_map=predict_key_map,
            map_class_id_to_class_name=map_class_id_to_class_name,
            norm_mean=norm_mean,
            norm_std=norm_std,
            mosaic=mosaic,
            mosaic_size=mosaic_size,
            channels=channels,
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
        self.download_url = download_url or COCO8_DOWNLOAD_URL

    def prepare_data(self) -> None:
        """图像目录不齐时下载并解压 COCO8，然后生成或跳过 CSV。

        Raises:
            FileNotFoundError: 下载或解压后的图像目录仍不可用，且后续写 CSV 读不到目录。
            urllib.error.URLError: 下载 zip 失败。
        """
        parent_dir = self.dataset_dir.parent
        parent_dir.mkdir(parents=True, exist_ok=True)

        train_img_dir = self.dataset_dir / "images" / "train"
        val_img_dir = self.dataset_dir / "images" / "val"

        if not (train_img_dir.is_dir() and val_img_dir.is_dir()):
            zip_path = parent_dir / "coco8.zip"
            logger.info("下载 COCO8 到 %s", zip_path)
            urllib.request.urlretrieve(self.download_url, str(zip_path))

            logger.info("解压 %s", zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(path=str(parent_dir))
            zip_path.unlink(missing_ok=True)
            logger.info("COCO8 下载并解压完成")
        else:
            logger.info("COCO8 已存在，跳过下载")

        self._generate_csv_files(self.dataset_dir)

    def _generate_csv_files(self, dataset_dir: Path) -> None:
        """写出 train、val、predict 和类别映射。三份主 CSV 都在则跳过。"""
        dataset_dir = Path(dataset_dir)
        output_dir = dataset_dir.parent
        output_dir.mkdir(exist_ok=True)
        paths = {
            "train": output_dir / "train.csv",
            "val": output_dir / "val.csv",
            "predict": output_dir / "predict.csv",
            "map": output_dir / "map_class_id_to_class_name.csv",
        }
        if self._skip_existing_coco8_csvs(dataset_dir, paths):
            return
        class_to_idx = self._coco_class_name_to_idx()
        train_rows = self._collect_split_rows(dataset_dir, "train")
        val_rows = self._collect_split_rows(dataset_dir, "val")
        predict_rows = [{"path_img": row["path_img"]} for row in val_rows]
        self._write_coco8_csvs(paths, train_rows, val_rows, predict_rows, class_to_idx)

    def _skip_existing_coco8_csvs(self, dataset_dir: Path, paths: dict[str, Path]) -> bool:
        """三份主 CSV 都在时补写缺失的类别映射，并记下跳过。"""
        if not (paths["train"].exists() and paths["val"].exists() and paths["predict"].exists()):
            return False
        train_split_dir = dataset_dir / "images" / "train"
        if train_split_dir.is_dir() and not paths["map"].exists():
            self._write_map_class_id_to_class_name_csv(paths["map"], self._coco_class_name_to_idx())
            logger.info("COCO8 补写类别映射 %s", paths["map"])
        logger.info(
            "COCO8 CSV 已存在，跳过生成：%s, %s, %s, %s",
            paths["train"],
            paths["val"],
            paths["predict"],
            paths["map"],
        )
        return True

    @staticmethod
    def _coco_class_name_to_idx() -> dict[str, int]:
        """COCO 80 类名称到从 0 开始的 id。"""
        return {name: i for i, name in enumerate(COCO80_CLASS_NAMES)}

    def _collect_split_rows(self, dataset_dir: Path, split: str) -> list[dict]:
        """收集 train 或 val 中同时有图像和标签的行。"""
        prefix = dataset_dir.name
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        rows: list[dict] = []
        if not img_dir.is_dir():
            return rows
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            if not lbl_path.is_file():
                continue
            rows.append(
                {
                    "path_img": f"{prefix}/images/{split}/{img_path.name}",
                    "path_label_detect_yolo": f"{prefix}/labels/{split}/{stem}.txt",
                }
            )
        return rows

    def _write_coco8_csvs(
        self,
        paths: dict[str, Path],
        train_rows: list[dict],
        val_rows: list[dict],
        predict_rows: list[dict],
        class_to_idx: dict[str, int],
    ) -> None:
        """把三个划分和类别映射写到磁盘。"""
        labeled = ["path_img", "path_label_detect_yolo"]
        pd.DataFrame(train_rows, columns=labeled).to_csv(paths["train"], index=False)
        pd.DataFrame(val_rows, columns=labeled).to_csv(paths["val"], index=False)
        pd.DataFrame(predict_rows, columns=["path_img"]).to_csv(paths["predict"], index=False)
        self._write_map_class_id_to_class_name_csv(paths["map"], class_to_idx)
        logger.info("写出 %s，%d 行", paths["train"], len(train_rows))
        logger.info("写出 %s，%d 行", paths["val"], len(val_rows))
        logger.info("写出 %s，%d 行", paths["predict"], len(predict_rows))
        logger.info("写出 %s，%d 类", paths["map"], len(class_to_idx))


def coco_splits_ready(dataset_dir) -> bool:
    """五个划分目录里各有至少一个文件时，数据视为已准备好。

    Args:
        dataset_dir: COCO 根目录。可以是软链接。

    Returns:
        标签 train/val 和图像 train/val/test 都非空时为 True。断掉的软链接为 False。
    """
    root = Path(dataset_dir).expanduser()
    if root.is_symlink() and not root.exists():
        return False
    return all(_dir_has_file(root / relative) for relative in _COCO_READY_DIRS)


def ensure_coco_files(dataset_dir) -> None:
    """下载缺失的 zip，并解压还没有文件的划分。标签包去掉顶层 coco/。

    某个划分目录里已经有文件就不再解压该划分。调用方在五个划分都有文件时不应进入这里。
    终端先打 dataset_dir，再打压缩包和解压两块。CSV 由 generate_coco_csvs 接着打。

    Args:
        dataset_dir: 含压缩包和划分目录的 COCO 根目录。

    Raises:
        FileNotFoundError: dataset_dir 是断掉的软链接，或解析后不是目录。
        RuntimeError: 压缩包无效，或解压后划分目录里没有文件。
    """
    # 进度写到终端，供操作者看下载和解压。
    print(_COCO_BAR)
    print(f"COCO  {_dataset_dir_label(dataset_dir)}")
    print("压缩包")
    root = _coco_dataset_root(dataset_dir)
    zip_paths = _fetch_coco_zips(root)
    _extract_coco_archives(root, zip_paths)


def _fetch_coco_zips(root: Path) -> dict[str, Path]:
    """补齐四个 zip。完整包跳过，半截文件续传。"""
    jobs = [(ZIP_COCO2017_LABELS, COCO2017_LABELS_ZIP_URL)]
    jobs.extend((filename, url) for filename, _split, url in _COCO_IMAGE_ZIPS)
    name_width = max(len(name) for name, _url in jobs)
    zip_paths: dict[str, Path] = {}
    for name, url in jobs:
        zip_path, status = _zip_action(root, name)
        if status == "已有":
            size = _format_size(zip_path.stat().st_size)
            print(f"{name:<{name_width}}  {status}  {size:>8}")
        else:
            prefix = f"{name:<{name_width}}  {status}"
            _download_zip(url, zip_path, prefix=prefix)
            if not zipfile.is_zipfile(zip_path):
                raise RuntimeError(f"COCODataModule: 压缩包无效: {zip_path}")
        zip_paths[name] = zip_path
    return zip_paths


def _extract_coco_archives(root: Path, zip_paths: dict[str, Path]) -> None:
    """解压标签和还没有文件的图像划分。已有文件的划分只打印跳过。"""
    extract_rows = [("labels", "解压，去掉 coco/ 前缀", True)]
    for _filename, split, _url in _COCO_IMAGE_ZIPS:
        needed = not _dir_has_file(root / "images" / split)
        extract_rows.append((f"images/{split}", "解压" if needed else "跳过", needed))
    if _labels_ready(root):
        extract_rows[0] = ("labels", "跳过", False)
    name_width = max(len(name) for name, _status, _needed in extract_rows)
    print(_COCO_BAR)
    print("解压")
    _extract_label_row(root, zip_paths, extract_rows[0], name_width)
    _extract_image_rows(root, zip_paths, extract_rows[1:], name_width)


def _extract_label_row(root: Path, zip_paths: dict[str, Path], row: tuple, name_width: int) -> None:
    """按解压表的第一行处理标签包。"""
    label_name, label_status, extract_labels = row
    if not extract_labels:
        print(f"{label_name:<{name_width}}  {label_status}")
        return
    count, _size = _archive_file_stats(zip_paths[ZIP_COCO2017_LABELS])
    _run_timed_row(
        f"{label_name:<{name_width}}  {label_status}   {count} 个文件",
        lambda: _extract_labels(root, zip_paths[ZIP_COCO2017_LABELS]),
    )


def _extract_image_rows(root: Path, zip_paths: dict[str, Path], rows: list, name_width: int) -> None:
    """按解压表处理图像划分。已有文件的划分只打印跳过。"""
    for name, status, needed in rows:
        if not needed:
            print(f"{name:<{name_width}}  {status}")
            continue
        split = name.split("/", 1)[1]
        count, size = _archive_file_stats(zip_paths[f"{split}.zip"])
        (root / "images").mkdir(parents=True, exist_ok=True)

        def extract_split(zip_name: str = f"{split}.zip", split_name: str = name) -> None:
            _extract_image_archive(zip_paths[zip_name], root / "images")
            if not _dir_has_file(root / "images" / split_name.split("/", 1)[1]):
                raise RuntimeError(f"COCODataModule: {split_name} 解压后没有文件")

        _run_timed_row(
            f"{name:<{name_width}}  解压中   {count} 个文件   {_format_size(size)}",
            extract_split,
            done=f"{name:<{name_width}}  解压   {count} 个文件   {_format_size(size)}",
        )


def _dataset_dir_label(dataset_dir) -> str:
    """软链接完好时带上指向，否则只给出路径。"""
    path = Path(dataset_dir).expanduser()
    shown = path.as_posix()
    if path.is_symlink() and path.exists():
        return f"{shown} -> {path.resolve().as_posix()}"
    return shown


def _format_size(n: int) -> str:
    """把字节数收成 B、KB、MB 或 GB。"""
    if n >= 1024**3:
        return f"{n / 1e9:.1f}GB"
    if n >= 1024**2:
        return f"{n / 1024**2:.0f}MB"
    if n >= 1024:
        return f"{n / 1024:.0f}KB"
    return f"{n}B"


def _format_speed(bytes_per_sec: float) -> str:
    """把每秒字节数收成 B/s、KB/s、MB/s 或 GB/s。"""
    if bytes_per_sec >= 1e9:
        return f"{bytes_per_sec / 1e9:.1f}GB/s"
    if bytes_per_sec >= 1e6:
        return f"{bytes_per_sec / 1e6:.0f}MB/s"
    if bytes_per_sec >= 1e3:
        return f"{bytes_per_sec / 1e3:.0f}KB/s"
    return f"{bytes_per_sec:.0f}B/s"


def _format_elapsed(seconds: float) -> str:
    """把秒数收成 s、m 或 h。"""
    total = max(int(seconds), 0)
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _percent(done: int, total: int | None) -> int | None:
    """按已完成和总量算百分比，总量为空时返回 None。"""
    if not total:
        return None
    return min(int(done * 100 / total), 100)


def _transfer_text(
    label: str,
    done: int,
    total: int | None,
    written: int,
    started: float,
    *,
    final: bool,
) -> str:
    """拼出一行下载进度，含大小、百分比、速度和耗时。"""
    elapsed = time.monotonic() - started
    speed = written / elapsed if elapsed > 0 else 0.0
    speed_text = _format_speed(speed)
    if final and total:
        return (
            f"{label}  {_format_size(done):>8}   {'100%':>4}   {speed_text:>7}"
            f"   {_format_elapsed(elapsed)}"
        )
    if total:
        percent = min(int(done * 100 / total), 100)
        return (
            f"{label}  {_format_size(done):>8} / {_format_size(total):<8}  {percent:>3}%"
            f"   {speed_text}"
        )
    text = f"{label}  {_format_size(done):>8}   {speed_text}"
    if final:
        text += f"   {_format_elapsed(elapsed)}"
    return text


class _LiveLine:
    """在终端上原地改一行进度。

    输出不是终端时，每过 10% 另起一行，结束再打定稿。

    Methods:
        show: 刷新当前进度行。

    Note:
        进度写到 stdout，不走 logger。
    """

    def __init__(self) -> None:
        """记下是否终端，以及非终端时下一次要打的百分比。"""
        self._tty = sys.stdout.isatty()
        self._last = ""
        self._next_tenth = 10
        self._last_emit = time.monotonic()

    def show(
        self,
        text: str,
        *,
        final: bool = False,
        percent: int | None = None,
        force: bool = False,
    ) -> None:
        """刷新当前进度行。

        Args:
            text: 这一行的正文。
            final: 为 True 时换行并定稿。
            percent: 非终端时用来决定是否另起一行。None 则按时间间隔。
            force: 非终端时也立刻打出这一行。
        """
        if self._tty:
            pad = " " * max(len(self._last) - len(text), 0)
            print(f"\r{text}{pad}", end="\n" if final else "", flush=True)
            self._last = "" if final else text
            return
        if final or force:
            print(text)
            return
        now = time.monotonic()
        emit = False
        if percent is None:
            emit = now - self._last_emit >= 10
        else:
            tenth = percent // 10 * 10
            emit = tenth >= self._next_tenth and tenth < 100
            if emit:
                self._next_tenth = tenth + 10
        if emit:
            print(text)
            self._last_emit = now


def _run_timed_row(working: str, action: Callable[[], None], *, done: str | None = None) -> None:
    """先打进行中的一行，动作结束后改成带耗时的定稿。"""
    line = _LiveLine()
    line.show(working, force=True)
    started = time.monotonic()
    action()
    elapsed = _format_elapsed(time.monotonic() - started)
    line.show(f"{done or working}   {elapsed}", final=True)


def _archive_file_stats(zip_path: Path) -> tuple[int, int]:
    """统计压缩包里的文件个数和未压缩总字节。"""
    count = 0
    size = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or info.filename.endswith("/"):
                continue
            count += 1
            size += info.file_size
    return count, size


def _content_total(response, already: int) -> int | None:
    """用 Content-Length 加上已有字节，得到整包大小。读不到时返回 None。"""
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    try:
        length = int(raw)
    except (TypeError, ValueError):
        return None
    return already + length


def _coco_dataset_root(dataset_dir) -> Path:
    """解析 COCO 根目录，不存在就创建，断掉的软链接或不是目录则报错。"""
    path = Path(dataset_dir).expanduser()
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"COCO dataset_dir not found: {path}")
    if not path.exists():
        path.mkdir(parents=True)
    root = path.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"COCO dataset_dir not found: {root}")
    return root


def _dir_has_file(directory: Path) -> bool:
    """目录存在且里面至少有一个文件。"""
    if not directory.is_dir():
        return False
    return any(path.is_file() for path in directory.iterdir())


def _labels_ready(root: Path) -> bool:
    """train2017 和 val2017 的标签目录里都已有文件。"""
    return _dir_has_file(root / "labels" / "train2017") and _dir_has_file(
        root / "labels" / "val2017"
    )


def _zip_action(root: Path, filename: str) -> tuple[Path, str]:
    """判断这个 zip 是已有、续传还是重新下载。"""
    zip_path = root / filename
    if zip_path.is_file() and zipfile.is_zipfile(zip_path):
        return zip_path, "已有"
    if zip_path.is_file() and zip_path.stat().st_size > 0:
        return zip_path, "续传"
    return zip_path, "下载"


def _download_zip(url: str, dest: Path, *, prefix: str | None = None) -> None:
    """下载到 dest。半截文件续传，进度写在终端。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    label = prefix or f"{dest.name}  下载"
    line = _LiveLine()
    started = time.monotonic()
    state = {"written": 0, "total": None}

    def on_chunk(done: int, total: int | None, written: int) -> None:
        state["written"] = written
        state["total"] = total
        line.show(
            _transfer_text(label, done, total, state["written"], started, final=False),
            percent=_percent(done, total),
        )

    resume = dest.is_file() and dest.stat().st_size > 0
    try:
        _stream_download(url, dest, resume=resume, on_chunk=on_chunk)
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not dest.is_file():
            raise
        dest.unlink()
        state["written"] = 0
        state["total"] = None
        _stream_download(url, dest, resume=False, on_chunk=on_chunk)
    done = dest.stat().st_size if dest.is_file() else 0
    line.show(
        _transfer_text(label, done, state["total"], state["written"], started, final=True),
        final=True,
    )


def _stream_download(
    url: str,
    dest: Path,
    *,
    resume: bool,
    on_chunk: Callable[[int, int | None, int], None] | None = None,
) -> None:
    """按 Range 把响应写进 dest，206 才追加，否则整包重写。"""
    existing = dest.stat().st_size if resume and dest.is_file() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", None) or response.getcode()
        appending = bool(existing and status == 206)
        mode = "ab" if appending else "wb"
        base = existing if appending else 0
        total = _content_total(response, base)
        done = base
        written = 0
        if on_chunk is not None:
            on_chunk(done, total, written)
        with dest.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                written += len(chunk)
                if on_chunk is not None:
                    on_chunk(done, total, written)


def _extract_labels(root: Path, zip_path: Path) -> None:
    """解开标签包并去掉顶层 coco/，缺 train 或 val 标签则报错。"""
    with zipfile.ZipFile(zip_path) as archive:
        names = {info.filename for info in archive.infolist()}
        if not any(name.startswith("coco/labels/train2017/") and name.endswith(".txt") for name in names):
            raise RuntimeError(
                f"COCODataModule: {zip_path} 中没有 coco/labels/train2017"
            )
        if not any(name.startswith("coco/labels/val2017/") and name.endswith(".txt") for name in names):
            raise RuntimeError(
                f"COCODataModule: {zip_path} 中没有 coco/labels/val2017"
            )
        _extract_zip_strip_prefix(archive, root, _COCO_LABEL_PREFIX)
    if not _labels_ready(root):
        raise RuntimeError(f"COCODataModule: 标签解压后划分目录里没有文件: {zip_path}")


def _extract_zip_strip_prefix(archive: zipfile.ZipFile, root: Path, prefix: str) -> None:
    """把压缩包成员解到 root，并去掉给定前缀。"""
    root = root.resolve()
    for info in archive.infolist():
        name = info.filename
        relative = name[len(prefix) :] if name.startswith(prefix) else name
        relative = relative.rstrip("/")
        if relative in ("", "."):
            continue
        dest = _safe_dest(root, relative)
        if info.is_dir() or name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out)


def _safe_dest(root: Path, relative: str) -> Path:
    """把压缩包内相对路径解析到 root 之下，绝对路径或 .. 直接报错。"""
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise RuntimeError(f"COCODataModule: 非法压缩包路径: {relative}")
    dest = (root / relative_path).resolve()
    if not dest.is_relative_to(root):
        raise RuntimeError(f"COCODataModule: 非法压缩包路径: {relative}")
    return dest


def _extract_image_archive(zip_path: Path, images_root: Path) -> None:
    """解压图像包，有 unzip 时用它跳过已存在的文件，否则用标准库。"""
    unzip = shutil.which("unzip")
    if unzip:
        completed = subprocess.run(
            [unzip, "-n", "-q", str(zip_path), "-d", str(images_root)],
            check=False,
        )
        if completed.returncode > 1:
            raise RuntimeError(
                f"COCODataModule: unzip 失败（退出码 {completed.returncode}）: {zip_path}"
            )
        return
    with zipfile.ZipFile(zip_path) as archive:
        images_root = images_root.resolve()
        for info in archive.infolist():
            relative = info.filename.rstrip("/")
            if not relative:
                continue
            dest = _safe_dest(images_root, relative)
            if info.is_dir() or info.filename.endswith("/"):
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if dest.is_file():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)


def generate_coco_csvs(dataset_dir, *, overwrite: bool = False, with_header: bool = True) -> None:
    """按图像列表在 dataset_dir 下写 train、val、test、predict CSV 和类别映射。

    train2017.txt 和 val2017.txt 里的每张图都写入，包括没有 txt 的图。那些图的标签路径仍写成
    labels/{split}/{stem}.txt，文件不存在时读作空标签。test.csv 来自 test-dev2017.txt，只有 path_img。
    不读取 JPEG。路径列相对 dataset_dir，不把软链接展开进 CSV。
    五个文件都在且 overwrite 为 False 时跳过写入，但仍检查三份图像列表。

    Args:
        dataset_dir: COCO 根目录。可以是软链接。
        overwrite: 为 True 时重新生成已存在的 CSV。
        with_header: 为 True 时进度里先打数据目录。prepare_data 已打过目录时传 False。

    Raises:
        FileNotFoundError: dataset_dir 不存在。
        FileNotFoundError: 三份图像列表缺一。
        ValueError: 图像列表里的路径不以 images/ 开头。
    """
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"COCO dataset_dir not found: {root}")
    _require_coco_image_lists(root)

    train_csv_path = root / "train.csv"
    val_csv_path = root / "val.csv"
    test_csv_path = root / "test.csv"
    predict_csv_path = root / "predict.csv"
    map_csv_path = root / "map_class_id_to_class_name.csv"
    outputs = (
        (train_csv_path, None),
        (val_csv_path, None),
        (test_csv_path, None),
        (predict_csv_path, None),
        (map_csv_path, None),
    )
    if not overwrite and all(path.is_file() for path, _count in outputs):
        _print_csv_block(
            [(path.name, None, "跳过") for path, _count in outputs],
            dataset_dir,
            with_header=with_header,
        )
        return

    train_rows = _collect_coco_split_rows(root, "train2017")
    val_rows = _collect_coco_split_rows(root, "val2017")
    test_rows = _collect_coco_image_rows(root, _COCO_TEST_LIST)
    predict_rows = [{"path_img": row["path_img"]} for row in val_rows]
    class_to_idx = {name: index for index, name in enumerate(COCO80_CLASS_NAMES)}

    pd.DataFrame(train_rows, columns=["path_img", "path_label_detect_yolo"]).to_csv(
        train_csv_path, index=False
    )
    pd.DataFrame(val_rows, columns=["path_img", "path_label_detect_yolo"]).to_csv(
        val_csv_path, index=False
    )
    pd.DataFrame(test_rows, columns=["path_img"]).to_csv(test_csv_path, index=False)
    pd.DataFrame(predict_rows, columns=["path_img"]).to_csv(predict_csv_path, index=False)
    ObjectDetectDataModule._write_map_class_id_to_class_name_csv(map_csv_path, class_to_idx)

    _print_csv_block(
        [
            (train_csv_path.name, len(train_rows), "写入"),
            (val_csv_path.name, len(val_rows), "写入"),
            (test_csv_path.name, len(test_rows), "写入"),
            (predict_csv_path.name, len(predict_rows), "写入"),
            (map_csv_path.name, len(class_to_idx), "写入"),
        ],
        dataset_dir,
        with_header=with_header,
    )


def _print_csv_block(
    rows: list[tuple[str, int | None, str]],
    dataset_dir,
    *,
    with_header: bool,
) -> None:
    """在终端打出 CSV 这一块。with_header 为真时先打数据目录。"""
    print(_COCO_BAR)
    if with_header:
        print(f"COCO  {_dataset_dir_label(dataset_dir)}")
    print("CSV")
    name_width = max(len(name) for name, _count, _action in rows)
    counts = [count for _name, count, _action in rows if count is not None]
    count_width = max((len(str(count)) for count in counts), default=0)
    for name, count, action in rows:
        if count is None:
            print(f"{name:<{name_width}}  {action}")
        else:
            print(f"{name:<{name_width}}  {count:>{count_width}}  {action}")
    print(_COCO_BAR)


def _require_coco_image_lists(root: Path) -> None:
    """三份图像列表缺一则报错。"""
    names = (*_COCO_SPLIT_LISTS.values(), _COCO_TEST_LIST)
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"COCO image list not found: {path}")


def _iter_coco_list_images(root: Path, list_name: str):
    """逐行读图像列表。去掉 ./ 前缀，路径必须以 images/ 开头。"""
    list_path = root / list_name
    for line in list_path.read_text(encoding="utf-8").splitlines():
        rel = line.strip()
        if not rel:
            continue
        if rel.startswith("./"):
            rel = rel[2:]
        img = Path(rel)
        if not img.parts or img.parts[0] != "images":
            raise ValueError(f"COCO image list entry must start with images/: {line}")
        yield img


def _collect_coco_image_rows(root: Path, list_name: str) -> list[dict]:
    """只写 path_img，因为 test-dev2017.txt 没有检测框。"""
    return [{"path_img": img.as_posix()} for img in _iter_coco_list_images(root, list_name)]


def _collect_coco_split_rows(root: Path, split: str) -> list[dict]:
    """按官方图像列表写行，没有 txt 的图也保留，标签路径按同名 txt 书写。"""
    rows: list[dict] = []
    for img in _iter_coco_list_images(root, _COCO_SPLIT_LISTS[split]):
        label = Path("labels", *img.parts[1:]).with_suffix(".txt")
        rows.append(
            {
                "path_img": img.as_posix(),
                "path_label_detect_yolo": label.as_posix(),
            }
        )
    return rows


class COCODataModule(ObjectDetectDataModule):
    """下载并解压 COCO 2017，生成检测 CSV，再沿用目标检测流程。

    五个划分目录都已有文件时，prepare_data 不下载、不写 CSV、也不打印。
    缺任何一个则下载四个 zip、解压，并生成 CSV。setup 由父类完成。

    Methods:
        prepare_data: 数据齐则返回，否则下载、解压并生成 CSV。

    Attributes:
        dataset_dir: 含压缩包、images/、labels/ 和 CSV 的目录。可以是软链接。

    Note:
        默认目录是 datasets/COCO/coco。CSV 和压缩包都在这一层。
        train.csv、val.csv 含 path_img 和 path_label_detect_yolo。
        test.csv 只有 path_img，来自 test-dev2017.txt，没有公开检测框。
        predict.csv 只有 path_img，来自验证集。类别映射是 COCO 80 类。
        写 CSV 与 datasets/COCO/coco_to_csv.py 共用 generate_coco_csvs。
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
        batch_size: int = 16,
        num_workers: int = 4,
        key_map=None,
        predict_key_map=None,
        map_class_id_to_class_name=None,
        norm_mean=None,
        norm_std=None,
        mosaic: float = 0.0,
        mosaic_size: int = 640,
        channels: int = 3,
        dataset_dir: str = "datasets/COCO/coco",
    ) -> None:
        """记下检测配置和 COCO 根目录。

        Args:
            train_csv_paths: 训练集 CSV。须与 prepare_data 写出的位置一致。
            val_csv_paths: 验证集 CSV。
            test_csv_paths: 测试集 CSV。实验里通常仍指向 val.csv。
            predict_csv_paths: 预测集 CSV。
            transform_train: 训练集变换。拼图在数据集内完成，这里只处理拼完后的一张图。
            transform_val: 验证集变换。
            transform_test: 测试集变换。None 时沿用 transform_val。
            transform_predict: 预测集变换。None 时沿用 transform_val。
            batch_size: 各 DataLoader 的 batch。
            num_workers: DataLoader 的 worker 数。
            key_map: 训练、验证、测试的列名映射。None 用数据集默认映射。
            predict_key_map: 预测表列名映射。
            map_class_id_to_class_name: None、dict，或类别映射 CSV 路径。setup 时解析。
            norm_mean: 可视化反归一化的均值。
            norm_std: 可视化反归一化的方差。
            mosaic: 训练集拼图概率，0 到 1。
            mosaic_size: 拼图前每张图的长边。
            channels: 读图通道数，1 或 3。
            dataset_dir: 含压缩包、images/、labels/ 和 CSV 的目录。
        """
        super().__init__(
            key_map=key_map,
            predict_key_map=predict_key_map,
            map_class_id_to_class_name=map_class_id_to_class_name,
            norm_mean=norm_mean,
            norm_std=norm_std,
            mosaic=mosaic,
            mosaic_size=mosaic_size,
            channels=channels,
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
        """五个划分都有文件时直接返回。否则下载、解压并生成 CSV。

        Raises:
            FileNotFoundError: dataset_dir 不可用，或图像列表缺失。
            RuntimeError: 压缩包无效，或解压后划分目录里没有文件。
            ValueError: 图像列表里的路径不以 images/ 开头。
        """
        if coco_splits_ready(self.dataset_dir):
            return
        ensure_coco_files(self.dataset_dir)
        generate_coco_csvs(self.dataset_dir, overwrite=True, with_header=False)
