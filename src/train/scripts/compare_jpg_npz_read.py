#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    :   compare_jpg_npz_read.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   对比 JPEG 与 NPZ 读图的耗时、吞吐和文件大小。
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from lovely_deep_learning.utils.image import read_bgr

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
_IMAGE_SUFFIXES = {".jpg", ".jpeg"}
_NPZ_KEY = "img"
_METHODS = ("jpg_train", "jpg_cv2", "npz", "npz_compressed")
_METHOD_LABELS = {
    "jpg_train": "JPEG 训练读图 read_bgr",
    "jpg_cv2": "JPEG 仅 cv2.imread",
    "npz": "NPZ 未压缩",
    "npz_compressed": "NPZ zlib 压缩",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="对比 JPEG 与 NPZ 读图性能。先把抽样 JPEG 转成 NPZ，再测读取。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=ROOT / "datasets/IMAGENETTE/imagenette2-320/val",
        help="JPEG 目录，递归收集 .jpg / .jpeg",
    )
    parser.add_argument("--num", type=int, default=200, help="抽样张数")
    parser.add_argument("--repeats", type=int, default=3, help="每种读法计时重复次数，取中位数")
    parser.add_argument("--seed", type=int, default=0, help="抽样和随机读顺序的种子")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "tmp/jpg_npz_read",
        help="NPZ 和结果 JSON 的目录",
    )
    parser.add_argument("--workers", type=int, default=0, help="读图进程数。0 表示单进程")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="工作目录里已有对应 NPZ 时跳过转换",
    )
    return parser.parse_args(argv)


def collect_jpegs(img_dir: Path) -> list[Path]:
    """递归收集目录里的 JPEG，按路径排序。

    Args:
        img_dir: 已存在的目录。

    Returns:
        JPEG 路径列表。

    Raises:
        FileNotFoundError: 目录不存在。
        ValueError: 目录里没有 JPEG。
    """
    root = img_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{root}")
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"目录里没有 JPEG：{root}")
    return paths


def sample_jpegs(paths: list[Path], num: int, seed: int) -> list[Path]:
    """按种子无放回抽样。张数不够时用全部。"""
    if num <= 0:
        raise ValueError(f"--num 须为正数，收到 {num}")
    if num >= len(paths):
        return list(paths)
    rng = random.Random(seed)
    return sorted(rng.sample(paths, num))


def convert_jpegs(jpegs: list[Path], work_dir: Path, reuse: bool) -> dict[str, list[Path]]:
    """把 JPEG 解码成 BGR uint8，写成未压缩和压缩 NPZ。

    Returns:
        jpg、npz、npz_compressed 三组路径，顺序与抽样一致。
    """
    npz_dir = work_dir / "npz"
    zip_dir = work_dir / "npz_compressed"
    npz_dir.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)
    npz_paths: list[Path] = []
    zip_paths: list[Path] = []
    for index, jpeg in enumerate(jpegs):
        stem = f"{index:06d}"
        npz_path = npz_dir / f"{stem}.npz"
        zip_path = zip_dir / f"{stem}.npz"
        if not (reuse and npz_path.is_file() and zip_path.is_file()):
            image = _decode_train(str(jpeg))
            np.savez(npz_path, **{_NPZ_KEY: image})
            np.savez_compressed(zip_path, **{_NPZ_KEY: image})
        npz_paths.append(npz_path)
        zip_paths.append(zip_path)
        if (index + 1) % 50 == 0 or index + 1 == len(jpegs):
            logger.info("已准备 NPZ %d/%d", index + 1, len(jpegs))
    _check_npz_matches(jpegs[0], npz_paths[0])
    return {"jpg": jpegs, "npz": npz_paths, "npz_compressed": zip_paths}


def run_benchmarks(
    groups: dict[str, list[Path]],
    repeats: int,
    seed: int,
    workers: int,
) -> list[dict]:
    """对每种读法和访问顺序计时，返回中位数结果。"""
    if repeats <= 0:
        raise ValueError(f"--repeats 须为正数，收到 {repeats}")
    if workers < 0:
        raise ValueError(f"--workers 不能为负，收到 {workers}")
    rows: list[dict] = []
    for method in _METHODS:
        paths = _paths_for_method(groups, method)
        for order in ("sequential", "random"):
            rows.append(
                _bench_method(method, paths, order, repeats, seed, workers)
            )
    return rows


def summarize_storage(groups: dict[str, list[Path]]) -> dict[str, dict[str, float]]:
    """统计三组文件的总大小和平均大小，单位字节。"""
    summary: dict[str, dict[str, float]] = {}
    for name, paths in groups.items():
        sizes = [path.stat().st_size for path in paths]
        summary[name] = {
            "count": float(len(sizes)),
            "total_bytes": float(sum(sizes)),
            "mean_bytes": float(sum(sizes) / len(sizes)),
        }
    return summary


def format_report(
    img_dir: Path,
    groups: dict[str, list[Path]],
    storage: dict[str, dict[str, float]],
    rows: list[dict],
    workers: int,
) -> str:
    """把存储和读图结果收成可打印的文本。"""
    lines = [
        f"图片目录  {img_dir}",
        f"样本数    {len(groups['jpg'])}",
        f"进程数    {workers if workers > 0 else 1}",
        "",
        "文件大小",
        f"  JPEG            平均 {_kb(storage['jpg']['mean_bytes']):8.1f} KB    合计 {_mb(storage['jpg']['total_bytes']):7.2f} MB",
        f"  NPZ 未压缩      平均 {_kb(storage['npz']['mean_bytes']):8.1f} KB    合计 {_mb(storage['npz']['total_bytes']):7.2f} MB",
        f"  NPZ zlib 压缩   平均 {_kb(storage['npz_compressed']['mean_bytes']):8.1f} KB    合计 {_mb(storage['npz_compressed']['total_bytes']):7.2f} MB",
        "",
        f"{'读法':<28} {'顺序':<12} {'张/秒':>10} {'毫秒/张':>10} {'相对训练JPEG':>14}",
    ]
    baseline = _baseline_ips(rows)
    for row in rows:
        speedup = row["images_per_sec"] / baseline[row["order"]]
        lines.append(
            f"{_METHOD_LABELS[row['method']]:<28} {row['order']:<12} "
            f"{row['images_per_sec']:10.1f} {row['ms_per_image']:10.3f} {speedup:13.2f}x"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """抽样、转换、计时并打印对比结果。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        jpegs = sample_jpegs(collect_jpegs(args.img_dir), args.num, args.seed)
        work_dir = args.work_dir.expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        groups = convert_jpegs(jpegs, work_dir, args.reuse)
        storage = summarize_storage(groups)
        rows = run_benchmarks(groups, args.repeats, args.seed, args.workers)
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    report = format_report(args.img_dir, groups, storage, rows, args.workers)
    print(report)
    result_path = work_dir / "result.json"
    payload = {
        "img_dir": str(args.img_dir.expanduser().resolve()),
        "num": len(jpegs),
        "repeats": args.repeats,
        "seed": args.seed,
        "workers": args.workers,
        "storage": storage,
        "reads": rows,
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果已写入 %s", result_path)
    return 0


def _decode_train(path: str) -> np.ndarray:
    """按训练路径解码 JPEG。失败时抛出 FileNotFoundError。"""
    image = read_bgr(path)
    if image is None:
        raise FileNotFoundError(f"图像解不开：{path}")
    return image


def _check_npz_matches(jpeg: Path, npz_path: Path) -> None:
    """确认第一张 NPZ 与训练读图结果一致。"""
    decoded = _decode_train(str(jpeg))
    loaded = _read_npz(str(npz_path))
    if decoded.shape != loaded.shape or not np.array_equal(decoded, loaded):
        raise ValueError(f"NPZ 与 JPEG 解码结果不一致：{jpeg} vs {npz_path}")


def _paths_for_method(groups: dict[str, list[Path]], method: str) -> list[str]:
    """返回某种读法对应的文件路径。"""
    if method in {"jpg_train", "jpg_cv2"}:
        return [str(path) for path in groups["jpg"]]
    if method == "npz":
        return [str(path) for path in groups["npz"]]
    return [str(path) for path in groups["npz_compressed"]]


def _bench_method(
    method: str,
    paths: list[str],
    order: str,
    repeats: int,
    seed: int,
    workers: int,
) -> dict:
    """预热后重复计时，返回中位数吞吐。"""
    sequence = _ordered_paths(paths, order, seed)
    _read_many(method, sequence, workers)
    elapsed = [_time_reads(method, sequence, workers) for _ in range(repeats)]
    median = statistics.median(elapsed)
    count = len(sequence)
    return {
        "method": method,
        "order": order,
        "count": count,
        "repeats": repeats,
        "median_seconds": median,
        "images_per_sec": count / median,
        "ms_per_image": median * 1000.0 / count,
        "seconds": elapsed,
    }


def _ordered_paths(paths: list[str], order: str, seed: int) -> list[str]:
    """顺序读保持原序，随机读按种子打乱。"""
    sequence = list(paths)
    if order == "random":
        random.Random(seed).shuffle(sequence)
    return sequence


def _time_reads(method: str, paths: list[str], workers: int) -> float:
    """返回读完这一组路径的墙钟秒数。"""
    start = time.perf_counter()
    _read_many(method, paths, workers)
    return time.perf_counter() - start


def _read_many(method: str, paths: list[str], workers: int) -> None:
    """单进程或多进程读完一组路径。"""
    if workers <= 1:
        for path in paths:
            _read_one(method, path)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_read_one_pair, [(method, path) for path in paths], chunksize=8))


def _read_one_pair(item: tuple[str, str]) -> None:
    """给进程池用的读图入口。"""
    _read_one(item[0], item[1])


def _read_one(method: str, path: str) -> None:
    """读一张图，并取一个像素，避免只打开文件。"""
    if method == "jpg_train":
        image = _decode_train(path)
    elif method == "jpg_cv2":
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise FileNotFoundError(f"图像解不开：{path}")
    else:
        image = _read_npz(path)
    _ = int(image.reshape(-1)[0])


def _read_npz(path: str) -> np.ndarray:
    """读取 NPZ 里的图像数组。"""
    with np.load(path, allow_pickle=False) as payload:
        image = np.asarray(payload[_NPZ_KEY])
    if image.size == 0:
        raise ValueError(f"NPZ 图像为空：{path}")
    return image


def _baseline_ips(rows: list[dict]) -> dict[str, float]:
    """每种访问顺序下，训练 JPEG 读图的张/秒。"""
    return {
        row["order"]: row["images_per_sec"]
        for row in rows
        if row["method"] == "jpg_train"
    }


def _kb(num_bytes: float) -> float:
    """字节转 KB。"""
    return num_bytes / 1024.0


def _mb(num_bytes: float) -> float:
    """字节转 MB。"""
    return num_bytes / (1024.0 * 1024.0)


if __name__ == "__main__":
    raise SystemExit(main())
