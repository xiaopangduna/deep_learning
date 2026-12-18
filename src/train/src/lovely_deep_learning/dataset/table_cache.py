# -*- coding: utf-8 -*-
"""
@File    :   table_cache.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   分类样本表 cache 的 hash、读取和写入。
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TABLE_CACHE_VERSION = "1"
_HASH_CHUNK = 1 << 20
_TRAIN_ROOT = Path(__file__).resolve().parents[3]


def default_table_cache_dir() -> Path:
    """返回分类样本表 cache 的默认目录。"""
    return _TRAIN_ROOT / "cache" / "image_classifier"


def file_sha256(path: Path) -> str:
    """返回文件内容的 sha256 十六进制摘要。

    Args:
        path: 已存在的文件。

    Returns:
        小写十六进制摘要。
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_table_cache_spec(
    csv_paths: Sequence[Path],
    build: Mapping[str, Any],
) -> dict[str, Any]:
    """生成分类样本表 cache 的校验说明。

    Args:
        csv_paths: 已 resolve 的 CSV 路径，顺序与构造时一致。
        build: 建表用到的构造参数。

    Returns:
        含 version、csv、build 的说明。
    """
    csv_items = [
        {"path": str(path), "sha256": file_sha256(path)}
        for path in csv_paths
    ]
    return {
        "version": TABLE_CACHE_VERSION,
        "csv": csv_items,
        "build": _canonical(dict(build)),
    }


def table_cache_hash(spec: Mapping[str, Any]) -> str:
    """把校验说明稳定序列化后计算 sha256。

    Args:
        spec: ``build_table_cache_spec`` 的返回值。

    Returns:
        小写十六进制摘要。
    """
    payload = json.dumps(_canonical(dict(spec)), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def table_cache_path(cache_hash: str, cache_dir: str | Path | None = None) -> Path:
    """返回某次 hash 对应的 cache 文件路径。

    Args:
        cache_hash: ``table_cache_hash`` 的结果。
        cache_dir: cache 目录。None 时使用默认目录。

    Returns:
        ``<cache_dir>/<hash>.cache``。
    """
    root = default_table_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    return root / f"{cache_hash}.cache"


def load_table_cache(path: Path, expected_hash: str) -> dict[str, Any] | None:
    """读取分类样本表 cache。未命中时返回 None。

    Args:
        path: cache 文件路径。
        expected_hash: 当前数据和建表参数算出的 hash。

    Returns:
        命中时返回 cache 内容。文件不存在、损坏、版本或 hash 不一致时返回 None。
    """
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
        logger.warning("分类样本表 cache 无法读取，将重新建表：%s（%s）", path, exc)
        return None
    if not isinstance(payload, dict):
        logger.warning("分类样本表 cache 格式无效，将重新建表：%s", path)
        return None
    if payload.get("version") != TABLE_CACHE_VERSION or payload.get("hash") != expected_hash:
        return None
    required = ("has_label", "class_map", "positive_table", "n_positive", "kept_image_paths")
    if any(key not in payload for key in required):
        logger.warning("分类样本表 cache 缺少字段，将重新建表：%s", path)
        return None
    return payload


def save_table_cache(path: Path, payload: Mapping[str, Any]) -> None:
    """把分类样本表 cache 写到 path。目录不可写时只记日志。

    Args:
        path: 目标 cache 文件。
        payload: 含 version、hash 和正样本表的内容。
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("wb") as handle:
            pickle.dump(dict(payload), handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
        logger.info("已写入分类样本表 cache：%s", path)
    except OSError as exc:
        logger.warning("分类样本表 cache 未能写入 %s：%s", path, exc)


def _canonical(value: Any) -> Any:
    """把建表参数收成可稳定 JSON 序列化的结构。"""
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda item: str(item[0]))
        return {str(key): _canonical(item) for key, item in items}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
