# -*- coding: utf-8 -*-
"""
@File    :   weight_loader.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按 stages 把预训练权重写入 nn.Module。
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

WEIGHT_FORMATS = frozenset({"official", "dense", "torch_pruning"})
WEIGHT_GLOBAL_KEYS = frozenset({"map_location", "strict"})
WEIGHT_OPTS_BY_FORMAT: Dict[str, frozenset[str]] = {
    "official": frozenset({"url", "src_key_prefix", "src_key_slice_start"}),
    "dense": frozenset({"src_key_prefix", "src_key_slice_start"}),
    "torch_pruning": frozenset(),
}

_STEP_KEYS = frozenset({"format", "path", "opts"})
_DISALLOWED_TOP_LEVEL_WEIGHT_KEYS = ("format", "path", "opts")


class _StepSettings(NamedTuple):
    """一步加载要用的设备、strict、键前缀和切片起点。"""

    map_location: Any
    strict: bool
    src_key_prefix: str
    src_key_slice_start: int


class WeightLoader:
    """按 stages 顺序把预训练权重写入 nn.Module。

    Methods:
        load: 按 steps 把权重写入模块。

    Attributes:
        steps: 校验后的加载步骤。每一步含 format、path，以及该格式的选项。
    """

    def __init__(
        self,
        stages: List[Dict[str, Any]],
        map_location: str = "cpu",
        strict: bool = False,
    ) -> None:
        """校验配置并保存加载步骤。

        Args:
            stages: 按顺序执行的加载步骤。每步含 format 和 path。
            map_location: 读入权重时使用的设备。
            strict: 为 True 时，键或形状对不上则报错。
        """
        # 先检查配置，再把 map_location、strict 和 opts 展平进每一步。
        cfg = {"map_location": map_location, "strict": strict, "stages": stages}
        self._validate_stages_config(cfg)
        self.steps = self._flatten_stages(cfg)

    def load(self, module: nn.Module) -> None:
        """按 steps 把权重写入 module。

        Args:
            module: 接收权重的模块。
        """
        for i, step in enumerate(self.steps):
            logger.info(
                "weight step %d/%d format=%s path=%s",
                i + 1,
                len(self.steps),
                step["format"],
                step["path"],
            )
            self._apply_step(module, step)

    @classmethod
    def _validate_stages_config(cls, cfg: Dict[str, Any]) -> None:
        """检查权重配置。不合法直接抛异常。"""
        if not cfg:
            raise ValueError("weight_loader config must not be empty.")

        # 顶层只能有 map_location、strict、stages。format、path、opts 必须写在每一步里。
        disallowed = [k for k in _DISALLOWED_TOP_LEVEL_WEIGHT_KEYS if k in cfg]
        if disallowed:
            keys = ", ".join(repr(k) for k in disallowed)
            raise ValueError(
                f"weight_loader: top-level {keys} not allowed; "
                "use stages (each step needs format and path)."
            )

        allowed_top = WEIGHT_GLOBAL_KEYS | {"stages"}
        unknown = set(cfg.keys()) - allowed_top
        if unknown:
            raise ValueError(
                f"weight_loader: unknown top-level keys {sorted(unknown)}; "
                f"allowed: {sorted(allowed_top)}."
            )

        raw_stages = cfg.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError("weight_loader must include non-empty 'stages'.")
        for index, step in enumerate(raw_stages):
            if not isinstance(step, dict):
                raise TypeError(f"stages[{index}] must be a dict.")
            # 每一步要有 format 和 path。
            fmt = step.get("format")
            path = step.get("path")
            if not fmt or not path:
                raise ValueError(f"stages[{index}] requires 'format' and 'path'.")
            if fmt not in WEIGHT_FORMATS:
                raise ValueError(
                    f"stages[{index}].format {fmt!r} invalid; "
                    f"expected one of {sorted(WEIGHT_FORMATS)}."
                )

            extra = set(step.keys()) - _STEP_KEYS
            if extra:
                raise ValueError(
                    f"stages[{index}]: unexpected keys {sorted(extra)}; "
                    "put format-specific options under 'opts'."
                )

            opts = step.get("opts")
            if opts is None:
                opts = {}
            elif not isinstance(opts, dict):
                raise TypeError(f"stages[{index}].opts must be a dict.")

            # opts 的键由 format 决定。map_location、strict 只能放在顶层。
            for key in opts:
                if key in WEIGHT_GLOBAL_KEYS:
                    raise ValueError(
                        f"stages[{index}].opts.{key} belongs at weight_loader top level "
                        f"(map_location / strict), not in opts."
                    )
                if key not in WEIGHT_OPTS_BY_FORMAT[fmt]:
                    raise ValueError(
                        f"stages[{index}].opts.{key} is not valid for format {fmt!r}; "
                        f"allowed: {sorted(WEIGHT_OPTS_BY_FORMAT[fmt])}."
                    )

    @classmethod
    def _flatten_stages(cls, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把顶层的 map_location、strict 和每一步的 opts 展平进步骤。"""
        global_opts = {k: cfg[k] for k in WEIGHT_GLOBAL_KEYS if k in cfg}
        steps = []
        for step in cfg["stages"]:
            opts = step.get("opts") or {}
            steps.append(
                {**global_opts, "format": step["format"], "path": step["path"], **opts}
            )
        return steps

    def _apply_step(self, module: nn.Module, step: Dict[str, Any]) -> None:
        fmt = step["format"]
        path = Path(step["path"])

        # official 可以按 url 下载。其余格式的文件必须已经存在。
        if fmt != "official" and not path.is_file():
            raise FileNotFoundError(f"Weight file not found: {path}")

        # 按 format 调用 _load_step_official、_load_step_dense 或 _load_step_torch_pruning。
        handler = getattr(self, f"_load_step_{fmt}", None)
        if handler is None:
            raise ValueError(f"Unhandled weight format: {fmt!r}")
        handler(module, path, step)

    @staticmethod
    def _step_load_settings(step: Dict[str, Any]) -> _StepSettings:
        # 默认值集中在这里。调用处按字段名取这一步要用的项。
        return _StepSettings(
            map_location=step.get("map_location", "cpu"),
            strict=step.get("strict", False),
            src_key_prefix=step.get("src_key_prefix", "layers."),
            src_key_slice_start=int(step.get("src_key_slice_start", 0)),
        )

    @staticmethod
    def _torch_load(path: Union[str, Path], map_location: Any) -> Any:
        # 全文件只在这里调用 torch.load。
        return torch.load(str(path), map_location=map_location, weights_only=False)

    @classmethod
    def _read_state_dict(
        cls, path: Union[str, Path], map_location: Any
    ) -> Dict[str, Any]:
        """读权重文件并取出 state_dict，不去 Lightning 的 model. 前缀。"""
        payload = cls._torch_load(path, map_location)
        return cls._checkpoint_state_dict(payload, strip_model_prefix=False)

    @staticmethod
    def _ensure_official_file(path: str, url: str | None) -> None:
        # 本地已有文件就直接用，否则按 url 下载。
        if os.path.isfile(path):
            logger.info("using local official weights at %s", path)
            return
        if url:
            logger.info("downloading official weights from %s", url)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            urllib.request.urlretrieve(url, path)
            return
        raise FileNotFoundError(
            f"Weight file not found at {path} and no 'url' provided."
        )

    @staticmethod
    def _checkpoint_state_dict(
        payload: Any, *, strip_model_prefix: bool
    ) -> Dict[str, Any]:
        # 取出 state_dict。strip_model_prefix 时去掉 Lightning 的 model. 前缀。
        if not isinstance(payload, dict):
            raise ValueError("权重格式无效：需要 state_dict 或 Lightning checkpoint。")
        inner = payload.get("state_dict")
        if isinstance(inner, dict):
            if strip_model_prefix:
                prefixed = {
                    k.removeprefix("model."): v
                    for k, v in inner.items()
                    if k.startswith("model.")
                }
                return prefixed or inner
            return inner
        return payload

    @staticmethod
    def _match_state_dict(
        module: nn.Module,
        source: Dict[str, Any],
        *,
        prefix: str,
        slice_start: int,
    ) -> tuple[Dict[str, Any], List[str], List[tuple[str, tuple[int, ...], tuple[int, ...]]]]:
        """形状和键都对上的写入 ``mapped``。键不存在、形状不同的张量留给模型原值。"""
        model_sd = module.state_dict()
        mapped: Dict[str, Any] = {}
        missing: List[str] = []
        mismatch: List[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        for src_key, value in source.items():
            dst_key = prefix + src_key[slice_start:]
            if dst_key not in model_sd:
                missing.append(dst_key)
                continue
            file_shape = tuple(value.shape)
            model_shape = tuple(model_sd[dst_key].shape)
            if file_shape != model_shape:
                mismatch.append((dst_key, file_shape, model_shape))
                continue
            mapped[dst_key] = value
        return mapped, missing, mismatch

    @staticmethod
    def _log_load_match(
        step: Dict[str, Any],
        source_count: int,
        written: int,
        missing: List[str],
        mismatch: List[tuple[str, tuple[int, ...], tuple[int, ...]]],
        prefix: str,
        slice_start: int,
    ) -> None:
        """全部命中打 INFO。有跳过或一个都没写入时，摘要和明细打 WARNING。"""
        text = (
            "loaded %d/%d, missing_key=%d, shape_mismatch=%d, "
            "prefix=%r, slice=%d, path=%s"
        )
        if written == 0:
            text += "; check src_key_prefix and src_key_slice_start"
        log = logger.warning if missing or mismatch or written == 0 else logger.info
        log(
            text,
            written,
            source_count,
            len(missing),
            len(mismatch),
            prefix,
            slice_start,
            step["path"],
        )
        for dst_key, file_shape, model_shape in mismatch:
            logger.warning(
                "shape mismatch, kept initial value: %s file=%s model=%s",
                dst_key,
                file_shape,
                model_shape,
            )
        if not missing:
            return
        shown = ", ".join(missing[:5])
        if len(missing) > 5:
            logger.warning(
                "key not in model (5 shown of %d): %s",
                len(missing),
                shown,
            )
            return
        logger.warning("key not in model: %s", shown)

    def _load_mapped_state_dict(
        self, module: nn.Module, source: Dict[str, Any], step: Dict[str, Any]
    ) -> None:
        # 按前缀和切片对齐键名，形状一致的写入模块。
        settings = self._step_load_settings(step)
        if settings.src_key_slice_start < 0:
            raise ValueError("'src_key_slice_start' must be a non-negative integer.")
        mapped, missing, mismatch = self._match_state_dict(
            module,
            source,
            prefix=settings.src_key_prefix,
            slice_start=settings.src_key_slice_start,
        )
        module.load_state_dict(mapped, strict=settings.strict)
        self._log_load_match(
            step,
            len(source),
            len(mapped),
            missing,
            mismatch,
            settings.src_key_prefix,
            settings.src_key_slice_start,
        )

    def _load_step_official(
        self, module: nn.Module, _path: Path, step: Dict[str, Any]
    ) -> None:
        # 官方权重。文件名含 yolo 时用 ultralytics 读取，否则按 state_dict 对齐写入。
        file_path = step["path"]
        settings = self._step_load_settings(step)
        self._ensure_official_file(file_path, step.get("url"))

        if "yolo" in file_path.lower():
            from ultralytics import YOLO

            source_state_dict = YOLO(file_path).state_dict()
        else:
            source_state_dict = self._read_state_dict(file_path, settings.map_location)

        self._load_mapped_state_dict(module, source_state_dict, step)

    def _load_step_torch_pruning(
        self, module: nn.Module, source_path: Path, step: Dict[str, Any]
    ) -> None:
        # 剪枝权重由 torch_pruning 按原键名写回，不做前缀对齐。
        import torch_pruning as tp

        settings = self._step_load_settings(step)
        state_dict = self._read_state_dict(source_path, settings.map_location)
        tp.load_state_dict(module, state_dict=state_dict)

    def _load_step_dense(
        self, module: nn.Module, source_path: Path, step: Dict[str, Any]
    ) -> None:
        # Lightning checkpoint 去掉 model. 前缀后直接加载。普通 state_dict 再做键名对齐。
        settings = self._step_load_settings(step)
        payload = self._torch_load(source_path, settings.map_location)
        if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
            state = self._checkpoint_state_dict(payload, strip_model_prefix=True)
            module.load_state_dict(state, strict=settings.strict)
            return
        state = self._checkpoint_state_dict(payload, strip_model_prefix=False)
        self._load_mapped_state_dict(module, state, step)
