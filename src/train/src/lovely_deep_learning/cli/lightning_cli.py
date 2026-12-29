"""LightningCLI subclass registering custom Trainer subcommands."""

from __future__ import annotations

import csv
import importlib
import inspect
import os
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from jsonargparse import Namespace
from lightning.pytorch import Callback
from lightning.pytorch.cli import LightningCLI, SaveConfigCallback
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from lovely_deep_learning.callback.common import allocate_archive, checkpoint_root, create_checkpoint_archive
from lovely_deep_learning.cli.trainer import LovelyTrainer

_Mapping = (dict, Namespace)


class _ResumeWriter(ExperimentWriter):
    def _check_log_dir_exists(self):
        with open(self.metrics_file_path, newline="", encoding="utf-8") as stream:
            self.metrics_keys = next(csv.reader(stream), [])


class _ArchiveManifest(Callback):
    def _write(self, trainer, stage):
        if trainer.is_global_zero:
            create_checkpoint_archive(trainer, stage)

    def on_test_start(self, trainer, pl_module):
        self._write(trainer, "test")

    def on_predict_start(self, trainer, pl_module):
        self._write(trainer, "predict")

    def on_validation_start(self, trainer, pl_module):
        self._write(trainer, "validate")


class LovelyLightningCLI(LightningCLI):
    """CLI with ``fit`` / ``validate`` / ``test`` / ``predict`` / ``export`` / ``prune``."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("trainer_class", LovelyTrainer)
        super().__init__(*args, **kwargs)

    @staticmethod
    def subcommands():
        commands = dict(LightningCLI.subcommands())
        commands["export"] = {"model", "datamodule"}
        commands["prune"] = {"model", "datamodule"}
        return commands

    def before_instantiate_classes(self) -> None:
        """在 logger 创建文件前统一本地 checkpoint 的运行目录。"""
        config = self.config[self.subcommand] if self.subcommand and self.subcommand in self.config else self.config
        trainer = config["trainer"] if isinstance(config, _Mapping) and "trainer" in config else None
        self.run_dir = None
        if not isinstance(trainer, _Mapping):
            return
        loggers = trainer.get("logger")
        path = config.get("ckpt_path")
        if (self.subcommand not in ("fit", "test", "predict", "validate")
                or not path or not Path(path).is_file() or trainer.get("fast_dev_run")):
            align_logger_versions(loggers)
            return
        ckpt = Path(path).resolve()
        if self.subcommand == "fit":
            if ckpt.parent.name != "checkpoints":
                align_logger_versions(loggers)
                return
            self.run_dir = checkpoint_root(ckpt)
        elif rank_zero_only.rank == 0:
            self.run_dir = allocate_archive(ckpt, self.subcommand)
        else:
            return
        if loggers is True or loggers is None:
            loggers = {"class_path": "lightning.pytorch.loggers.TensorBoardLogger", "init_args": {}}
            trainer["logger"] = loggers
        if loggers is False or loggers == []:
            trainer["default_root_dir"] = str(self.run_dir)
            return
        for item in loggers if isinstance(loggers, list) else [loggers]:
            if item["class_path"].split(".")[-1] in ("TensorBoardLogger", "CSVLogger"):
                args = item["init_args"]
                args["save_dir"] = str(self.run_dir.parent)
                args["name"] = ""
                args["version"] = self.run_dir.name
                if "sub_dir" in args:
                    args["sub_dir"] = None

    def instantiate_trainer(self, **kwargs):
        trainer = super().instantiate_trainer(**kwargs)
        if self.run_dir is None:
            return trainer
        if self.subcommand != "fit":
            trainer.checkpoint_run_dir = self.run_dir
            trainer.callbacks.append(_ArchiveManifest())
            return trainer
        for callback in trainer.callbacks:
            if isinstance(callback, SaveConfigCallback):
                callback.config_filename = f"config_resume_{uuid4().hex[:12]}.yaml"
        for logger in trainer.loggers:
            if isinstance(logger, CSVLogger) and (self.run_dir / "metrics.csv").is_file():
                logger._experiment = _ResumeWriter(str(self.run_dir))
        return trainer


def align_logger_versions(logger_config: Any) -> None:
    """按 ``save_dir/name`` 对齐多个 logger 的 ``version``。

    ``name`` 没写时用该类构造函数的默认值；显式 ``null`` 则版本目录就在 ``save_dir`` 下。
    全是 ``null`` 时取已有 ``version_<整数>`` 的最大号加 1。目录不同，或显式版本互相冲突时只警告。
    """
    specs = _logger_specs(logger_config)
    if len(specs) < 2:
        return

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spec in specs:
        groups[spec["root"]].append(spec)
    if len(groups) > 1:
        lines = "\n".join(f"  {spec['class_path']}: {spec['root']}" for spec in specs)
        warnings.warn(
            f"多个 logger 的实验目录不一致，版本号按各自目录处理：\n{lines}",
            UserWarning,
            stacklevel=2,
        )

    for group in groups.values():
        if len(group) < 2:
            continue
        explicit = {(type(spec["version"]), spec["version"]) for spec in group if spec["version"] is not None}
        if len(explicit) > 1:
            lines = "\n".join(f"  {spec['class_path']}: {spec['version']!r}" for spec in group)
            warnings.warn(
                f"同一实验目录 {group[0]['root']} 下的 logger 写了不同的 version，保持原配置：\n{lines}",
                UserWarning,
                stacklevel=2,
            )
            continue
        version = next(iter(explicit))[1] if explicit else _next_version(group[0]["root"])
        for spec in group:
            if spec["version"] is None:
                spec["init_args"]["version"] = version


def _logger_specs(logger_config: Any) -> list[dict[str, Any]]:
    if not isinstance(logger_config, list):
        return []
    specs = []
    for item in logger_config:
        init_args = item["init_args"] if isinstance(item, _Mapping) and "init_args" in item else None
        if not isinstance(init_args, _Mapping) or "save_dir" not in init_args or not init_args["save_dir"]:
            continue
        if "name" in init_args:
            name = init_args["name"] or ""
        else:
            name = _default_name(str(item["class_path"]) if "class_path" in item else "")
            if name is None:
                continue
        specs.append(
            {
                "class_path": str(item["class_path"]) if "class_path" in item else "",
                "init_args": init_args,
                "root": os.path.normpath(os.path.join(os.fspath(init_args["save_dir"]), name)),
                "version": init_args["version"] if "version" in init_args else None,
            }
        )
    return specs


def _default_name(class_path: str) -> str | None:
    module_name, _, class_name = class_path.rpartition(".")
    if not module_name:
        return None
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
        default = inspect.signature(cls.__init__).parameters["name"].default
    except (AttributeError, KeyError, ModuleNotFoundError, TypeError, ValueError):
        return None
    if default is inspect.Parameter.empty:
        return None
    return default or ""


def _next_version(root: str) -> int:
    """与 Lightning 相同：只认目录 ``version_<整数>``，取最大值加 1。"""
    if not os.path.isdir(root):
        return 0
    versions = []
    for entry in os.scandir(root):
        if not entry.is_dir() or not entry.name.startswith("version_"):
            continue
        number = entry.name.split("_")[1].replace("/", "")
        if number.isdigit():
            versions.append(int(number))
    return max(versions) + 1 if versions else 0
