# -*- coding: utf-8 -*-
"""
@File    :   structure_net.py
@Time    :   2026/12/14
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   2.0
@Desc    :   构建神经网络，并留有权重加载、导出和剪枝的接口。
"""

from __future__ import annotations

import logging
import textwrap
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import yaml

from lovely_deep_learning.utils.factory import dynamic_class_instantiate_from_string

if TYPE_CHECKING:
    from lovely_deep_learning.export.base import BaseExporter
    from lovely_deep_learning.model.weight_loader import WeightLoader
    from lovely_deep_learning.pruning.base import BasePruner

logger = logging.getLogger(__name__)


def instantiate_structure_net(model_cfg: dict[str, Any]) -> StructureNet:
    """把 YAML 里的 StructureNet 配置实例化。

    exporter、pruner、weight_loader 若是 class_path 配置，先实例化再交给构造函数。
    已经是对象时原样传入。

    Args:
        model_cfg: StructureNet 的构造配置。

    Returns:
        可直接挂到 LightningModule 上的网络。

    Raises:
        ValueError: structure 缺少必填字段，或要求加载权重但没有 weight_loader。
    """
    # 这里再加载，模型模块被导入时不依赖 Lightning CLI。
    from lightning.pytorch.cli import instantiate_class

    cfg = dict(model_cfg)
    for key in ("exporter", "pruner", "weight_loader"):
        parsed = _class_path_cfg(cfg.get(key))
        if parsed is not None:
            cfg[key] = instantiate_class((), parsed)
    return StructureNet(**cfg)


def _class_path_cfg(spec: Any) -> dict[str, Any] | None:
    """把 dict 或 jsonargparse Namespace 收成 class_path 与 init_args，不是这种配置时返回 None。"""
    # dict 和 Namespace 都要先把 init_args 收成普通 dict。
    if isinstance(spec, dict) and "class_path" in spec:
        init_args = spec.get("init_args") or {}
        if hasattr(init_args, "as_dict"):
            init_args = init_args.as_dict()
        return {"class_path": spec["class_path"], "init_args": dict(init_args)}
    class_path = getattr(spec, "class_path", None)
    if not class_path:
        return None
    init_args = getattr(spec, "init_args", None) or {}
    if hasattr(init_args, "as_dict"):
        init_args = init_args.as_dict()
    elif not isinstance(init_args, dict):
        init_args = vars(init_args)
    return {"class_path": str(class_path), "init_args": dict(init_args)}


class StructureNet(nn.Module):
    """按 structure 组装各层，并按 from 顺序前向。

    pretrained 为 True 时，层建好后调用 weight_loader.load。

    Methods:
        forward: 按 layers 的 from 顺序求值，返回 outputs 所指节点。

    Attributes:
        structure: 构造时传入的结构。
        inputs: structure 中的 inputs。
        outputs: structure 中的 outputs。
        layers_config: structure 中的 layers，前向时按这份配置取 from。
        layers: 按层名存放的子模块。
        model_name: 模型名称。
        pretrained: 构造时是否要求加载权重。
        exporter: 构造时存下的导出器。本类不执行导出。
        pruner: 构造时存下的剪枝器。本类不执行剪枝。
        weight_loader: 构造时存下的权重加载器。pretrained 为 False 时不调用。

    Note:
        损失、指标和训练循环不在本类中。
    """

    def __init__(
        self,
        structure: dict[str, Any],
        pretrained: bool = False,
        model_name: str = "undefined",
        exporter: BaseExporter | None = None,
        pruner: BasePruner | None = None,
        weight_loader: WeightLoader | None = None,
    ) -> None:
        """按 structure 建层，需要时再加载权重。

        Args:
            structure: 含 inputs、outputs、layers 的结构。
            pretrained: 为 True 时，层建好后调用 weight_loader.load。
            model_name: 模型名称。
            exporter: 导出器。只保存引用。
            pruner: 剪枝器。只保存引用。
            weight_loader: 权重加载器。只保存引用。

        Raises:
            ValueError: structure 缺少必填字段。
            ValueError: pretrained 为 True 但 weight_loader 为空。
        """
        super().__init__()

        self._validate_structure(structure)
        self.structure = structure
        self.pretrained = pretrained
        self.model_name = model_name
        self.exporter = exporter
        self.pruner = pruner
        self.weight_loader = weight_loader

        self.inputs = self.structure["inputs"]
        self.outputs = self.structure["outputs"]
        self.layers_config = self.structure["layers"]
        self.layers = nn.ModuleDict()
        self._init_layers()
        structure_yaml = yaml.safe_dump(
            self.structure, sort_keys=False, allow_unicode=True
        ).rstrip()
        logger.info(
            "loaded structure %s\n%s",
            self.model_name,
            textwrap.indent(structure_yaml, "  "),
        )
        if pretrained:
            if weight_loader is None:
                raise ValueError("pretrained 为 True 时需要 weight_loader。")
            weight_loader.load(self)

    def forward(self, x: torch.Tensor | list[torch.Tensor]) -> tuple[Any, ...]:
        """按 layers 的 from 顺序求值。

        Args:
            x: 一个批次张量，或与 inputs 顺序一致的张量列表。

        Returns:
            outputs 中每一项 from 所指节点的输出，按 outputs 的顺序组成元组。
        """
        if isinstance(x, torch.Tensor):
            x = [x]
        outputs = {}
        for i, node in enumerate(self.inputs):
            outputs[str(node["name"])] = x[i]

        for cfg in self.layers_config:
            name = str(cfg["name"])
            from_layers = [str(src) for src in cfg.get("from", [])]
            layer = self.layers[name]

            if len(from_layers) == 1:
                inp = outputs[from_layers[0]]
            else:
                inp = [outputs[f] for f in from_layers]

            outputs[name] = layer(inp)

        return tuple(outputs[str(n["from"][0])] for n in self.outputs)

    @staticmethod
    def _validate_structure(structure: dict[str, Any]) -> None:
        """建层前检查 structure 的必填字段。不合法直接抛异常。"""
        # inputs、outputs、layers 必须存在。
        for key in ("inputs", "outputs", "layers"):
            if key not in structure:
                raise ValueError(f"structure must contain {key!r}")

        # inputs、outputs 的每一项都要有 name。
        for label in ("inputs", "outputs"):
            nodes = structure[label]
            if not isinstance(nodes, list) or not all(isinstance(node, dict) for node in nodes):
                raise TypeError(f"{label} must be a list of dicts with at least 'name' key")
            for node in nodes:
                if "name" not in node:
                    raise ValueError(f"Each {label} node must have a 'name' key")

        # 每个 output 只从一个节点取结果。
        for node in structure["outputs"]:
            from_layers = node.get("from")
            if not from_layers or len(from_layers) != 1:
                raise ValueError("Each output node must have exactly one 'from' entry")

        # layers 不能为空，每层要有 name、module、from。
        layers = structure["layers"]
        if not isinstance(layers, list) or len(layers) == 0:
            raise ValueError("structure.layers must be a non-empty list")
        for layer in layers:
            if "name" not in layer or "module" not in layer or "from" not in layer:
                raise ValueError("Each layer must have 'name', 'module', and 'from' keys")

    def _init_layers(self) -> None:
        def build_module(cfg: dict[str, Any]) -> nn.Module:
            if "children" in cfg:
                children = []
                for child_cfg in cfg["children"]:
                    # YAML reloads unquoted "0" as int; nn.Sequential requires str names.
                    child_name = str(child_cfg["name"])
                    children.append((child_name, build_module(child_cfg)))
                return nn.Sequential(OrderedDict(children))
            module = cfg["module"]
            args = cfg.get("args", {})
            return dynamic_class_instantiate_from_string(module, **args)

        for cfg in self.layers_config:
            name = str(cfg["name"])
            self.layers[name] = build_module(cfg)
