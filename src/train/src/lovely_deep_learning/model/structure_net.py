"""按 structure 组装网络，按 from 顺序前向，并加载预训练权重。"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from lovely_deep_learning.model.weight_loader import WeightLoader
from lovely_deep_learning.utils.factory import dynamic_class_instantiate_from_string

if TYPE_CHECKING:
    from lovely_deep_learning.export.base import BaseExporter
    from lovely_deep_learning.pruning.base import BasePruner


class StructureNet(nn.Module):
    """按 structure 组装各层，并按 from 顺序前向。

    pretrained 为 True 时，层建好后调用 load_weights。权重字段见 WeightLoader。

    Attributes:
        structure_config: 构造时传入的结构。
        inputs: structure 中的 inputs。
        outputs: structure 中的 outputs。
        layers_config: structure 中的 layers，前向时按这份配置取 from。
        layers: 按层名存放的子模块。
        model_name: 模型名称。
        pretrained: 构造时是否已经加载过权重。
        exporter: 构造时存下的导出器。本类不执行导出。
        pruner: 构造时存下的剪枝器。本类不执行剪枝。

    Note:
        检测头先验在 Detect 构造时写入。
        Conv 与 BN 的合并在 ObjectDetectModule 中进行。
        损失、指标和训练循环不在本类中。
    """

    def __init__(
        self,
        structure: dict[str, Any],
        weight: dict[str, Any] | None = None,
        pretrained: bool = False,
        model_name: str = "undefined",
        exporter: BaseExporter | None = None,
        pruner: BasePruner | None = None,
        weight_loader: WeightLoader | None = None,
    ) -> None:
        """按 structure 建层，需要时再加载权重。

        Args:
            structure: 含 inputs、outputs、layers 的结构。
            weight: 预训练权重配置。pretrained 为 True 时必填。
            pretrained: 为 True 时，层建好后调用 load_weights。
            model_name: 模型名称。
            exporter: 导出器。只保存引用。
            pruner: 剪枝器。只保存引用。
            weight_loader: 权重加载器。缺省时使用 WeightLoader。

        Raises:
            ValueError: structure 缺少必填字段。
            ValueError: pretrained 为 True 但 weight 为空。
        """
        super().__init__()

        self._check_config_is_valid(structure)
        self.structure_config = structure
        self.pretrained = pretrained
        self.model_name = model_name
        self.exporter = exporter
        self.pruner = pruner
        self._weight_loader = weight_loader or WeightLoader()

        self.inputs = self.structure_config["inputs"]
        self.outputs = self.structure_config["outputs"]
        self.layers_config = self.structure_config["layers"]
        self.layers = nn.ModuleDict()
        self._init_layers()
        if pretrained:
            if not weight:
                raise ValueError(
                    "pretrained=True requires `weight` with non-empty `stages`."
                )
            self.load_weights(**weight)

    def load_weights(self, **cfg: Any) -> None:
        """按权重配置加载。字段含义见 WeightLoader。

        Args:
            **cfg: WeightLoader.load 接受的权重配置。
        """
        self._weight_loader.load(self, **cfg)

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
    def _validate_named_nodes(label: str, nodes: Any) -> None:
        if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
            raise TypeError(f"'{label}' must be a list of dicts with at least 'name' key")
        for n in nodes:
            if "name" not in n:
                raise ValueError(f"Each {label} node must have a 'name' key")

    @staticmethod
    def _check_config_is_valid(config: dict[str, Any]) -> None:
        if "inputs" not in config:
            raise ValueError("Config must contain 'inputs'")
        StructureNet._validate_named_nodes("inputs", config["inputs"])

        if "outputs" not in config:
            raise ValueError("Config must contain 'outputs'")
        StructureNet._validate_named_nodes("outputs", config["outputs"])
        for n in config["outputs"]:
            from_layers = n.get("from")
            if not from_layers or len(from_layers) != 1:
                raise ValueError("Each output node must have exactly one 'from' entry")

        if (
            "layers" not in config
            or not isinstance(config["layers"], list)
            or len(config["layers"]) == 0
        ):
            raise ValueError("'layers' must be a non-empty list")
        for layer_cfg in config["layers"]:
            if "name" not in layer_cfg or "module" not in layer_cfg or "from" not in layer_cfg:
                raise ValueError(
                    "Each layer must have 'name', 'module', and 'from' keys"
                )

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
