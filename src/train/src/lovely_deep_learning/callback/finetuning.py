# -*- coding: utf-8 -*-
"""
@File    :   finetuning.py
@Time    :   2026/12/18
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按里程碑冻结并解冻 StructureNet 的层。
"""

from __future__ import annotations

from typing import Any, Sequence

import lightning.pytorch as pl
from lightning.pytorch.callbacks import BaseFinetuning
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from typing_extensions import override

from lovely_deep_learning.model.structure_net import StructureNet


class DAGNetMilestoneUnfreezeFinetuning(BaseFinetuning):
    """先只训练指定层，到指定 epoch 再解冻其余层。

    ``unfreeze_layers`` 是相对于 StructureNet.layers 的模块路径，例如 classifier 或 features.0。
    其余层先冻结，到 ``unfreeze_epoch`` 时作为同一个新参数组解冻。新参数组的
    学习率取当时 ``optimizer.param_groups[0]["lr"]``。

    Methods:
        state_dict: 导出解冻进度。
        load_state_dict: 恢复解冻进度。
        freeze_before_training: 训练开始前冻结未列入的层。
        finetune_function: 到达里程碑时解冻其余层。

    Attributes:
        unfrozen_layer_names: 里程碑时解冻的层名。到达之前为空。
    """

    def __init__(
        self,
        unfreeze_layers: Sequence[str],
        unfreeze_epoch: int,
        train_bn: bool = True,
    ) -> None:
        """记下始终可训练的层和解冻轮次。

        Args:
            unfreeze_layers: 从第 0 轮起保持可训练的层名。
            unfreeze_epoch: 解冻其余层的 epoch。
            train_bn: 冻结期间是否训练冻结层内的 BatchNorm。

        Raises:
            ValueError: ``unfreeze_layers`` 为空。
            ValueError: ``unfreeze_epoch`` 小于 0。
        """
        super().__init__()
        self._unfreeze_layers: tuple[str, ...] = tuple(dict.fromkeys(unfreeze_layers))
        self._unfreeze_epoch = int(unfreeze_epoch)
        self._train_bn = train_bn
        self._frozen_layers: tuple[str, ...] = ()
        self._did_unfreeze: bool = False
        self._unfrozen_names: list[str] = []

        if not self._unfreeze_layers:
            raise ValueError(
                "`unfreeze_layers` must name at least one `StructureNet.layers` key to keep training from epoch 0."
            )
        if self._unfreeze_epoch < 0:
            raise ValueError("`unfreeze_epoch` must be >= 0.")

    @property
    def unfrozen_layer_names(self) -> tuple[str, ...]:
        """返回里程碑时解冻的层名。

        Returns:
            已解冻的层名。尚未到达里程碑时为空。
        """
        return tuple(self._unfrozen_names)

    @override
    def state_dict(self) -> dict[str, Any]:
        """导出解冻进度，供断点续训恢复。

        Returns:
            含是否已解冻、已解冻层名和冻结层名的状态。
        """
        state = super().state_dict()
        state["dagnet_did_unfreeze"] = self._did_unfreeze
        state["dagnet_unfrozen_names"] = list(self._unfrozen_names)
        state["dagnet_frozen_layers"] = list(self._frozen_layers)
        return state

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """从断点恢复解冻进度。

        Args:
            state_dict: :meth:`state_dict` 导出的状态。
        """
        state = dict(state_dict)
        self._did_unfreeze = bool(state.pop("dagnet_did_unfreeze", False))
        self._unfrozen_names = list(state.pop("dagnet_unfrozen_names", []))
        self._frozen_layers = tuple(state.pop("dagnet_frozen_layers", []))
        super().load_state_dict(state)

    @override
    def freeze_before_training(self, pl_module: pl.LightningModule) -> None:
        """训练开始前冻结 ``unfreeze_layers`` 以外的层。

        Args:
            pl_module: 当前模块。``model`` 必须是 ``StructureNet``。

        Raises:
            TypeError: ``pl_module.model`` 不是 ``StructureNet``。
            KeyError: ``unfreeze_layers`` 含有不存在的层名。
        """
        dag = self._dag(pl_module)
        self._frozen_layers = self._derive_frozen(dag)
        if not self._frozen_layers:
            return
        self.freeze([dag.layers[name] for name in self._frozen_layers], train_bn=self._train_bn)
        # 先冻结父模块，再恢复指定子树，避免遗漏父模块直属参数。
        for path in self._unfreeze_layers:
            if "." in path:
                self.make_trainable(dag.layers.get_submodule(path))

    @override
    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_fit_start(trainer, pl_module)
        # Lightning 恢复参数组，但 checkpoint 不保存 requires_grad。
        if self._did_unfreeze:
            dag = self._dag(pl_module)
            self.make_trainable([dag.layers[name] for name in self._frozen_layers])

    @override
    def finetune_function(
        self,
        pl_module: pl.LightningModule,
        epoch: int,
        optimizer: Any,
    ) -> None:
        """到达 ``unfreeze_epoch`` 时解冻其余层，并加入一个新参数组。

        Args:
            pl_module: 当前模块。
            epoch: 当前 epoch。
            optimizer: 当前优化器。

        Raises:
            TypeError: ``pl_module.model`` 不是 ``StructureNet``。
        """
        if self._did_unfreeze or not self._frozen_layers:
            return
        if epoch != self._unfreeze_epoch:
            return

        dag = self._dag(pl_module)
        modules = [dag.layers[name] for name in self._frozen_layers]
        head_lr = float(optimizer.param_groups[0]["lr"])
        self.make_trainable(modules)
        # 子层和 BN 留在原组。按对象身份去重，数值相同的参数也要分别训练。
        existing = {id(p) for group in optimizer.param_groups for p in group["params"]}
        new_params = []
        for module in modules:
            for param in module.parameters():
                if id(param) not in existing:
                    new_params.append(param)
                    existing.add(id(param))
        if new_params:
            optimizer.add_param_group({"params": new_params, "lr": head_lr})
        self._unfrozen_names = list(self._frozen_layers)
        self._did_unfreeze = True
        new_lr = float(optimizer.param_groups[-1]["lr"])
        rank_zero_info(
            "%s: epoch %s — unfrozen DAG layers (single param group, lr=%s from optimizer): %s",
            self.__class__.__name__,
            epoch,
            new_lr,
            self._unfrozen_names,
        )

    def _dag(self, pl_module: pl.LightningModule) -> StructureNet:
        """取出模块上的 ``StructureNet``，类型不对时抛出 ``TypeError``。"""
        model = getattr(pl_module, "model", None)
        if not isinstance(model, StructureNet):
            raise TypeError(
                f"{self.__class__.__name__} requires `pl_module.model` to be a StructureNet, "
                f"got {type(model).__name__!r}."
            )
        return model

    def _derive_frozen(self, dag: StructureNet) -> tuple[str, ...]:
        """算出需要先冻结的层名，层名不存在时抛出 ``KeyError``。"""
        all_keys = set(dag.layers.keys())
        keep = set(self._unfreeze_layers)
        valid = {name for name, _ in dag.layers.named_modules() if name}
        unknown = sorted(keep - valid)
        if unknown:
            known = ", ".join(sorted(all_keys))
            raise KeyError(
                f"Unknown `unfreeze_layers` DAG layer name(s) {unknown!r}. "
                f"Use dot-separated paths under these top-level keys: {known}"
            )
        return tuple(sorted(all_keys - keep))
