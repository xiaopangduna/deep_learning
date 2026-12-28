"""验证子层冻结、按时解冻及 Lightning 参数组恢复。"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lovely_deep_learning.callback.finetuning import DAGNetMilestoneUnfreezeFinetuning
from lovely_deep_learning.model.structure_net import StructureNet


@pytest.fixture
def module():
    wrapper = nn.Module()
    wrapper.model = StructureNet({
        "inputs": [{"name": "input"}],
        "outputs": [{"name": "output", "from": ["classifier"]}],
        "layers": [
            {"name": "features", "from": ["input"], "module": "torch.nn.Identity"},
            {"name": "classifier", "from": ["features"], "module": "torch.nn.Linear",
             "args": {"in_features": 2, "out_features": 2}},
        ],
    })
    wrapper.model.layers.features = nn.Sequential(
        nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)), nn.Linear(2, 2)
    )
    return wrapper


@pytest.mark.parametrize("train_bn", [True, False])
def test_nested_unfreeze(module, train_bn):
    layers = module.model.layers
    first, bn = layers.features[0]
    last = layers.features[1]
    last.load_state_dict(first.state_dict())  # 不同参数的数值可以相同
    cb = DAGNetMilestoneUnfreezeFinetuning(["features.0.0", "classifier"], 10, train_bn)
    cb.freeze_before_training(module)
    assert first.weight.requires_grad and layers.classifier.weight.requires_grad
    assert bn.weight.requires_grad == bn.track_running_stats == train_bn
    opt = torch.optim.SGD((p for p in module.parameters() if p.requires_grad), lr=0.02)
    trainer = SimpleNamespace(optimizers=[opt], current_epoch=9)
    cb.on_train_epoch_start(trainer, module)
    assert not last.weight.requires_grad
    trainer.current_epoch = 10
    cb.on_train_epoch_start(trainer, module)
    cb.on_train_epoch_start(trainer, module)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[1]["lr"] == 0.02
    assert bn.track_running_stats and all(p.requires_grad for p in module.parameters())
    assert sorted(id(p) for g in opt.param_groups for p in g["params"]) == sorted(map(id, module.parameters()))

    resumed = DAGNetMilestoneUnfreezeFinetuning(["features.0.0", "classifier"], 10, train_bn)
    resumed.freeze_before_training(module)
    resumed.load_state_dict(cb.state_dict())
    resumed.on_fit_start(trainer, module)
    assert all(p.requires_grad for p in module.parameters())
    assert bn.track_running_stats


def test_top_level_and_invalid_paths(module):
    for path in ("0", "features.99", "features.0.0.weight"):
        with pytest.raises(KeyError, match="unfreeze_layers"):
            DAGNetMilestoneUnfreezeFinetuning([path], 10).freeze_before_training(module)
    assert all(p.requires_grad for p in module.parameters())
    DAGNetMilestoneUnfreezeFinetuning(["classifier"], 10).freeze_before_training(module)
    assert module.model.layers.classifier.weight.requires_grad
    assert not module.model.layers.features[0][0].weight.requires_grad
