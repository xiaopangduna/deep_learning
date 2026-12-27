"""YOLO 三组参数与 bias warmup。"""

from types import SimpleNamespace

import torch
from torch import nn

from lovely_deep_learning.module.yolo_optim import (
    apply_yolo_warmup,
    build_musgd_param_groups,
    full_epoch_batches,
    interp,
    split_yolo_param_groups,
    yolo_linear_lf,
)
from lovely_deep_learning.nn.conv import Conv
from lovely_deep_learning.nn.head import Detect
from lovely_deep_learning.optim.musgd import MuSGD


def test_split_bias_conv_bn():
    m = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=True),
        nn.BatchNorm2d(8),
        nn.Conv2d(8, 8, 1, bias=True),
    )
    g0, g1, g2 = split_yolo_param_groups(m)
    assert any(p is m[0].weight for p in g0) and any(p is m[2].weight for p in g0)
    assert any(p is m[1].weight for p in g1)
    assert any(p is m[0].bias for p in g2) and any(p is m[1].bias for p in g2)
    n = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for p in g0 + g1 + g2) == n


def test_linear_lf_start_and_end():
    lf = yolo_linear_lf(500, 0.01)
    assert abs(lf(0) - 1.0) < 1e-9
    assert abs(lf(500) - 0.01) < 1e-9
    assert 0.01 < lf(250) < 1.0


def test_warmup_uses_full_loader_not_limited_batches():
    """``limit_train_batches`` 只缩短本轮循环，热身仍按完整 DataLoader 长度。"""

    class _Loader:
        def __len__(self) -> int:
            return 2950

    trainer = SimpleNamespace(train_dataloader=_Loader(), num_training_batches=30)
    assert full_epoch_batches(trainer) == 2950
    trainer.train_dataloader = [_Loader()]
    assert full_epoch_batches(trainer) == 2950


def test_warmup_bias_starts_high_weights_from_zero():
    m = nn.Sequential(nn.Conv2d(3, 4, 1, bias=True), nn.BatchNorm2d(4))
    g0, g1, g2 = split_yolo_param_groups(m)
    opt = torch.optim.SGD(g2, lr=0.01, momentum=0.937, nesterov=True)
    opt.add_param_group({"params": g0, "weight_decay": 5e-4})
    opt.add_param_group({"params": g1, "weight_decay": 0.0})
    for g in opt.param_groups:
        g["initial_lr"] = 0.01
    lf = yolo_linear_lf(500, 0.01)
    apply_yolo_warmup(
        opt,
        ni=0,
        nw=100,
        epoch=0,
        lf=lf,
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        momentum=0.937,
    )
    assert abs(opt.param_groups[0]["lr"] - 0.1) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 0.0) < 1e-9
    assert abs(opt.param_groups[2]["lr"] - 0.0) < 1e-9
    apply_yolo_warmup(
        opt,
        ni=100,
        nw=100,
        epoch=0,
        lf=lf,
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        momentum=0.937,
    )
    assert abs(opt.param_groups[0]["lr"] - 0.01) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 0.01) < 1e-9


def test_interp_endpoints():
    assert interp(0, 0, 10, 0.1, 0.01) == 0.1
    assert abs(interp(10, 0, 10, 0.1, 0.01) - 0.01) < 1e-12


def test_warmup_uses_param_group_tag_when_present():
    m = nn.Sequential(nn.Conv2d(3, 4, 1, bias=True), nn.BatchNorm2d(4))
    g0, g1, g2 = split_yolo_param_groups(m)
    opt = torch.optim.SGD(g0, lr=0.01, momentum=0.9, nesterov=True)
    opt.add_param_group({"params": g2, "weight_decay": 0.0})
    for group, tag in zip(opt.param_groups, ("weight", "bias")):
        group["param_group"] = tag
        group["initial_lr"] = 0.01
    apply_yolo_warmup(
        opt,
        ni=0,
        nw=100,
        epoch=0,
        lf=yolo_linear_lf(10, 0.01),
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        momentum=0.9,
    )
    assert abs(opt.param_groups[0]["lr"] - 0.0) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 0.1) < 1e-9


def test_musgd_gives_detect_cls_branch_triple_lr_and_steps():
    model = nn.Sequential(Conv(3, 16, k=3, s=2), Detect(nc=2, ch=(16,), legacy=True))
    groups = build_musgd_param_groups(
        model, lr=0.01, momentum=0.9, weight_decay=5e-4, head_lr_gain=3.0
    )
    by_id = {}
    for group in groups:
        for param in group["params"]:
            assert id(param) not in by_id
            by_id[id(param)] = group
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(by_id) == len(trainable)
    cls_ids = {id(p) for p in model[1].cv3.parameters() if p.requires_grad}
    assert cls_ids
    assert all(abs(by_id[i]["lr"] - 0.03) < 1e-12 for i in cls_ids)
    stem_id = id(model[0].conv.weight)
    assert abs(by_id[stem_id]["lr"] - 0.01) < 1e-12
    assert by_id[stem_id]["use_muon"] is True

    opt = MuSGD(groups, muon=0.2, sgd=1.0)
    feat = model[0](torch.zeros(1, 3, 32, 32))
    loss = model[1]([feat])[0].sum()
    loss.backward()
    before = model[0].conv.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model[0].conv.weight.detach())


def test_module_warmup_momentum_reaches_configured_value():
    from lovely_deep_learning.module.object_detect import ObjectDetectModule

    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.01, momentum=0.9)
    opt.param_groups[0]["initial_lr"] = 0.01
    stub = SimpleNamespace(
        yolo_param_groups=True,
        trainer=SimpleNamespace(train_dataloader=[0] * 100, sanity_checking=False),
        warmup_epochs=1.0,
        current_epoch=0,
        optimizers=lambda: opt,
        _yolo_lf=yolo_linear_lf(10, 0.01),
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        _yolo_momentum=0.9,
    )
    for i in range(101):
        ObjectDetectModule.on_train_batch_start(stub, None, i)
    assert abs(opt.param_groups[0]["momentum"] - 0.9) < 1e-9


def test_module_default_gradient_clipping():
    from lovely_deep_learning.module.object_detect import ObjectDetectModule

    calls = []
    mod = ObjectDetectModule.__new__(ObjectDetectModule)
    nn.Module.__init__(mod)
    mod.yolo_param_groups = True
    mod.grad_clip_norm = 10.0
    mod.clip_gradients = lambda opt, gradient_clip_val, gradient_clip_algorithm: calls.append(
        (gradient_clip_val, gradient_clip_algorithm)
    )
    mod.configure_gradient_clipping(None)
    mod.configure_gradient_clipping(None, gradient_clip_val=5.0, gradient_clip_algorithm="value")
    mod.yolo_param_groups = False
    mod.configure_gradient_clipping(None)
    assert calls == [(10.0, "norm"), (5.0, "value"), (None, None)]
