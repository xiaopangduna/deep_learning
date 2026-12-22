"""BaseModule / 子类 channels_last 生命周期与数值一致性测试。"""

from __future__ import annotations

import copy

import pytest
import torch

from lovely_deep_learning.loss.image_classifier import ImageClassifierCriterion
from lovely_deep_learning.metric.image_classifier import ImageClassifierMetric
from lovely_deep_learning.module.image_classifier import ImageClassifierModule
from lovely_deep_learning.module.object_detect import ObjectDetectModule
from lovely_deep_learning.postprocess.image_classifier import ImageClassifierPostProcessor


def _tiny_cls_model_cfg() -> dict:
    return {
        "model_name": "tiny_cls",
        "pretrained": False,
        "structure": {
            "inputs": [{"name": "input", "shape": [3, 16, 16]}],
            "outputs": [{"name": "classification", "from": ["fc"]}],
            "layers": [
                {
                    "name": "conv",
                    "from": ["input"],
                    "module": "torch.nn.Conv2d",
                    "args": {"in_channels": 3, "out_channels": 8, "kernel_size": 3, "padding": 1},
                },
                {
                    "name": "pool",
                    "from": ["conv"],
                    "module": "torch.nn.AdaptiveAvgPool2d",
                    "args": {"output_size": 1},
                },
                {
                    "name": "flat",
                    "from": ["pool"],
                    "module": "torch.nn.Flatten",
                    "args": {"start_dim": 1},
                },
                {
                    "name": "fc",
                    "from": ["flat"],
                    "module": "torch.nn.Linear",
                    "args": {"in_features": 8, "out_features": 4},
                },
            ],
        },
    }


def _make_cls_module(*, channels_last: bool = False) -> ImageClassifierModule:
    return ImageClassifierModule(
        model_cfg=_tiny_cls_model_cfg(),
        optimizer_cfg={"class_path": "torch.optim.SGD", "init_args": {"lr": 0.01}},
        lr_scheduler_cfg={"class_path": "torch.optim.lr_scheduler.StepLR", "init_args": {"step_size": 1}},
        criterion=ImageClassifierCriterion(),
        postprocess=ImageClassifierPostProcessor(),
        metrics=ImageClassifierMetric(num_classes=4),
        channels_last=channels_last,
    )


def _conv_weight(module: torch.nn.Module) -> torch.Tensor:
    for m in module.modules():
        if isinstance(m, torch.nn.Conv2d):
            return m.weight
    raise AssertionError("expected a Conv2d layer")


def test_channels_last_default_false_and_cpu_noop():
    mod_default = _make_cls_module()
    assert mod_default.channels_last is False

    mod_cpu = _make_cls_module(channels_last=True)
    assert mod_cpu.channels_last is True
    mod_cpu.configure_optimizers()
    mod_cpu.on_validation_start()
    mod_cpu.on_test_start()
    mod_cpu.on_predict_start()
    # CPU 模式下不强转 channels_last，保持常规 NCHW 连续内存。
    assert _conv_weight(mod_cpu).is_contiguous(memory_format=torch.contiguous_format)
    x = torch.randn(2, 3, 16, 16)
    out = mod_cpu(x)
    assert out[0].shape == (2, 4)


def test_object_detect_inherits_channels_last_from_base():
    det = ObjectDetectModule(
        channels_last=True,
        model_cfg=_tiny_cls_model_cfg(),
        optimizer_cfg={"class_path": "torch.optim.SGD", "init_args": {"lr": 0.01}},
        lr_scheduler_cfg={"class_path": "torch.optim.lr_scheduler.StepLR", "init_args": {"step_size": 1}},
        criterion=ImageClassifierCriterion(),
        postprocess=ImageClassifierPostProcessor(),
        metrics=ImageClassifierMetric(num_classes=4),
    )
    assert det.channels_last is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_channels_last_configure_optimizers_forward_and_state_dict():
    torch.manual_seed(0)
    mod_nchw = _make_cls_module(channels_last=False).cuda().eval()
    mod_nhwc = _make_cls_module(channels_last=True).cuda().eval()
    mod_nhwc.load_state_dict(copy.deepcopy(mod_nchw.state_dict()))

    opt_cfg = mod_nhwc.configure_optimizers()
    w = _conv_weight(mod_nhwc)
    assert w.is_contiguous(memory_format=torch.channels_last)
    # 优化器应握着转完 NHWC 后的同一参数对象。
    assert any(p is w for g in opt_cfg["optimizer"].param_groups for p in g["params"])

    seen_nhwc = []
    orig_forward = mod_nhwc.model.forward

    def _spy(inputs):
        seen_nhwc.append(inputs[0].is_contiguous(memory_format=torch.channels_last))
        return orig_forward(inputs)

    mod_nhwc.model.forward = _spy  # type: ignore[method-assign]

    x = torch.randn(2, 3, 16, 16, device="cuda")
    with torch.no_grad():
        out_nchw = mod_nchw(x)[0]
        out_nhwc = mod_nhwc(x)[0]

    assert seen_nhwc == [True]
    torch.testing.assert_close(out_nhwc, out_nchw, rtol=1e-4, atol=1e-5)

    # state_dict 跨 NCHW / NHWC 互载兼容。
    reloaded = _make_cls_module(channels_last=False).cuda().eval()
    reloaded.load_state_dict(mod_nhwc.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(reloaded(x)[0], out_nchw, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hook_name", ["on_validation_start", "on_test_start", "on_predict_start"])
def test_cuda_channels_last_standalone_eval_hooks(hook_name: str):
    mod = _make_cls_module(channels_last=True).cuda()
    assert not _conv_weight(mod).is_contiguous(memory_format=torch.channels_last)
    getattr(mod, hook_name)()
    assert _conv_weight(mod).is_contiguous(memory_format=torch.channels_last)
