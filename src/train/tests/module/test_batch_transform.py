"""BatchRandomErasing 与 BaseModule batch_transform_train/eval 单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torchvision.transforms import v2

from lovely_deep_learning.callback.image_classifier import SaveImageClassifierAugmentDumpCallback
from lovely_deep_learning.dataset.image_classifier import ImageClassifierDataset
from lovely_deep_learning.module.base import BaseModule
from lovely_deep_learning.transform import BatchRandomErasing


def _tiny_model_cfg() -> dict:
    return {
        "model_name": "tiny_cnn",
        "pretrained": False,
        "structure": {
            "inputs": [{"name": "input", "shape": [3, 16, 16]}],
            "outputs": [{"name": "out", "from": ["conv"]}],
            "layers": [
                {
                    "name": "conv",
                    "from": ["input"],
                    "module": "torch.nn.Conv2d",
                    "args": {"in_channels": 3, "out_channels": 4, "kernel_size": 3, "padding": 1},
                }
            ],
        },
    }


def _dummy_module(**kwargs) -> BaseModule:
    class _Criterion:
        def __call__(self, preds, net_out=None, net_in=None):
            return preds[0].mean()

    class _Post:
        def run(self, preds):
            return {"preds": preds[0]}

    class _Metrics:
        def update(self, stage, preds, net_out):
            pass

    return BaseModule(
        model_cfg=_tiny_model_cfg(),
        optimizer_cfg={"class_path": "torch.optim.SGD", "init_args": {"lr": 0.01}},
        lr_scheduler_cfg={
            "class_path": "torch.optim.lr_scheduler.StepLR",
            "init_args": {"step_size": 1, "gamma": 0.9},
        },
        criterion=_Criterion(),
        postprocess=_Post(),
        metrics=_Metrics(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda"))],
)
def test_batch_random_erasing_is_independent_per_image(device: str):
    torch.manual_seed(0)
    x = torch.ones((64, 3, 64, 64), device=device)
    op = BatchRandomErasing(p=0.5, scale=(0.05, 0.2), ratio=(0.5, 2.0), value=0.0, inplace=False)
    y = op(x)

    # inplace=False 不修改原输入
    assert torch.equal(x, torch.ones_like(x))
    erased_flags = (y == 0).any(dim=(1, 2, 3))
    erased_count = int(erased_flags.sum().item())
    # 独立逐图抽样，p=0.5、B=64 必然落在 (10, 54) 之间，而不是整批 0 或 64
    assert 10 < erased_count < 54

    # 被擦除的不同图像应拥有不同的擦除掩码
    erased_masks = (y[erased_flags, 0] == 0)
    assert not torch.equal(erased_masks[0], erased_masks[1])


def test_batch_random_erasing_modes_and_3d_input():
    torch.manual_seed(42)
    # p=0 为空操作
    x = torch.ones((4, 3, 32, 32))
    assert torch.equal(BatchRandomErasing(p=0.0)(x), x)

    # 3D 单图 + 通道级填充值
    img3 = torch.ones((3, 32, 32))
    out3 = BatchRandomErasing(p=1.0, value=[0.2, 0.4, 0.6])(img3)
    assert out3.shape == (3, 32, 32)
    mask = out3[0] != 1.0
    assert mask.any()
    assert torch.allclose(out3[0][mask], torch.tensor(0.2))
    assert torch.allclose(out3[1][mask], torch.tensor(0.4))
    assert torch.allclose(out3[2][mask], torch.tensor(0.6))

    # random 噪声填充
    out_rand = BatchRandomErasing(p=1.0, value="random")(x)
    assert (out_rand != 1.0).any()


def test_base_module_batch_transforms_and_clean_state_dict():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    eval_tf = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std, inplace=True),
    ])
    train_tf = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std, inplace=True),
        BatchRandomErasing(p=1.0, value=0.0, inplace=True),
    ])

    mod_plain = _dummy_module()
    mod_bt = _dummy_module(batch_transform_train=train_tf, batch_transform_eval=eval_tf)
    # state_dict 键集完全一致，不影响 checkpoint 兼容性
    assert set(mod_bt.state_dict().keys()) == set(mod_plain.state_dict().keys())

    raw_u8 = torch.randint(0, 256, (4, 3, 16, 16), dtype=torch.uint8)
    expected = v2.Normalize(mean=mean, std=std)(raw_u8.float() / 255.0)
    got_val = mod_bt._prepare_batch_images({"img": raw_u8.clone()}, "val")
    assert torch.allclose(got_val, expected, atol=1e-6)

    got_pred = mod_bt._prepare_batch_images({"img": raw_u8.clone()}, "predict")
    assert torch.allclose(got_pred, expected, atol=1e-6)

    got_train = mod_bt._prepare_batch_images({"img": raw_u8.clone()}, "train")
    assert (got_train == 0.0).any()


def test_augment_dump_callback_with_uint8_dataset_and_batch_transform(tmp_path):
    key_map = {
        "img_path": "path_img",
        "class_name": "class_name",
        "class_id": "class_id",
        "cx": "cx",
        "cy": "cy",
        "w": "w",
        "h": "h",
        "img_w": "img_w",
        "img_h": "img_h",
    }
    dataset = ImageClassifierDataset(
        ["tests/test_data/dataset/test_image_classifier_train.csv"],
        key_map=key_map,
        transform=v2.Resize((32, 32)),
        norm_mean=[0.485, 0.456, 0.406],
        norm_std=[0.229, 0.224, 0.225],
    )
    batch_tf = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        BatchRandomErasing(p=0.5),
    ])
    trainer = SimpleNamespace(
        is_global_zero=True,
        log_dir=str(tmp_path),
        datamodule=SimpleNamespace(train_dataset=dataset),
    )
    pl_module = SimpleNamespace(batch_transform_train=batch_tf)
    cb = SaveImageClassifierAugmentDumpCallback(save_dir=str(tmp_path), max_samples=2, repeats=2, seed=0)
    cb.on_fit_start(trainer, pl_module)

    aug_dir = tmp_path / "augment"
    jpgs = list(aug_dir.glob("*.jpg"))
    assert len(jpgs) == 4
    assert (aug_dir / "augment_labels.csv").is_file()
