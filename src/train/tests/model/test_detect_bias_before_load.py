"""预训练加载前先写 Detect 先验，形状对不上的分类头保留该先验。"""

import math
from pathlib import Path

import torch

from lovely_deep_learning.model.structure_net import StructureNet
from lovely_deep_learning.model.weight_loader import WeightLoader


def _structure() -> dict:
    return {
        "inputs": [{"name": "p3"}],
        "outputs": [{"name": "out", "from": ["detect"]}],
        "layers": [
            {
                "name": "detect",
                "module": "lovely_deep_learning.nn.head.Detect",
                "from": ["p3"],
                "args": {"nc": 2, "ch": [16], "stride": [8], "legacy": True},
            }
        ],
    }


def _detect(net: StructureNet):
    return net.layers["detect"]


def test_scratch_detect_bias_is_yolo_prior():
    net = StructureNet(_structure(), pretrained=False)
    head = _detect(net)
    expected = math.log(5 / 2 / (640 / 8) ** 2)
    assert torch.allclose(head.cv2[0][-1].bias, torch.ones_like(head.cv2[0][-1].bias))
    assert torch.allclose(
        head.cv3[0][-1].bias, torch.full_like(head.cv3[0][-1].bias, expected)
    )


def test_pretrained_keeps_prior_when_cls_bias_shape_differs(tmp_path: Path):
    scratch = StructureNet(_structure(), pretrained=False)
    head = _detect(scratch)
    box_key = "detect.cv2.0.2.bias"
    cls_key = "detect.cv3.0.2.bias"
    payload = {
        box_key: torch.full_like(head.cv2[0][-1].bias, 3.0),
        cls_key: torch.zeros(80),
    }
    path = tmp_path / "partial.pth"
    torch.save(payload, path)

    net = StructureNet(
        _structure(),
        pretrained=True,
        weight_loader=WeightLoader(
            map_location="cpu",
            strict=False,
            stages=[
                {
                    "format": "official",
                    "path": str(path),
                    "opts": {"src_key_prefix": "layers.", "src_key_slice_start": 0},
                }
            ],
        ),
    )
    loaded = _detect(net)
    expected = math.log(5 / 2 / (640 / 8) ** 2)
    assert torch.allclose(loaded.cv2[0][-1].bias, torch.full_like(loaded.cv2[0][-1].bias, 3.0))
    assert torch.allclose(
        loaded.cv3[0][-1].bias, torch.full_like(loaded.cv3[0][-1].bias, expected)
    )
