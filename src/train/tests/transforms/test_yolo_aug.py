"""训练图像进入模型前的 dtype / 数值范围。"""

import torch

from lovely_deep_learning.utils.batch import model_float_images


def test_model_float_images_scales_uint8():
    raw = torch.tensor([0, 255], dtype=torch.uint8).reshape(1, 1, 1, 2)
    out = model_float_images(raw)
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.tensor([0.0, 1.0]).reshape(1, 1, 1, 2))
    already = torch.tensor([0.5])
    assert model_float_images(already) is already
