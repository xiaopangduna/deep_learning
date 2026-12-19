"""分类 batch 堆叠，以及检测侧仍使用的逐样本字典。"""

import torch

from lovely_deep_learning.utils.batch import (
    batch_image_count,
    collate_stacked_net_in,
    net_in_sample,
    stack_batch_images,
)


def _sample(path: str, value: float):
    img = torch.full((3, 4, 5), value)
    net_in = {
        "img_path": path,
        "img_shape": (8, 9, 3),
        "img_tv_transformed": img,
    }
    return net_in, {"class_id": 1, "class_name": "a"}


def test_collate_stacked_net_in_stacks_images():
    net_in = collate_stacked_net_in([_sample("a.jpg", 0.1), _sample("b.jpg", 0.2)])
    assert net_in["img"].shape == (2, 3, 4, 5)
    assert net_in["img_path"] == ["a.jpg", "b.jpg"]
    assert batch_image_count(net_in) == 2
    sample = net_in_sample(net_in, 1)
    assert sample["img_path"] == "b.jpg"
    assert torch.equal(sample["img_tv_transformed"], net_in["img"][1])
    assert torch.equal(stack_batch_images(net_in), net_in["img"])


def test_stack_batch_images_still_accepts_per_sample_dicts():
    samples = (
        {"img": torch.zeros(3, 4, 5)},
        {"img": torch.ones(3, 4, 5)},
    )
    stacked = stack_batch_images(samples)
    assert stacked.shape == (2, 3, 4, 5)
    assert batch_image_count(samples) == 2
    assert net_in_sample(samples, 0)["img"].shape == (3, 4, 5)
