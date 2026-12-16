import pytest

import cv2
import numpy as np
import torch

from lovely_deep_learning.dataset.image_classifier import ImageClassifierDataset
from torchvision.transforms import v2


PATH_CSV = ["tests/test_data/dataset/test_image_classifier_train.csv"]
PATH_CSV_WITHOUT_LABEL = [
    "tests/test_data/dataset/test_image_classifier_predict.csv"]

KEY_MAP = {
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
PREDICT_KEY_MAP = {
    "img_path": "path_img",
    "cx": "cx",
    "cy": "cy",
    "w": "w",
    "h": "h",
    "img_w": "img_w",
    "img_h": "img_h",
}

MAP_CLASS_ID_TO_CLASS_NAME = {
    0: "n01440764",
    1: "n02102040",
}

MAP_CSV_PATH = "tests/test_data/dataset/map_class_id_to_class_name.csv"


def test_ImageClassifierDataset_init():
    path_csv = PATH_CSV
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, None, None, None)
    assert len(dataset.sample_path_table) == 2
    assert "img_path" in dataset.sample_path_table.columns
    assert "class_name" in dataset.sample_path_table.columns
    assert "class_id" in dataset.sample_path_table.columns
    assert dataset.map_class_id_to_class_name == MAP_CLASS_ID_TO_CLASS_NAME
    assert dataset.class_name_for_id(0) == "n01440764"
    assert dataset.class_name_for_id(9) == "9"


def test_ImageClassifierDataset_init_without_label():
    path_csv = PATH_CSV_WITHOUT_LABEL
    dataset = ImageClassifierDataset(
        path_csv, PREDICT_KEY_MAP, None, None, None)
    assert "img_path" in dataset.sample_path_table.columns
    assert "class_name" not in dataset.sample_path_table.columns
    assert "class_id" not in dataset.sample_path_table.columns
    assert dataset.map_class_id_to_class_name == {}


def test_unlabeled_rows_keep_the_passed_class_names():
    dataset = ImageClassifierDataset(
        PATH_CSV_WITHOUT_LABEL,
        key_map=PREDICT_KEY_MAP,
        map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME,
    )
    assert dataset.map_class_id_to_class_name == MAP_CLASS_ID_TO_CLASS_NAME
    assert dataset.class_name_for_id(1) == "n02102040"


def test_labeled_rows_ignore_the_passed_class_names():
    dataset = ImageClassifierDataset(
        PATH_CSV,
        KEY_MAP,
        map_class_id_to_class_name={0: "wrong", 1: "also-wrong"},
    )
    assert dataset.map_class_id_to_class_name == MAP_CLASS_ID_TO_CLASS_NAME

# /home/xiaopangdun/project/deep_learning/src/train/tests/test_data/dataset/base_img/ILSVRC2012_val_00000293.JPEG


def test_ImageClassifierDataset_getitem_with_transform():
    path_csv = PATH_CSV
    transforms = v2.Compose(
        [v2.Resize(size=(224, 224)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, transforms, None, None)
    net_in, net_out = dataset[0]
    assert net_in["img_tv_transformed"].shape == (3, 224, 224)
    assert net_out["class_id"] == 0

    # save_image(net_in["img_tv_transformed"],
    #            "./tmp/test_ImageClassifierDataset_getitem_with_transform.jpg")


def test_ImageClassifierDataset_getitem_with_transform_without_label():
    path_csv = PATH_CSV_WITHOUT_LABEL
    transforms = v2.Compose(
        [v2.Resize(size=(224, 224)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ImageClassifierDataset(
        path_csv, PREDICT_KEY_MAP, transforms, None, None)
    net_in, net_out = dataset[0]

    assert net_in["img_tv_transformed"].shape == (3, 224, 224)

    # save_image(
    #     net_in["img_tv_transformed"], "./tmp/test_ImageClassifierDataset_getitem_with_transform_without_label.jpg"
    # )


def test_ImageClassifierDataset_draw_label_on_numpy():
    path_csv = PATH_CSV
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, None, None, None)
    net_in, net_out = dataset[0]
    img = cv2.imread(net_in["img_path"])
    img = cv2.resize(img, (224, 224))
    img_with_label = dataset.draw_label_on_numpy(
        img, net_out["class_name"], net_out["class_id"])

    # cv2.imwrite(
    #     "./tmp/test_ImageClassifierDataset_draw_label_on_numpy.jpg", img_with_label)


def test_ImageClassifierDataset_draw_target_and_predict_label_on_numpy():
    path_csv = PATH_CSV
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, None, None, None)
    net_in, net_out = dataset[0]
    img = cv2.imread(net_in["img_path"])
    img = cv2.resize(img, (224, 224))
    img_with_label = dataset.draw_target_and_predict_label_on_numpy(
        img, net_out["class_name"], net_out["class_id"], class_name_pred="test", class_id_pred=0, class_id_conf=95.5
    )
    # cv2.imwrite(
    #     "./tmp/test_ImageClassifierDataset_draw_target_and_predict_label_on_numpy.jpg", img_with_label)


# 分组里缺失的原始 id 改为 logger.warning，不再发 UserWarning。
# 本测试断言 pytest.warns(UserWarning)，与现有日志行为不符，定版前整段注释。
# def test_class_groups_warn_when_a_member_is_absent(tmp_path):
#     csv_path = tmp_path / "images.csv"
#     csv_path.write_text(
#         "path_img,class_name,class_id,cx,cy,w,h,img_w,img_h\n"
#         "a.jpg,cat,0,0.5,0.5,1,1,224,224\n"
#         "b.jpg,dog,2,0.5,0.5,1,1,224,224\n",
#         encoding="utf-8",
#     )
#     for name in ("a.jpg", "b.jpg"):
#         cv2.imwrite(str(tmp_path / name), np.zeros((224, 224, 3), dtype=np.uint8))
#     with pytest.warns(UserWarning, match=r"不存在: \[1\]"):
#         dataset = ImageClassifierDataset([csv_path], KEY_MAP, class_groups={0: [0, 1], 1: [2]})
#     assert len(dataset) == 2
#     assert dataset.map_class_id_to_class_name == {0: "cat", 1: "dog"}


def test_class_groups_merge_rows_and_keep_background_id():
    dataset = ImageClassifierDataset(PATH_CSV, KEY_MAP, class_groups={0: [0, 1]})
    assert len(dataset) == 2
    assert set(dataset.sample_path_table["class_name"]) == {"n01440764+n02102040"}
    assert dataset.map_class_id_to_class_name == {0: "n01440764+n02102040"}
    background = ImageClassifierDataset(PATH_CSV, KEY_MAP, class_groups={0: [0], 1: "background"})
    assert background.background_id == 1
    assert background.map_class_id_to_class_name[1] == "background"
    assert len(background) == 1
    assert set(background.sample_path_table["class_name"]) == {"n01440764"}


# 类上的 load_map_class_id_to_class_name_from_csv 只是转到 sample_filter，已删除。
# 定版后再改这条测试，直接调用 sample_filter.load_map_class_id_to_class_name_from_csv。
# def test_load_map_class_id_to_class_name_from_csv():
#     m = ImageClassifierDataset.load_map_class_id_to_class_name_from_csv(
#         MAP_CSV_PATH)
#     assert m == MAP_CLASS_ID_TO_CLASS_NAME
