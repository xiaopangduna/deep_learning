import cv2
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


def test_ImageClassifierDataset_getitem_with_transform():
    path_csv = PATH_CSV
    transforms = v2.Compose(
        [v2.Resize(size=(224, 224)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, transforms, None, None)
    net_in, net_out = dataset[0]
    assert net_in["img_tv_transformed"].shape == (3, 224, 224)
    assert net_out["class_id"] == 0


def test_ImageClassifierDataset_getitem_with_transform_without_label():
    path_csv = PATH_CSV_WITHOUT_LABEL
    transforms = v2.Compose(
        [v2.Resize(size=(224, 224)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ImageClassifierDataset(
        path_csv, PREDICT_KEY_MAP, transforms, None, None)
    net_in, net_out = dataset[0]

    assert net_in["img_tv_transformed"].shape == (3, 224, 224)


def test_ImageClassifierDataset_draw_label_on_numpy():
    path_csv = PATH_CSV
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, None, None, None)
    net_in, net_out = dataset[0]
    img = cv2.imread(net_in["img_path"])
    img = cv2.resize(img, (224, 224))
    dataset.draw_label_on_numpy(
        img, net_out["class_name"], net_out["class_id"])


def test_ImageClassifierDataset_draw_target_and_predict_label_on_numpy():
    path_csv = PATH_CSV
    dataset = ImageClassifierDataset(path_csv, KEY_MAP, None, None, None)
    net_in, net_out = dataset[0]
    img = cv2.imread(net_in["img_path"])
    img = cv2.resize(img, (224, 224))
    dataset.draw_target_and_predict_label_on_numpy(
        img, net_out["class_name"], net_out["class_id"], class_name_pred="test", class_id_pred=0, class_id_conf=95.5
    )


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


def test_read_rgb_tensor_exif_and_fallback(tmp_path):
    import numpy as np
    from PIL import Image
    from lovely_deep_learning.utils.image import (
        convert_img_from_numpy_to_tensor_uint8,
        crop_cxcywh,
        crop_cxcywh_tensor,
        read_bgr,
        read_rgb_tensor,
        tensor_to_bgr,
    )

    arr = np.zeros((20, 30, 3), dtype=np.uint8)
    arr[:10, :15, 0] = 240
    arr[10:, 15:, 2] = 200
    arr[:5, 25:, 1] = 180

    # EXIF orientation 6 swaps H and W
    jpg_path = tmp_path / "ori6.jpg"
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[0x0112] = 6
    im.save(jpg_path, quality=100, subsampling=0, exif=exif)
    got = read_rgb_tensor(str(jpg_path))
    ref = convert_img_from_numpy_to_tensor_uint8(read_bgr(str(jpg_path)))
    assert got is not None
    assert got.shape == ref.shape == (3, 30, 20)
    assert torch.equal(got, ref)

    # BMP fallback via read_bgr
    bmp_path = tmp_path / "sample.bmp"
    Image.fromarray(arr).save(bmp_path)
    got_bmp = read_rgb_tensor(str(bmp_path))
    ref_bmp = convert_img_from_numpy_to_tensor_uint8(read_bgr(str(bmp_path)))
    assert got_bmp is not None and torch.equal(got_bmp, ref_bmp)

    # Missing file returns None
    assert read_rgb_tensor(str(tmp_path / "missing.jpg")) is None

    # crop_cxcywh_tensor full-frame zero-copy & sub-box parity
    full = crop_cxcywh_tensor(got_bmp, 0.5, 0.5, 1.0, 1.0, 1.0)
    assert full is got_bmp
    sub_t = crop_cxcywh_tensor(got_bmp, 0.4, 0.6, 0.3, 0.4, 1.2)
    sub_np = crop_cxcywh(read_bgr(str(bmp_path)), 0.4, 0.6, 0.3, 0.4, 1.2)
    assert torch.equal(sub_t, convert_img_from_numpy_to_tensor_uint8(sub_np))

    # tensor_to_bgr keeps uint8 un-normalized even when norm_mean/norm_std are passed
    bgr_u8 = tensor_to_bgr(got_bmp, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    assert np.array_equal(bgr_u8, read_bgr(str(bmp_path)))


def test_compact_row_index_supports_negative_index_and_table_replacement():
    dataset = ImageClassifierDataset(PATH_CSV, KEY_MAP, None, None, None)
    net_in_last, net_out_last = dataset[-1]
    net_in_1, net_out_1 = dataset[1]
    assert net_in_last["img_path"] == net_in_1["img_path"]
    assert net_out_last == net_out_1

    # Reassigning sample_path_table triggers lazy index rebuild
    dataset.sample_path_table = dataset.sample_path_table.iloc[[1]].reset_index(drop=True)
    assert len(dataset) == 1
    net_in_re, net_out_re = dataset[0]
    assert net_in_re["img_path"] == net_in_1["img_path"]
    assert net_out_re == net_out_1
