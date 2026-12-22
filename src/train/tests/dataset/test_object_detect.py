import cv2
import torch
import numpy as np
from torchvision.transforms import v2
from lovely_deep_learning.dataset.object_detect import ObjectDetectDataset
from lovely_deep_learning.loss.object_detect import DetectionLossYOLOv8
from lovely_deep_learning.utils.batch import net_in_sample, stack_batch_images


PATH_CSV = ["tests/test_data/coco8/train.csv"]
PATH_CSV_WITHOUT_LABEL = [
    "tests/test_data/coco8/predict.csv"]
KEY_MAP = {"img_path": "path_img",
           "object_label_path": "path_label_detect_yolo"}
PREDICT_KEY_MAP = {"img_path": "path_img"}
MAP_CLASS_ID_TO_CLASS_NAME = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush"
}


def test_ObjectDetectDataset_init():
    dataset = ObjectDetectDataset(csv_paths=PATH_CSV, key_map=KEY_MAP,
                                  transform=None, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    assert len(dataset.sample_path_table) == 4
    assert "img_path" in dataset.sample_path_table.columns
    assert "object_label_path" in dataset.sample_path_table.columns


def test_buffer_mosaic_uses_four_unique_images(monkeypatch):
    dataset = ObjectDetectDataset(
        csv_paths=PATH_CSV, key_map=KEY_MAP, mosaic=1.0, mosaic_size=64,
        channels=1, mosaic_buffer_sampling=True,
    )
    reads = []
    imread = cv2.imread

    def track_read(path, flag):
        reads.append(path)
        return imread(path, flag)

    monkeypatch.setattr(cv2, "imread", track_read)
    selected = []
    load_raw = dataset.load_raw

    def track_load(index):
        selected.append(index)
        return load_raw(index)

    monkeypatch.setattr(dataset, "load_raw", track_load)
    for index in range(4):
        selected.clear()
        image, target = dataset[index]
        assert image["img_path"] == dataset.sample_path_table["img_path"].iloc[index]
        assert selected[0] == index
        assert len(selected) == len(set(selected)) == 4
        assert len(reads) == 4
        assert len(target["cls_tv_transformed"]) == len(target["bboxes_xyxy_abs_tv_transformed"])

    dataset.prepare_train_cache(64)
    dataset.max_buffer = 2
    selected.clear()
    dataset[0]
    assert len(set(selected)) == 4
    assert dataset.buffer == selected[-2:]
    assert dataset.ims[0] is None


def test_ObjectDetectDataset_init_without_label():
    dataset = ObjectDetectDataset(csv_paths=PATH_CSV_WITHOUT_LABEL, key_map=PREDICT_KEY_MAP,
                                  transform=None, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    assert len(dataset.sample_path_table) == 4
    assert "img_path" in dataset.sample_path_table.columns
    assert "object_label_path" not in dataset.sample_path_table.columns


def test_stacked_detection_images_preserve_samples_and_loss_targets():
    options = dict(csv_paths=PATH_CSV, key_map=KEY_MAP, transform=v2.Resize((64, 64)))
    plain = ObjectDetectDataset(**options)
    stacked = ObjectDetectDataset(**options, stack_images=True)
    samples = [plain[0], plain[1]]
    plain_in, plain_out = plain.get_collate_fn_for_dataloader()(samples)
    stacked_in, stacked_out = stacked.get_collate_fn_for_dataloader()(samples)

    assert stacked_in["img"].shape == (2, 3, 64, 64)
    assert stacked_in["img"].device.type == "cpu"
    torch.testing.assert_close(stacked_in["img"], stack_batch_images(plain_in))
    assert net_in_sample(stacked_in, 1)["img_path"] == plain_in[1]["img_path"]
    flatten = DetectionLossYOLOv8._flatten_collated_net_out_for_loss
    expected = flatten(plain_out, torch.device("cpu"), plain_in)
    actual = flatten(stacked_out, torch.device("cpu"), stacked_in)
    torch.testing.assert_close(actual, expected)


def test_packed_detection_targets_preserve_order_and_empty_images():
    options = dict(csv_paths=PATH_CSV, key_map=KEY_MAP, transform=v2.Resize((48, 64)))
    plain = ObjectDetectDataset(**options, stack_images=True)
    packed = ObjectDetectDataset(**options, stack_images=True, pack_targets=True)
    image, target = plain[0]
    empty = dict(
        target,
        cls_tv_transformed=target["cls_tv_transformed"][:0],
        bboxes_xyxy_abs_tv_transformed=target["bboxes_xyxy_abs_tv_transformed"][:0],
    )
    samples = [(image, empty), (image, target), plain[1]]
    plain_in, plain_out = plain.get_collate_fn_for_dataloader()(samples)
    packed_in, packed_out = packed.get_collate_fn_for_dataloader()(samples)

    rows = packed_out["target_rows"]
    assert rows.device.type == "cpu" and rows.dtype == torch.float32
    assert rows.shape[0] > 0 and torch.all(rows[:, 0] >= 1)
    torch.testing.assert_close(packed_in["img"], plain_in["img"])
    flatten = DetectionLossYOLOv8._flatten_collated_net_out_for_loss
    torch.testing.assert_close(
        flatten(packed_out, torch.device("cpu"), packed_in),
        flatten(plain_out, torch.device("cpu"), plain_in),
    )

    _, empty_out = packed.get_collate_fn_for_dataloader()([(image, empty)])
    assert empty_out["target_rows"].shape == (0, 6)


def test_ImageClassifierDataset_getitem_with_transform():
    transforms = v2.Compose(
        [v2.Resize(size=(640, 640)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ObjectDetectDataset(csv_paths=PATH_CSV, key_map=KEY_MAP,
                                  transform=transforms, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    assert net_in["img_tv_transformed"].shape == (3, 640, 640)


def test_ObjectDetectDataset_getitem_with_transform_without_label():
    transforms = v2.Compose(
        [v2.Resize(size=(640, 640)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ObjectDetectDataset(csv_paths=PATH_CSV_WITHOUT_LABEL, key_map=PREDICT_KEY_MAP,
                                  transform=transforms, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    assert net_in["img_tv_transformed"].shape == (3, 640, 640)


def test_ObjectDetectDataset_draw_label_on_numpy():
    expected_bboxes_xyxy = np.array(
        [[1.0, 20.0, 442.0, 399.0]], dtype=np.float32)

    dataset = ObjectDetectDataset(csv_paths=PATH_CSV, key_map=KEY_MAP,
                                  transform=None, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    img_np = cv2.imread(net_in["img_path"])
    bboxes_xyxy = net_out["bboxes_xyxy_abs_tv_transformed"].numpy()
    cls_np = net_out["cls_np"]
    dataset.draw_label_on_numpy(img_np, bboxes_xyxy, cls_np)
    np.testing.assert_allclose(
        bboxes_xyxy,
        expected_bboxes_xyxy,
        atol=2.0,
        rtol=0.0,
        err_msg="像素 XYXY 与期望值逐元素绝对差应 ≤2",
    )


def test_ObjectDetectDataset_draw_target_and_predict_label_on_numpy():
    """左右拼接：左预测、右真值；预测暂与真值使用同一组框与类别。"""
    expected_bboxes_xyxy = np.array(
        [[1.0, 20.0, 442.0, 399.0]], dtype=np.float32)

    dataset = ObjectDetectDataset(csv_paths=PATH_CSV, key_map=KEY_MAP,
                                  transform=None, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    img_np = cv2.imread(net_in["img_path"])
    bboxes_xyxy = net_out["bboxes_xyxy_abs_tv_transformed"].numpy()
    cls_np = net_out["cls_np"]
    np.testing.assert_allclose(
        bboxes_xyxy,
        expected_bboxes_xyxy,
        atol=2.0,
        rtol=0.0,
        err_msg="像素 XYXY 与期望值逐元素绝对差应 ≤2",
    )
    pred_scores = np.ones(bboxes_xyxy.shape[0], dtype=np.float32)
    img_pair = ObjectDetectDataset.draw_target_and_predict_label_on_numpy(
        img_np,
        bboxes_xyxy,
        cls_np,
        bboxes_xyxy,
        cls_np,
        class_names=MAP_CLASS_ID_TO_CLASS_NAME,
        pred_scores=pred_scores,
    )
    h, w = img_np.shape[:2]
    gap = 3
    assert img_pair.shape == (h, 2 * w + gap, 3)


def test_ObjectDetectDataset_draw_label_on_numpy_with_transform():
    expected_bboxes_xyxy = np.array(
        [[1.0, 30.0, 442.0, 601.0]], dtype=np.float32)

    transforms = v2.Compose(
        [v2.Resize(size=(640, 640)), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = ObjectDetectDataset(csv_paths=PATH_CSV, key_map=KEY_MAP,
                                  transform=transforms, map_class_id_to_class_name=MAP_CLASS_ID_TO_CLASS_NAME)
    net_in, net_out = dataset[0]
    img_tensor = net_in["img_tv_transformed"]
    img_np = dataset.convert_img_from_tensor_to_numpy(img_tensor)
    bboxes_xyxy = net_out["bboxes_xyxy_abs_tv_transformed"].numpy()
    cls_np = net_out["cls_tv_transformed"].numpy()

    img_with_label = dataset.draw_label_on_numpy(img_np, bboxes_xyxy, cls_np)
    assert img_with_label.shape == (640, 640, 3)
    np.testing.assert_allclose(
        bboxes_xyxy,
        expected_bboxes_xyxy,
        atol=2.0,
        rtol=0.0,
        err_msg="像素 XYXY 与期望值逐元素绝对差应 ≤2",
    )


def test_ObjectDetectDataset_without_train_aug_keeps_original_hw():
    dataset = ObjectDetectDataset(
        csv_paths=PATH_CSV,
        key_map=KEY_MAP,
        transform=None,
    )
    net_in, net_out = dataset[0]
    h, w = net_in["img_shape"][0], net_in["img_shape"][1]
    assert tuple(net_in["img_tv_transformed"].shape[-2:]) == (h, w)
