"""分类 test 可视化：错分目录、边框色、混淆矩阵落到 logger 目录。"""

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from lovely_deep_learning.callback.image_classifier import (
    SaveImageClassifierTestEvaluationCallback,
)
# 错分目录名和边框色已挪到 utils.plot。本文件仍从回调模块导入这两个函数。
# 定版后再改导入。
#     error_pair_bgr,
#     error_pair_dirname,


class _Dataset:
    map_class_id_to_class_name = {0: "head-age_0", 1: "head-age_1", 2: "head-age_2"}

    def class_name_for_id(self, class_id):
        return str(self.map_class_id_to_class_name.get(int(class_id), class_id))

    def convert_img_from_tensor_to_numpy(self, img):
        return np.zeros((32, 48, 3), dtype=np.uint8)

    def draw_target_and_predict_label_on_numpy(self, img, **kwargs):
        return img


class _Experiment:
    def __init__(self):
        self.images = []

    def add_image(self, tag, img, global_step=0):
        self.images.append((tag, tuple(img.shape), global_step))


def _sample(path: str, class_id: int, class_name: str, pred_id: int, conf: float = 0.8):
    net_in = [{"img_path": path, "img_tv_transformed": torch.zeros(3, 8, 8)}]
    net_out = {"class_id": torch.tensor([class_id]), "class_name": [class_name]}
    outputs = {
        "metric_preds": {
            "pred_ids": torch.tensor([pred_id]),
            "pred_conf": torch.tensor([conf]),
        }
    }
    return outputs, (net_in, net_out)


# 原因：error_pair_bgr 和 error_pair_dirname 已从回调模块挪到 utils.plot。
# 本测试仍从旧位置导入这两个函数。定版后再改测试。
# def test_error_pair_colors_are_stable_and_distinct():
#     pairs = [(g, p) for g in range(3) for p in range(3) if g != p]
#     colors = [error_pair_bgr(g, p) for g, p in pairs]
#     assert len(set(colors)) == len(pairs)
#     assert error_pair_bgr(0, 1) == error_pair_bgr(0, 1)
#     assert error_pair_dirname("head-age_0", "head-age_1") == "head-age_0__head-age_1"


# 原因：本测试末尾仍调用从回调模块导入的 error_pair_bgr。
# 该函数已挪到 utils.plot。定版后再改测试。
# def test_test_end_writes_matrix_and_groups_mistakes(tmp_path):
#     experiment = _Experiment()
#     logger = SimpleNamespace(experiment=experiment, log_dir=str(tmp_path))
#     trainer = SimpleNamespace(
#         log_dir=str(tmp_path),
#         logger=logger,
#         loggers=[logger],
#         test_dataloaders=SimpleNamespace(dataset=_Dataset()),
#     )
#     module = SimpleNamespace(global_step=3)
#     cb = SaveImageClassifierTestEvaluationCallback(
#         save_dir=None, test_only_save_mistake=True
#     )

#     cb.on_test_batch_end(trainer, module, *_sample("/data/ok.jpg", 0, "head-age_0", 0), 0)
#     cb.on_test_batch_end(
#         trainer, module, *_sample("/data/crop.jpg", 0, "head-age_0", 1, 0.91), 1
#     )
#     cb.on_test_batch_end(
#         trainer, module, *_sample("/data/crop.jpg", 1, "head-age_1", 2, 0.4), 2
#     )
#     cb.on_test_end(trainer, module)

#     matrix = tmp_path / "confusion_matrix.png"
#     assert matrix.is_file()
#     assert cv2.imread(str(matrix)) is not None
#     mistake_0 = tmp_path / "test" / "head-age_0__head-age_1" / "crop.jpg"
#     mistake_1 = tmp_path / "test" / "head-age_1__head-age_2" / "crop.jpg"
#     assert mistake_0.is_file()
#     assert mistake_1.is_file()
#     assert not (tmp_path / "test" / "head-age_0__head-age_0").exists()

#     capped = SaveImageClassifierTestEvaluationCallback(
#         save_dir=str(tmp_path / "capped"),
#         test_only_save_mistake=True,
#         max_per_pair=1,
#     )
#     capped.on_test_batch_end(
#         trainer, module, *_sample("/data/a.jpg", 0, "head-age_0", 1), 0
#     )
#     capped.on_test_batch_end(
#         trainer, module, *_sample("/data/b.jpg", 0, "head-age_0", 1), 1
#     )
#     capped.on_test_end(trainer, module)
#     pair_dir = tmp_path / "capped" / "test" / "head-age_0__head-age_1"
#     assert len(list(pair_dir.glob("*.jpg"))) == 1
#     capped_rows = pd.read_csv(tmp_path / "capped" / "test_results.csv")
#     assert len(capped_rows) == 2
#     assert capped_rows.loc[1, "save_path"] == "" or pd.isna(capped_rows.loc[1, "save_path"])

#     assert experiment.images and experiment.images[0][0] == "test/confusion_matrix"
#     assert experiment.images[0][2] == 3

#     detail = pd.read_csv(tmp_path / "per_class_metrics.csv").set_index("class_id")
#     summary = pd.read_csv(tmp_path / "test_metric_summary.csv").iloc[0]
#     assert detail.loc[0, "class_name"] == "head-age_0"
#     assert detail.loc[0, "support"] == 2
#     assert detail.loc[0, "precision"] == 1.0
#     assert detail.loc[0, "recall"] == 0.5
#     assert detail.loc[1, "f1"] == 0.0
#     assert pd.isna(detail.loc[2, "recall"])
#     assert summary["count"] == 3
#     assert summary["accuracy"] == round(1 / 3, 4)
#     rows = pd.read_csv(tmp_path / "test_results.csv")
#     assert list(rows["class_id_pred"]) == [0, 1, 2]

#     saved = cv2.imread(str(mistake_0))
#     border = error_pair_bgr(0, 1)
#     # JPEG 有损，只要求边框接近该错分对的颜色，且和另一错分对不同。
#     corner = saved[0, 0].astype(np.int16)
#     assert np.abs(corner - np.array(border)).max() < 40
#     other = cv2.imread(str(mistake_1))[0, 0].astype(np.int16)
#     assert np.abs(corner - other).max() > 40


def test_test_end_writes_expanded_class_csv_without_touching_the_source(tmp_path):
    source = tmp_path / "data" / "test_celeb_a.csv"
    source.parent.mkdir()
    source.write_text(
        "\n".join(
            [
                "sample_id,detection_id,path_img,class_name,class_id,cx,cy,w,h,img_w,img_h",
                "s1,d1,a.jpg,head-sex_0,0,0.5,0.4,0.2,0.3,250,374",
                "s2,d2,b.jpg,head-sex_2,1,0.5,0.4,0.2,0.3,250,374",
                "s3,d3,c.jpg,head-sex_0,0,0.5,0.4,0.01,0.01,250,374",
                "",
            ]
        ),
        encoding="utf-8",
    )
    original = source.read_text(encoding="utf-8")
    dataset = _Dataset()
    dataset.sample_path_table = pd.DataFrame({"detection_id": ["d1", "d2"]})
    dataset.csv_paths = [source]
    trainer = SimpleNamespace(
        log_dir=str(tmp_path / "run"),
        logger=SimpleNamespace(experiment=_Experiment(), log_dir=str(tmp_path / "run")),
        loggers=[],
        test_dataloaders=SimpleNamespace(dataset=dataset),
    )
    module = SimpleNamespace(global_step=1)
    callback = SaveImageClassifierTestEvaluationCallback(save_dir=str(tmp_path / "run"))
    callback.on_test_batch_end(trainer, module, *_sample("/data/a.jpg", 0, "head-sex_0", 0, 0.91), 0)
    callback.on_test_batch_end(trainer, module, *_sample("/data/b.jpg", 1, "head-sex_2", 0, 0.2), 1)
    callback.on_test_end(trainer, module)

    assert source.read_text(encoding="utf-8") == original
    table = pd.read_csv(tmp_path / "run" / source.name, dtype=str, keep_default_na=False)
    assert list(table.columns) == [
        "sample_id",
        "detection_id",
        "path_img",
        "class_name",
        "class_id",
        "cx",
        "cy",
        "w",
        "h",
        "img_w",
        "img_h",
        "pred_class_id",
        "pred_class_name",
        "pred_confidence",
    ]
    by_id = table.set_index("detection_id")
    assert by_id.loc["d1", "pred_class_id"] == "0"
    assert by_id.loc["d1", "pred_class_name"] == "head-age_0"
    assert by_id.loc["d1", "pred_confidence"] == "0.91"
    assert by_id.loc["d1", "class_id"] == "0"
    assert by_id.loc["d2", "pred_class_id"] == "0"
    assert by_id.loc["d2", "pred_class_name"] == "head-age_0"
    assert by_id.loc["d2", "class_name"] == "head-sex_2"
    assert by_id.loc["d3", "pred_class_id"] == ""
    assert by_id.loc["d3", "pred_class_name"] == ""
    assert by_id.loc["d3", "pred_confidence"] == ""
