"""分类 test 可视化：错分目录、边框色、混淆矩阵落到 logger 目录。"""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from lovely_deep_learning.callback.attribute_classifier import (
    SaveAttributeClassifierPredictVisualizationCallback,
    SaveAttributeClassifierTestEvaluationCallback,
)
from lovely_deep_learning.callback.image_classifier import (
    SaveImageClassifierPredictVisualizationCallback,
    SaveImageClassifierTestEvaluationCallback,
)
# 目标检测测试/预测落盘已拆成评估回调和预测回调，旧合并类已删除。
# from lovely_deep_learning.callback.object_detect import (
#     SaveObjectDetectTestPredictVisualizationCallback,
# )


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


def _stacked_sample(path: str, class_id: int, class_name: str, pred_id: int, conf: float = 0.8):
    net_in = {
        "img": torch.zeros(1, 3, 8, 8),
        "img_path": [path],
        "img_shape": [(8, 8, 3)],
    }
    net_out = {"class_id": torch.tensor([class_id]), "class_name": [class_name]}
    outputs = {
        "metric_preds": {
            "pred_ids": torch.tensor([pred_id]),
            "pred_conf": torch.tensor([conf]),
        }
    }
    return outputs, (net_in, net_out)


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


def test_stacked_collate_batch_records_prediction(tmp_path):
    dataset = _Dataset()
    trainer = SimpleNamespace(
        log_dir=str(tmp_path / "run"),
        logger=SimpleNamespace(experiment=_Experiment(), log_dir=str(tmp_path / "run")),
        loggers=[],
        test_dataloaders=SimpleNamespace(dataset=dataset),
    )
    module = SimpleNamespace(global_step=1)
    callback = SaveImageClassifierTestEvaluationCallback(save_dir=str(tmp_path / "run"))
    callback.on_test_batch_end(
        trainer, module, *_stacked_sample("/data/a.jpg", 0, "head-age_0", 1, 0.4), 0
    )
    callback.on_test_end(trainer, module)

    assert callback._test_target_ids == [0]
    assert callback._test_pred_ids == [1]


def test_checkpoint_evaluations_are_isolated_on_repeated_runs(tmp_path):
    version_dir = tmp_path / "version_9"
    ckpt = version_dir / "checkpoints" / "last.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"checkpoint")
    trainer = SimpleNamespace(ckpt_path=str(ckpt), log_dir=tmp_path / "version_10")
    callback = SaveImageClassifierTestEvaluationCallback()
    roots = []
    for _ in range(2):
        callback.on_test_epoch_start(trainer, None)
        assert callback._prepare_output_dirs(trainer)
        roots.append(callback.save_dir)
        manifest = json.loads((callback.save_dir / "evaluation_manifest.json").read_text())
        assert manifest["checkpoint_path"] == str(ckpt)
        assert manifest["checkpoint_sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
        assert callback.save_dir.parent == version_dir / "evaluations" / "last"
    assert roots[0] != roots[1]
    assert not trainer.log_dir.exists()

    trainer.ckpt_path = None
    callback.on_test_epoch_start(trainer, None)
    assert callback._prepare_output_dirs(trainer)
    assert callback.save_dir == trainer.log_dir


@pytest.mark.parametrize(("callback_class", "stage", "folder"), [
    (SaveImageClassifierPredictVisualizationCallback, "predict", "predictions"),
    (SaveAttributeClassifierTestEvaluationCallback, "test", "evaluations"),
    (SaveAttributeClassifierPredictVisualizationCallback, "predict", "predictions"),
])
def test_classification_outputs_follow_checkpoint(tmp_path, callback_class, stage, folder):
    ckpt = tmp_path / "last.ckpt"
    ckpt.touch()
    trainer = SimpleNamespace(ckpt_path=ckpt)
    callback = callback_class()
    getattr(callback, f"on_{stage}_epoch_start")(trainer, None)
    assert callback._root(trainer).parent == tmp_path / folder / "last"
    assert callback_class(save_dir=str(tmp_path / "explicit"))._root(trainer) == tmp_path / "explicit"


# 旧检测可视化回调默认不归档，且测试/预测写在同一个类里。现已拆开并默认跟随本地 checkpoint。
# def test_detection_archive_requires_opt_in(tmp_path):
#     ckpt = tmp_path / "last.ckpt"
#     ckpt.touch()
#     trainer = SimpleNamespace(ckpt_path=ckpt)
#     callback = SaveObjectDetectTestPredictVisualizationCallback()
#     callback.on_test_epoch_start(trainer, None)
#     assert callback.save_dir is None
#     assert not (tmp_path / "evaluations").exists()
#
#     callback = SaveObjectDetectTestPredictVisualizationCallback(auto_archive=True)
#     callback.on_test_epoch_start(trainer, None)
#     assert callback.save_dir.parent == tmp_path / "evaluations" / "last"
#     callback.on_predict_epoch_start(trainer, None)
#     assert callback.save_dir.parent == tmp_path / "predictions" / "last"
#     assert callback.save_dir_pred.is_dir()
#
#     trainer.ckpt_path = None
#     callback.on_predict_epoch_start(trainer, None)
#     assert callback.save_dir is None
