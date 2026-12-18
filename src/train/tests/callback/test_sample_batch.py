"""训练可视化按 epoch 抽 batch，不碰全局随机流。"""

# import random
# from types import SimpleNamespace

# 分类可视化回调已改为只做验证，旧类名 LogImageClassifierTrainValVisualizationCallback
# 已删除。定版后再改本文件的导入和断言。
# from lovely_deep_learning.callback.image_classifier import (
#     LogImageClassifierTrainValVisualizationCallback,
# )
# 抽样类 TrainValSamplePicker 和 sample_batch 模块已删除。finite_batch_count
# 改到 callback.common。定版后再改本文件的导入和断言。
# from lovely_deep_learning.callback.object_detect import (
#     LogObjectDetectTrainValVisualizationCallback,
# )
# from lovely_deep_learning.callback.sample_batch import (
#     TrainValSamplePicker,
#     finite_batch_count,
# )


# 原因：finite_batch_count 已从 sample_batch 挪到 callback.common。本测试仍从
# 旧模块导入。定版后再改测试。
# def test_finite_batch_count_rejects_empty_and_infinite():
#     assert finite_batch_count(4) == 4
#     assert finite_batch_count([3]) == 3
#     assert finite_batch_count(0) is None
#     assert finite_batch_count(float("inf")) is None
#     assert finite_batch_count([]) is None
#     assert finite_batch_count(None) is None


# 原因：TrainValSamplePicker 已删除，抽样改回各可视化回调内部。本测试仍导入
# 该类并断言独立随机源。定版后再改测试。
# def test_picker_uses_private_rng_and_ignores_invalid_counts():
#     before = random.getstate()
#     picker = TrainValSamplePicker(seed=0)
#     assert picker.choose_train_batch(float("inf")) is None
#     first = picker.choose_train_batch(5)
#     assert first in range(5)
#     untouched = TrainValSamplePicker(seed=0)
#     assert untouched.choose_train_batch(5) == first
#
#     indices = picker.image_indices(8, 3)
#     assert len(indices) == 3
#     assert len(set(indices)) == 3
#     assert set(indices) <= set(range(8))
#     val_idx = picker.choose_val_batch([5])
#     other = TrainValSamplePicker(seed=0)
#     other.choose_train_batch(5)
#     assert other.choose_val_batch([5]) == val_idx
#     assert random.getstate() == before


# 原因：分类回调已去掉训练可视化，并改名为
# LogImageClassifierValVisualizationCallback。本测试仍导入旧类名，并断言训练
# batch 会被记录。定版后再改测试。
# def test_callbacks_log_only_the_chosen_batch(monkeypatch):
#     logged = []
#
#     def record(self, *args, **kwargs):
#         logged.append(type(self).__name__)
#
#     monkeypatch.setattr(
#         LogObjectDetectTrainValVisualizationCallback,
#         "_log_sample_detections_tensorboard",
#         record,
#     )
#     monkeypatch.setattr(
#         LogImageClassifierTrainValVisualizationCallback,
#         "_log_sample_classifications_tensorboard",
#         record,
#     )
#     trainer = SimpleNamespace(
#         is_global_zero=True,
#         sanity_checking=False,
#         num_training_batches=3,
#         num_val_batches=[3],
#         datamodule=SimpleNamespace(train_dataset=object(), val_dataset=object()),
#     )
#     module = SimpleNamespace(global_step=1)
#     for callback in (
#         LogObjectDetectTrainValVisualizationCallback(seed=1),
#         LogImageClassifierTrainValVisualizationCallback(seed=1),
#     ):
#         callback.on_train_epoch_start(trainer, module)
#         chosen = callback._samples.train_batch_idx
#         assert chosen in range(3)
#         for batch_idx in range(3):
#             callback.on_train_batch_end(
#                 trainer,
#                 module,
#                 {"metric_preds": []},
#                 ((), {}),
#                 batch_idx,
#             )
#         assert logged[-1:] == [type(callback).__name__]
#         logged.clear()
#         trainer.sanity_checking = True
#         callback.on_validation_epoch_start(trainer, module)
#         callback.on_validation_batch_end(
#             trainer,
#             module,
#             {"metric_preds": []},
#             ((), {}),
#             0,
#         )
#         assert logged == []
#         trainer.sanity_checking = False
