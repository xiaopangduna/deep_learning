"""训练可视化按 epoch 抽 batch，不碰全局随机流。"""

import random
from types import SimpleNamespace

from lovely_deep_learning.callback.image_classifier import (
    LogImageClassifierTrainValVisualizationCallback,
)
from lovely_deep_learning.callback.object_detect import (
    LogObjectDetectTrainValVisualizationCallback,
)
from lovely_deep_learning.callback.sample_batch import (
    TrainValSamplePicker,
    finite_batch_count,
)


def test_finite_batch_count_rejects_empty_and_infinite():
    assert finite_batch_count(4) == 4
    assert finite_batch_count([3]) == 3
    assert finite_batch_count(0) is None
    assert finite_batch_count(float("inf")) is None
    assert finite_batch_count([]) is None
    assert finite_batch_count(None) is None


def test_picker_uses_private_rng_and_ignores_invalid_counts():
    before = random.getstate()
    picker = TrainValSamplePicker(seed=0)
    assert picker.choose_train_batch(float("inf")) is None
    first = picker.choose_train_batch(5)
    assert first in range(5)
    untouched = TrainValSamplePicker(seed=0)
    assert untouched.choose_train_batch(5) == first

    indices = picker.image_indices(8, 3)
    assert len(indices) == 3
    assert len(set(indices)) == 3
    assert set(indices) <= set(range(8))
    val_idx = picker.choose_val_batch([5])
    other = TrainValSamplePicker(seed=0)
    other.choose_train_batch(5)
    assert other.choose_val_batch([5]) == val_idx
    assert random.getstate() == before


def test_callbacks_log_only_the_chosen_batch(monkeypatch):
    logged = []

    def record(self, *args, **kwargs):
        logged.append(type(self).__name__)

    monkeypatch.setattr(
        LogObjectDetectTrainValVisualizationCallback,
        "_log_sample_detections_tensorboard",
        record,
    )
    monkeypatch.setattr(
        LogImageClassifierTrainValVisualizationCallback,
        "_log_sample_classifications_tensorboard",
        record,
    )
    trainer = SimpleNamespace(
        is_global_zero=True,
        sanity_checking=False,
        num_training_batches=3,
        num_val_batches=[3],
        datamodule=SimpleNamespace(train_dataset=object(), val_dataset=object()),
    )
    module = SimpleNamespace(global_step=1)
    for callback in (
        LogObjectDetectTrainValVisualizationCallback(seed=1),
        LogImageClassifierTrainValVisualizationCallback(seed=1),
    ):
        callback.on_train_epoch_start(trainer, module)
        chosen = callback._samples.train_batch_idx
        assert chosen in range(3)
        for batch_idx in range(3):
            callback.on_train_batch_end(
                trainer,
                module,
                {"metric_preds": []},
                ((), {}),
                batch_idx,
            )
        assert logged[-1:] == [type(callback).__name__]
        logged.clear()
        trainer.sanity_checking = True
        callback.on_validation_epoch_start(trainer, module)
        callback.on_validation_batch_end(
            trainer,
            module,
            {"metric_preds": []},
            ((), {}),
            0,
        )
        assert logged == []
        trainer.sanity_checking = False
