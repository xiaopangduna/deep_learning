import pytest
import subprocess


@pytest.mark.cli
def test_ImageNet_image_classifier_fit():
    result = subprocess.run(
        [
            "python",
            "scripts/train.py",
            "fit",
            "--config",
            "configs/experiments/image_classifiter/image_classifiter_IMAGE_NET.yaml",
            "--trainer.fast_dev_run",
            "true",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
