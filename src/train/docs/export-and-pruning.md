# 导出与剪枝

### 导出

走 `train.py export`。`--export_format` 为 `onnx` 或 `pt`；输入尺寸、opset 等仍读 YAML 里的 `exporter`。

```bash
uv run python scripts/train.py export \
  --config configs/experiments/object_detect_COCO8.yaml \
  --ckpt_path logs/object_detect_COCO8/version_0/checkpoints/last.ckpt \
  --export_format onnx
```

不传 `--ckpt_path` 时使用 YAML 中的初始权重。有 checkpoint 时，默认写到该 ckpt 同目录（例如 `last.onnx`）。

### 剪枝

```bash
uv run python scripts/train.py prune \
  --config logs/image_classifiter_IMAGE_NETTE/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt
```

剪枝超参在 YAML 的 `pruner.init_args`。未指定 `output_path` 时，产物为 ckpt 同目录的 `pruning{率}_{stem}.pth`。可用 CLI 覆盖剪枝率：

```bash
uv run python scripts/train.py prune \
  --config configs/experiments/image_classifiter/image_classifiter_IMAGE_NETTE.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt \
  --model.init_args.model_cfg.pruner.init_args.tp_pruner_cfg.init_args.pruning_ratio 0.5
```

剪枝后微调：把实验 YAML 里 `weight_loader.init_args.stages` 改成加载该 `.pth`（`format: torch_pruning`），再正常 `fit`。参考配置见 [configs/pruner/torch_pruning.yaml](../configs/pruner/torch_pruning.yaml)。

## 板端转换

ONNX / PT 导出之后，板端量化与转换按芯片厂商放在 `exports/`。原厂 SDK 需本地下载，**不纳入 Git**。

- 目录约定：[exports/README.md](../exports/README.md)
- 全志 AWNN：[exports/awnn/README.md](../exports/awnn/README.md)
- 星辰 SigmaStar：[exports/sigmastar/README.md](../exports/sigmastar/README.md)
