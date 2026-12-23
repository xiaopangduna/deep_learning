# 统一 CLI

所有实验配置都走同一个入口：`uv run python scripts/train.py <子命令> --config <yaml>`。

以下命令均在训练项目根目录执行。

| 子命令 | 作用 |
|--------|------|
| `fit` | 训练。每个 epoch 在验证集上做早停和选 checkpoint。`--ckpt_path` 用于断点续训 |
| `validate` | 单独跑训练用的那份验证集，和 `fit` 里每个 epoch 的验证是同一步 |
| `test` | 在带真值的测试集上做一次完整评估，并把预测写到本次日志目录 |
| `predict` | 数据没有真值。只把预测写到本次日志目录，不算准确性 |
| `export` | 导出 ONNX / PT（细节在 YAML 的 `exporter`） |
| `prune` | 结构化剪枝，写出 `.pth` |

导出、剪枝和微调命令见[导出与剪枝](export-and-pruning.md)。

下面以 ImageNette 为例。路径里的 `version_N`、checkpoint 文件名请换成实际产物。

### 训练

```bash
python scripts/train.py fit \
  --config configs/experiments/image_classifiter_IMAGE_NETTE.yaml \
  --trainer.fast_dev_run true
  
uv run python scripts/train.py fit --config configs/experiments/image_classifiter/image_classifiter_IMAGE_NETTE.yaml
```

### 断点续训

指定 `--trainer.logger.init_args.version` 会继续写到同一日志目录，否则会新建 version。

```bash
uv run python scripts/train.py fit \
  --config logs/image_classifiter_IMAGE_NETTE/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt \
  --trainer.logger.init_args.version 0
```

`fit` 的 `--ckpt_path` 会恢复完整训练状态（权重、优化器、epoch）。`export` / `prune` 的 `--ckpt_path` 只加载模型权重。

### 验证 / 测试 / 预测

```bash
uv run python scripts/train.py validate \
  --config logs/image_classifiter_IMAGE_NETTE/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt

uv run python scripts/train.py test \
  --config logs/image_classifiter_IMAGE_NETTE/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt

uv run python scripts/train.py predict \
  --config logs/image_classifiter_IMAGE_NETTE/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_IMAGE_NETTE/version_0/checkpoints/last.ckpt
```

`fit` 里每个 epoch 的验证和单独的 `validate` 走同一套 `validation_step`。图像分类在验证和测试结束时记录准确率：`average: micro` 时日志键是 `val_acc` / `test_acc`，`average: macro` 时是 `val_acc_macro` / `test_acc_macro`。`test` 另外写出混淆矩阵、逐类指标和样本图。框级测试表带 `detection_id` 时，再写一份给 FiftyOne 回写用的扩表。

Lightning CLI 参数可覆盖 YAML，例如 `--trainer.max_epochs 5`、`--trainer.fast_dev_run true`。
