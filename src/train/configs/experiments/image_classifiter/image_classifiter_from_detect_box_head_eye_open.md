# 睁眼框级分类

两种模型共用这份操作说明。

- [MobileNetV2](image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml)
- [MobileNetV3-Small](image_classifiter_from_detect_box_head_eye_open_mobilenet_v3_small_v002.yaml)

FiftyOne 启动、字段约定、测试产物和回写规则见[框级分类全流程](../../../docs/box-classification.md)。

## 1. 导出睁眼数据

数据集是 `BBM08S_head`，训练 tag 是 `train_v302`，测试 tag 是 `test_v302`。

命令中的 `PROJECT_ROOT` 指项目 `2026_09_baby_monitor_08S` 的根目录，执行前请在 shell 中设置该变量，并将 `/path/to/dataset` 换成实际数据目录。

```bash
cd "$PROJECT_ROOT/src/data_management"

uv run python scripts/export_box_classes_to_csv.py   --dataset BBM08S_head   --out-dir /home/huangwenhua/project/2026_09_baby_monitor_08S/src/deep_learning/src/train/datasets/head-eye_open/v302_eye_cls   --sample-tags train_v302   --classes head-eye_open_0,head-eye_open_1,head-eye_open_2   

uv run python scripts/export_box_classes_to_csv.py   --dataset BBM08S_head   --out-dir /home/huangwenhua/project/2026_09_baby_monitor_08S/src/deep_learning/src/train/datasets/head-eye_open/v302_eye_cls   --sample-tags test_v302   --classes head-eye_open_0,head-eye_open_1,head-eye_open_2   

```

训练集和测试集用同一份 `--classes`，顺序也相同。上面只导出睁眼 `2` 和闭眼 `0`，`class_id` 分别是 `0` 和 `1`，与当前睁眼实验的两类输出对齐。若还要保留半睁眼，把 `--classes` 写成三类，并同步改 YAML 的分类头维数和 `class_groups`。

导出后的目录：

```text
/path/to/dataset/eye/v302_eye_cls/
├── train_v302.csv
├── train_v302.json
├── test_v302.csv
└── test_v302.json
```

## 2. 配置并训练

两份表使用相同的类别顺序。重新导出后，睁眼 `head-eye_open_0` 是 `class_id=0`，闭眼 `head-eye_open_2` 是 `class_id=1`。若要加入半睁眼，三个环节都要使用同一份三类列表，并同步调整分类头输出维数和 `class_groups`。

把实验 YAML 的 CSV 路径改成这些文件。当前睁眼配置示例：

```yaml
train_csv_paths: [/path/to/dataset/eye/v302_eye_cls/train_v302.csv]
val_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
test_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
predict_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
```

当前仓库里的睁眼 YAML 仍指向旧表，并且用 `class_groups` 把原始 id `2` 映成训练 id `1`。按上面的流程重导两类表之后，把 CSV 路径改到新表，并让训练 id 与导出 `class_id` 一致，再训练、测试、写回。

在本仓库执行。`fit` 每个 epoch 在验证集上算指标，并按 YAML 里的 `EarlyStopping`、`ModelCheckpoint` 存权重。睁眼实验里 checkpoint 看 `val_acc_macro`。

```bash
cd "$PROJECT_ROOT/src/deep_learning/src/train"

uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml
```

MobileNetV3-Small 换成：

```bash
uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v3_small_v002.yaml
```

冒烟测试只跑极少 step，用来确认表、裁剪和训练循环能走通：

```bash
uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml \
  --trainer.fast_dev_run true
```

训练开始时，`SaveImageClassifierDistributionCallback` 把筛完后的类别人数和框几何写到本次日志目录。`LogImageClassifierValVisualizationCallback` 每个 epoch 把验证样本图画进 TensorBoard。checkpoint 和本次实际使用的 `config.yaml` 在 `logs/<实验名>/version_N/`。

断点续训时指定该次运行保存的配置和 `last.ckpt`。要继续写到同一日志目录，同时指定 `--trainer.logger.init_args.version`：

```bash
uv run python scripts/train.py fit \
  --config logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/checkpoints/last.ckpt \
  --trainer.logger.init_args.version 0
```

路径里的实验名、`version_N` 和 checkpoint 文件名换成实际产物。

## 3. 测试

```bash
uv run python scripts/train.py test \
  --config logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/checkpoints/last.ckpt
```

用实际训练生成的 `config.yaml` 和 checkpoint 替换示例路径。回写使用本次测试日志目录生成的 `test_v302.csv`。

## 4. 回写 FiftyOne

```bash
cd "$PROJECT_ROOT/src/data_management"

uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \
  --dataset BBM08S_head \
  --csv "$PROJECT_ROOT/src/deep_learning/src/train"/logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_1/test_v302.csv \
  --classes head-eye_open_0,head-eye_open_2 \
  --sample-tag eye_v302_pred \
  --dry-run
```

核对匹配数与异常行后，移除 `--dry-run` 执行回写。
