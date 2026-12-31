# 睁眼／闭眼框级分类

两种模型共用这份操作说明。

- [MobileNetV2](head_box_eye_open_classifiter/mobilenet_v2_v0.1.1.yaml)
- [MobileNetV3-Small](head_box_eye_open_classifiter/mobilenet_v3_small_v002.yaml)

FiftyOne 启动和测试产物见[框级分类全流程](../../../docs/box-classification.md)。

## 1. 导出训练集和评估集

在 `BBM08S_head` 中分别导出训练标签 `train` 和评估标签 `test_v302`。如果使用其他训练标签，先确认训练和评估样本互不重叠。在运行导出命令的终端中设置项目根目录。若项目在其他位置，替换为实际的绝对路径。

```bash
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
export PROJECT_ROOT="/home/huangwenhua/project/2026_09_baby_monitor_08S"
cd "$PROJECT_ROOT/src/data_management"

out_dir="$PROJECT_ROOT/src/deep_learning/src/train/datasets/head-eye_open/v302_boxes"
label_tags=head-eye_open_0,head-eye_open_1,head-eye_open_2

# train
uv run python scripts/export_boxes_to_csv.py \
  --dataset BBM08S_head --out-dir "$out_dir" \
  --sample-tags train --labels head --label-tags "$label_tags"
# test_v302
uv run python scripts/export_boxes_to_csv.py \
  --dataset BBM08S_head --out-dir "$out_dir" \
  --sample-tags test_v302 --labels head --label-tags "$label_tags"
# test_303 均衡开眼和闭眼数量5000：5000
uv run python scripts/export_boxes_to_csv.py \
  --dataset BBM08S_head --out-dir "$out_dir" \
  --sample-tags test_v303 --labels head --label-tags "$label_tags"
# test_304 去重，并均衡开眼和闭眼数量5500：5500
uv run python scripts/export_boxes_to_csv.py \
  --dataset BBM08S_head --out-dir "$out_dir" \
  --sample-tags test_v304 --labels head --label-tags "$label_tags"
```

两次导出使用相同的 `--label-tags` 顺序，原始 `class_id` 依次为 `0`（睁眼）、`1`（半睁眼）、`2`（闭眼）。分类使用一框一行的 `train.csv` 和 `test_v302.csv`。每次导出的 `.samples.csv` 是图片清单，`.json` 记录类别映射和统计。移动 CSV 时按新目录重算相对 `path_img`。

## 2. 配置并训练

把所选实验 YAML 中 `data.init_args` 的对应字段改为以下值，其他数据参数沿用该实验配置。

```yaml
train_csv_paths: [datasets/head-eye_open/v302_boxes/train.csv]
val_csv_paths: [datasets/head-eye_open/v302_boxes/test_v302.csv]
test_csv_paths: [datasets/head-eye_open/v302_boxes/test_v302.csv]
predict_csv_paths: [datasets/head-eye_open/v302_boxes/test_v302.csv]
key_map: {"img_path": "path_img", "class_name": "label_tag", "class_id": "class_id", "cx": "cx", "cy": "cy", "w": "w", "h": "h", "img_w": "img_w", "img_h": "img_h"}
class_groups:
  0: [0]
  1: [2]
```

模型的 `num_classes` 保持为 `2`。上面的 `class_groups` 会过滤半睁眼，并把原始闭眼类别 `2` 映射为模型类别 `1`。

在本仓库执行。`fit` 每个 epoch 在验证集上算指标，并按 YAML 里的 `EarlyStopping`、`ModelCheckpoint` 存权重。睁眼实验里 checkpoint 看 `val_acc_macro`。

```bash
cd "$PROJECT_ROOT/src/deep_learning/src/train"

uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1.yaml
```

MobileNetV3-Small 换成：

```bash
uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/head_box_eye_open_classifiter/mobilenet_v3_small_v002.yaml
```

冒烟测试只跑极少 step，用来确认表、裁剪和训练循环能走通：

```bash
uv run python scripts/train.py fit \
  --config configs/experiments/image_classifiter/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1.yaml \
  --trainer.fast_dev_run true
```

训练开始时，`SaveImageClassifierDistributionCallback` 把筛完后的类别人数和框几何写到本次日志目录。`LogImageClassifierValVisualizationCallback` 每个 epoch 把验证样本图画进 TensorBoard。checkpoint 和本次实际使用的 `config.yaml` 在 `logs/<实验名>/version_N/`。

断点续训时指定该次运行保存的配置和 `last.ckpt`。要继续写到同一日志目录，同时指定 `--trainer.logger.init_args.version`：

```bash
uv run python scripts/train.py fit \
  --config logs/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1/version_0/config.yaml \
  --ckpt_path logs/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1/version_0/checkpoints/last.ckpt \
  --trainer.logger.init_args.version 0
```

路径里的实验名、`version_N` 和 checkpoint 文件名换成实际产物。

## 3. 测试

```bash
uv run python scripts/train.py test \
  --config logs/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1/version_0/config.yaml \
  --ckpt_path logs/head_box_eye_open_classifiter/mobilenet_v2_v0.1.1/version_0/checkpoints/last.ckpt
```

用实际训练生成的 `config.yaml` 和 checkpoint 替换示例路径。回写使用本次测试生成的扩列版 `test_v302.csv`，其中保留原始 `class_id` 并添加 `pred_class_id`。

## 4. 回写 FiftyOne

```bash
cd "$PROJECT_ROOT/src/data_management"

uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \
  --dataset BBM08S_head \
  --csv /path/to/evaluations/run/test_v302.csv \
  --classes head-eye_open_0:0,head-eye_open_2:2 \
  --sample-tag eye_v302_pred \
  --dry-run
# 更新属性
uv run python scripts/update_label_attributes_from_tags.py   --dataset BBM08S_head   --sample-tags test   --classes head   --fields eye_open   
```

将 `--csv` 换成本次测试生成的扩列表路径。`--classes` 按模型输出顺序列出类别，冒号后的数字是导出表中的原始类别 ID。核对匹配数与异常行后，移除 `--dry-run` 执行回写。
