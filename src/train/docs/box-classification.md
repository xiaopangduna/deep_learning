# 框级分类全流程

## 与 data_management 的分工

| 步骤 | 仓库 | 入口 |
|------|------|------|
| 入库、标注、打 tag、在 App 里看图 | `data_management` | FiftyOne App，以及 `scripts/import_*.py`、`scripts/update_*.py` |
| 导出框级分类 CSV | `data_management` | `scripts/export_box_classes_to_csv.py` |
| 训练、验证、测试、预测 | 本仓库 | `scripts/train.py` |
| 把测试预测写回 FiftyOne | `data_management` | `scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py` |

本仓库不连 FiftyOne，也不改库。CSV 里的 `path_img` 指向原图，路径相对该 CSV 所在目录。`sample_id` 和 `detection_id` 留给写回时对上同一个框。

导出和写回前先启动 FiftyOne 数据库，并设置：

```bash
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
```

启动方式见 [data_management README](../../../../data_management/README.md) 的「启动fiftyone」。

## 睁眼分类示例

下面以睁眼任务为例。数据集是 `BBM08S_head`，训练 tag 是 `train_v302`，测试 tag 是 `test_v302`。换任务时改数据集名、tag、`--classes` 和 YAML 路径。

命令中的 `PROJECT_ROOT` 指项目 `2026_09_baby_monitor_08S` 的根目录，执行前请在 shell 中设置该变量，并将 `/path/to/dataset` 换成实际数据目录。

整条链路是：

```text
FiftyOne 标注
  → export_box_classes_to_csv.py 写出 train / test CSV
  → train.py fit 训练
  → train.py test 写出扩表和评估图
  → update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py 写回 FiftyOne
```

`ImageClassifierDataModule` 不下载数据，也不生成 CSV。训练前先把表准备好，并把 YAML 里的 `train_csv_paths`、`val_csv_paths`、`test_csv_paths` 指到这些文件。

### 1. 从 FiftyOne 导出 CSV

在 `data_management` 里执行。一次命令写一个划分：`<sample-tags 用 _ 拼接>.csv` 和同名 `.json`。已有同名文件时不覆盖。库本身不改。

`--sample-tags` 取并集：样本带有其中任一 tag 即入选。`--classes` 的顺序就是 `class_id`，从 0 起。带 `-` 的名字按第一个 `-` 切开：左边是框的 `detection.label`，右边必须出现在该框的 tags 里。`head-eye_open_0` 只导出类别为 `head` 且带 tag `eye_open_0` 的框。没有该 tag 的框不写行。一个框同时带有多个被点名的 tag 时也不写行。没有匹配框的图不写行。

表头：

```text
sample_id,detection_id,path_img,class_name,class_id,cx,cy,w,h,img_w,img_h
```

`path_img` 相对 `--out-dir`，指向原图。`cx,cy,w,h` 是相对宽高归一化的 YOLO 框。没有 `sample_id` 或 `detection_id` 的框会让导出停下。先 `--dry-run` 看统计，确认后再去掉该参数写文件。

```bash
cd "$PROJECT_ROOT/src/data_management"

uv run python scripts/export_box_classes_to_csv.py \
  --dataset BBM08S_head \
  --out-dir /path/to/dataset/eye/v302_eye_cls \
  --sample-tags train_v302 \
  --classes head-eye_open_0,head-eye_open_2 \
  --dry-run

uv run python scripts/export_box_classes_to_csv.py \
  --dataset BBM08S_head \
  --out-dir /path/to/dataset/eye/v302_eye_cls \
  --sample-tags train_v302 \
  --classes head-eye_open_0,head-eye_open_2

uv run python scripts/export_box_classes_to_csv.py \
  --dataset BBM08S_head \
  --out-dir /path/to/dataset/eye/v302_eye_cls \
  --sample-tags test_v302 \
  --classes head-eye_open_0,head-eye_open_2
```

训练集和测试集用同一份 `--classes`，顺序也相同。上面只导出睁眼 `0` 和闭眼 `2`，`class_id` 分别是 `0` 和 `1`，与当前睁眼实验的两类输出对齐。若还要保留半睁眼，把 `--classes` 写成三类，并同步改 YAML 的分类头维数和 `class_groups`。

导出后的目录：

```text
/path/to/dataset/eye/v302_eye_cls/
├── train_v302.csv
├── train_v302.json
├── test_v302.csv
└── test_v302.json
```

把实验 YAML 的 CSV 路径改成这些文件。当前睁眼配置示例：

```yaml
train_csv_paths: [/path/to/dataset/eye/v302_eye_cls/train_v302.csv]
val_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
test_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
predict_csv_paths: [/path/to/dataset/eye/v302_eye_cls/test_v302.csv]
```

列和裁剪参数见 [datasets/box_crop.md](../datasets/box_crop.md)。

### 2. 训练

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

### 3. 测试

`test` 用带真值的测试表跑一次完整评估。配置用该次训练写出的 `config.yaml`，权重用选定的 checkpoint。测试会新建一个 logger version，产物写到这次 `test` 的日志目录。

```bash
uv run python scripts/train.py test \
  --config logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/config.yaml \
  --ckpt_path logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_0/checkpoints/last.ckpt
```

`SaveImageClassifierTestEvaluationCallback` 在 `save_dir` 为 `null` 时写入本次 `trainer.log_dir`。一次测试会留下：

| 产物 | 内容 |
|------|------|
| `confusion_matrix.png` | 混淆矩阵 |
| `per_class_metrics.csv` | 逐类精确率、召回率、F1 |
| `test_metric_summary.csv` | 准确率和宏平均指标 |
| `test_results.csv` | 逐框真值、预测和置信度 |
| `test/` | 样本图。默认只保存错分样本，按 `真值__预测` 分目录 |
| `test_v302.csv` | 原测试表的副本，追加 `pred_class_id`、`pred_class_name`、`pred_confidence` |

写回 FiftyOne 用的是最后这份扩表，路径形如：

```text
logs/<实验名>/version_N/test_v302.csv
```

扩表按原测试 CSV 的文件名复制。原表不改。没跑到的框这三列留空。原测试表必须带 `detection_id`，否则回调会跳过扩表，后面无法写回。`min_side_px`、`class_groups` 筛掉的框仍留在扩表里，预测列为空。

`predict` 用于没有真值的表：只写预测图和扩表，不算准确性。写回脚本要读 `class_name`，所以写回 FiftyOne 走 `test` 扩表。

### 4. 把预测写回 FiftyOne

回到 `data_management`。`--csv` 指向第 3 步写出的扩表。`--classes` 必须和导出测试表时完全一致，包括顺序。先 `--dry-run`，看匹配数和问题行，再去掉该参数写库。

```bash
cd "$PROJECT_ROOT/src/data_management"

uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \
  --dataset BBM08S_head \
  --csv "$PROJECT_ROOT/src/deep_learning/src/train"/logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2_v002/version_1/test_v302.csv \
  --classes head-eye_open_0,head-eye_open_2 \
  --sample-tag eye_v302_pred \
  --dry-run
```

确认后去掉 `--dry-run`。脚本按 `sample_id` 和 `detection_id` 对框，再用 `cx,cy,w,h` 核对位置。对上的框写入预测 tag，不改 `detection.label`。

| 情况 | 写回结果 |
|------|----------|
| 有预测 | 只保留本次 `--classes` 对应的一个 `pred_*`。`head-eye_open_2` 写成 `pred_eye_open_2` |
| 预测名和原表 `class_name` 不同 | 再打上 `eval_err_class` |
| 预测列为空 | 清掉这一组 `pred_*` 和 `eval_err_class`，打上 `pred_skip` |
| 框对不上、缺 id、类别对不上 | 不改这个框，问题行写到 `data_management/tmp/update_detection_pred_and_eval_tags_from_box_class_prediction_csv_<数据集>.csv` |

`--sample-tag` 会加到 CSV 里每一张已经在库中的样本上，方便在 FiftyOne 里定位这批图。已经有的 tag 不重复加。属性回写留下的 `err_attr_*` 和已有的 `eval_err` 保持原样。

写回之后，在 App 里用 `eval_err_class` 看错分框，改完标注后可以再导出下一版 CSV。

### 类别必须对齐

写回会同时核对原表和预测：

- 原表 `class_name` 必须出现在 `--classes` 里，`class_id` 必须等于该名字的序号
- `pred_class_name` 必须出现在 `--classes` 里，`pred_class_id` 必须等于该名字的序号

因此导出、训练、写回要用同一份类别列表。模型输出的 `pred_class_id` 就是训练 id。`class_groups` 若丢掉、合并或重编号类别，训练名会变成 `head-eye_open_0+head-eye_open_1` 这种拼接，或训练 id 与导出 `class_id` 错位，写回会把这些行记成问题行。要走通写回时，导出阶段就只保留训练用的类，并按训练 id 从 0 起排列；YAML 里让这些 id 保持原样。

当前仓库里的睁眼 YAML 仍指向旧表，并且用 `class_groups` 把原始 id `2` 映成训练 id `1`。按上面的流程重导两类表之后，把 CSV 路径改到新表，并让训练 id 与导出 `class_id` 一致，再训练、测试、写回。
