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

## 流程概览

可运行的任务示例见[睁眼分类实验](../configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open.md)。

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

列和裁剪参数见 [datasets/box_crop.md](../datasets/box_crop.md)。

### 2. 训练

在训练目录运行 `uv run python scripts/train.py fit --config <实验 YAML>`。用实验配置指定验证指标、早停和 checkpoint。续训参数见[统一 CLI](cli.md)。

### 3. 测试

`test` 用带真值的测试表跑一次完整评估。配置用该次训练写出的 `config.yaml`，权重用选定的 checkpoint。

`SaveImageClassifierTestEvaluationCallback` 优先使用显式 `save_dir`。为 `null` 时，每次测试在本地 checkpoint 对应的 `evaluations/<权重文件名去掉后缀>/` 下创建独立目录，并记录 checkpoint 路径、指纹和测试 CSV。没有本地 checkpoint 时回退到 `trainer.log_dir`。一次测试会留下：

| 产物 | 内容 |
|------|------|
| `confusion_matrix.png` | 混淆矩阵 |
| `per_class_metrics.csv` | 逐类精确率、召回率、F1 |
| `test_metric_summary.csv` | 准确率和宏平均指标 |
| `test_results.csv` | 逐框真值、预测和置信度 |
| `test/` | 样本图。默认只保存错分样本，按 `真值__预测` 分目录 |
| `<测试表文件名>.csv` | 原测试表的副本，追加 `pred_class_id`、`pred_class_name`、`pred_confidence` |

写回 FiftyOne 用的是最后这份扩表，路径形如：

```text
logs/<实验名>/version_N/evaluations/last/run_<时间和随机后缀>/<测试表文件名>.csv
```

扩表按原测试 CSV 的文件名复制。原表不改。没跑到的框这三列留空。原测试表必须带 `detection_id`，否则回调会跳过扩表，后面无法写回。`min_side_px`、`class_groups` 筛掉的框仍留在扩表里，预测列为空。

`predict` 用于没有真值的表：只写预测图和扩表，不算准确性。写回脚本要读 `class_name`，所以写回 FiftyOne 走 `test` 扩表。

### 4. 把预测写回 FiftyOne

回到 `data_management`。`--csv` 指向第 3 步写出的扩表。`--classes` 必须和导出测试表时完全一致，包括顺序。先 `--dry-run`，看匹配数和问题行，再去掉该参数写库。

写回命令使用 `uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py --dataset <数据集名> --csv <扩表路径> --classes <类别列表> --dry-run`。

确认后去掉 `--dry-run`。脚本按 `sample_id` 和 `detection_id` 对框，再用 `cx,cy,w,h` 核对位置。对上的框写入预测 tag，不改 `detection.label`。

| 情况 | 写回结果 |
|------|----------|
| 有预测 | 只保留本次 `--classes` 对应的一个 `pred_*` |
| 预测名和原表 `class_name` 不同 | 再打上 `eval_err_class` |
| 预测列为空 | 清掉这一组 `pred_*` 和 `eval_err_class`，打上 `pred_skip` |
| 框对不上、缺 id、类别对不上 | 不改这个框，问题行写到 `data_management/tmp/update_detection_pred_and_eval_tags_from_box_class_prediction_csv_<数据集>.csv` |

`--sample-tag` 会加到 CSV 里每一张已经在库中的样本上，方便在 FiftyOne 里定位这批图。已经有的 tag 不重复加。属性回写留下的 `err_attr_*` 和已有的 `eval_err` 保持原样。

写回之后，在 App 里用 `eval_err_class` 看错分框，改完标注后可以再导出下一版 CSV。

### 类别必须对齐

写回会同时核对原表和预测：

- 原表 `class_name` 必须出现在 `--classes` 里，`class_id` 必须等于该名字的序号
- `pred_class_name` 必须出现在 `--classes` 里，`pred_class_id` 必须等于该名字的序号

因此导出、训练、写回要用同一份类别列表。模型输出的 `pred_class_id` 就是训练 id。`class_groups` 若丢掉、合并或重编号类别，训练类别名称可能被拼接，训练 id 也可能与导出 `class_id` 错位，写回会把这些行记成问题行。要走通写回时，导出阶段就只保留训练用的类，并按训练 id 从 0 起排列；YAML 里让这些 id 保持原样。
