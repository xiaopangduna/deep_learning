# 框级分类

布局以 `lovely_deep_learning.data_module.image_classifier.ImageClassifierDataModule` 为准。

## 类与配置

- 类：`lovely_deep_learning.data_module.image_classifier.ImageClassifierDataModule`
- 这个类没有 `dataset_dir`，也没有 `prepare_data` 下载或写表。训练前先准备好 CSV。

用到它的实验：

| 配置 | CSV |
|------|-----|
| `configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml` | YAML 里写的绝对路径，当前指向 `/home/huangwenhua/project/dataset/eye/v302_eye_tmp/` |
| `configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v3_small_v002.yaml` | `/home/huangwenhua/project/dataset/eye/v302_eye/` |

CSV 可以放在 `datasets/` 下，也可以写绝对路径。`path_img` 相对 **该 CSV 所在目录** 解析。

## 怎么得到数据

自有标注从 FiftyOne 导出。在 `data_management` 里跑 `scripts/export_box_classes_to_csv.py`，一次命令写一个划分。命令、表头和写回步骤见 [FiftyOne 框级分类全流程](../docs/box-classification.md)。导出表带 `sample_id` 和 `detection_id`，测试后才能按框写回。

已有 YOLO 目录时，也可以用本仓库的 `scripts/yolo_dir_to_box_crop_csv.py` 按框展开。这条路不写 `sample_id`、`detection_id`，只适合训练和本仓库内评估。数据根目录需要：

```text
<data-root>/
├── dataset.yaml          # names：id 字典或名字列表
├── images/<split>/*
├── labels/<split>/*.txt
└── <split>.csv           # 脚本写出
```

`images` 与 `labels` 下同名的子目录各写成一张 `<data-root>/<split>.csv`。只在一侧出现的划分、或同一划分里 stem 对不上，会直接报错。空标签（负样本图）不写行。图像若是符号链接，先解析到真实文件再算相对路径。

```bash
python scripts/yolo_dir_to_box_crop_csv.py \
  --data-root datasets/head_eye_open
```

划分目录叫 `train_v301` 时，产物就是 `train_v301.csv`。

## CSV

FiftyOne 导出的带标签表：

```text
sample_id,detection_id,path_img,class_name,class_id,cx,cy,w,h,img_w,img_h
```

YOLO 展开表可以没有前两列：

```text
path_img,class_name,class_id,cx,cy,w,h,img_w,img_h
images/train_v301/0001.jpg,eye_open,0,0.51,0.42,0.08,0.04,1920,1080
```

`cx cy w h` 与 YOLO txt 相同，相对宽高归一化。`img_w` / `img_h` 是原图像素尺寸。预测表可以不带 `class_name` 和 `class_id`，其余列仍要在，因为裁剪要用框。

训练哪些 id 由 YAML 的 `class_groups` 决定：`{训练 id: [原始 class_id, ...]}`。未列出的原始类丢掉。值为 `background` 的组没有 CSV 行，只在训练集上按 `background_ratio` 采样；验证、测试、预测不加背景。短边过滤用 `min_side_px`，裁剪放大用 `box_scale`，都在 Dataset 里做，脚本不筛。

## YAML

```yaml
data:
  class_path: lovely_deep_learning.data_module.image_classifier.ImageClassifierDataModule
  init_args:
    box_scale: 1.2
    min_side_px: 16
    train_csv_paths: [datasets/head_eye_open/train_v301.csv]
    val_csv_paths: [datasets/head_eye_open/test_v301.csv]
    test_csv_paths: [datasets/head_eye_open/test_v301.csv]
    predict_csv_paths: [datasets/head_eye_open/test_v301.csv]
    key_map:
      img_path: path_img
      class_name: class_name
      class_id: class_id
      cx: cx
      cy: cy
      w: w
      h: h
      img_w: img_w
      img_h: img_h
    predict_key_map:
      img_path: path_img
      cx: cx
      cy: cy
      w: w
      h: h
      img_w: img_w
      img_h: img_h
    class_groups:
      0: [0]
      1: [2]
```
