# 数据集

数据加载走 CSV，路径相对 **CSV 所在目录** 解析，并与 YAML 里的 `key_map` 对齐。下载、解压布局和 `prepare_data` 写表的位置写在 `datasets/` 各目录的 `README.md`，总索引是 [datasets/README.md](../datasets/README.md)。布局以对应类的 docstring 为准。

| 数据 | 类 | 说明 |
|------|----|------|
| ImageNette | `ImageNetteDataModule` | [datasets/IMAGENETTE/README.md](../datasets/IMAGENETTE/README.md) |
| ImageNet | `ImageNetDataModule` | [datasets/IMAGENET/README.md](../datasets/IMAGENET/README.md) |
| COCO8 | `COCO8DataModule` | [datasets/COCO8/README.md](../datasets/COCO8/README.md) |
| COCO 2017 | `COCODataModule` | [datasets/COCO/README.md](../datasets/COCO/README.md) |
| 框级分类 | `ImageClassifierDataModule` | [datasets/box_crop.md](../datasets/box_crop.md) |

### 图像分类

整图分类的训练 / 验证 / 测试 CSV 需要：

```text
path_img,class_name,class_id
```

预测 CSV 只需：

```text
path_img
```

训练哪些 id 由 `data.init_args.class_groups` 决定（`{训练 id: [原始 class_id, ...]}`）。不写则 CSV 里出现的 `class_id` 全部训练。绘图用的名称由数据集按筛选结果生成；某个 id 没有名字时，图上写这个 id。检测任务的类别名在 `map_class_id_to_class_name.csv`，由 COCO / COCO8 的 `prepare_data` 写出，YAML 把该路径传给 `map_class_id_to_class_name`。

ImageNette、ImageNet 的 CSV 由对应 DataModule 的 `prepare_data` 写出，也可以用 `datasets/` 下的脚本单独生成，见各目录 README。

分类数据集默认把筛完的正样本表写到 `cache/image_classifier/`。CSV 内容和建表参数不变时，下次启动直接装表，跳过读 CSV、读图像文件头、改类别和筛框。背景行不进 cache。改 CSV、`key_map`、`class_groups` 或 `min_side_px` 会自动重建。只替换图像、CSV 不变时，删掉该目录后再训练。关闭 cache 时在 DataModule 里设 `cache_labels: false`。

### 目标检测

训练 / 验证 / 测试 CSV 需要图像路径和 YOLO txt 标签路径：

```text
path_img,path_label_detect_yolo
```

预测 CSV 只需 `path_img`。标签为 YOLO 检测格式（每行 `class_id cx cy w h`，相对宽高归一化）。

COCO8 / COCO 2017 的检测 CSV 由对应 DataModule 生成。自有检测数据在 `data_management` 用 `scripts/export_yolo.py` 导出 YOLO 目录（`images/<split>`、`labels/<split>`），训练用的配对表不在本仓库生成。

### 框级分类

自有框级分类表由 `data_management` 的 `scripts/export_box_classes_to_csv.py` 写出，导出规则见 [框级分类全流程](box-classification.md)。`ImageClassifierDataModule` 按行读原图，再用 `cx,cy,w,h` 裁框。`box_scale` 控制外扩，`min_side_px` 丢掉短边过小的框。

带标签的表至少要有：

```text
path_img,class_name,class_id,cx,cy,w,h,img_w,img_h
```

要在测试后写回 FiftyOne 时，表里还要有 `sample_id` 和 `detection_id`。`scripts/yolo_dir_to_box_crop_csv.py` 仍可把已有 YOLO 目录展开成裁剪表。这条路写出的表没有框 id，测试后按框写回要用 FiftyOne 导出的表。
