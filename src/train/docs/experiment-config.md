# 实验配置

`configs/experiments/` 下一份 YAML 就是一次实验，通常包含 `trainer`、`data`、`model`（StructureNet + optimizer / loss / exporter / pruner）。分类实验在 `configs/experiments/image_classifiter/`。

| 配置 | 任务 | 数据 |
|------|------|------|
| `image_classifiter/image_classifiter_IMAGE_NETTE.yaml` | 整图分类 | ImageNette（MobileNetV3） |
| `image_classifiter/image_classifiter_IMAGE_NETTE_mobilenet_v2.yaml` | 整图分类 | ImageNette（MobileNetV2） |
| `image_classifiter/image_classifiter_IMAGE_NET.yaml` | 整图分类 | ImageNet |
| [image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml](../configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2.yaml) | 框级分类 | [睁眼分类实验](../configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open.md) |
| [image_classifiter_from_detect_box_head_eye_open_mobilenet_v3_small_v002.yaml](../configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v3_small_v002.yaml) | 框级分类 | [睁眼分类实验](../configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open.md) |
| `object_detect_COCO8.yaml` | 检测 | COCO8（YOLOv8n） |
| `object_detect_COCO.yaml` | 检测 | COCO 2017（YOLOv8n） |

各数据集的下载、目录和 CSV 位置见 [数据集](datasets.md)。
