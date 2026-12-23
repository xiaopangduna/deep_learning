# datasets

图片、压缩包和 CSV 不进 Git。LFWA 的三个属性 `.mat` 是例外。每份数据的下载和目录写在该目录的 `README.md` 里，并与 `src/lovely_deep_learning/data_module` 里的类对齐。

| 目录 | 类 | 说明 |
|------|----|------|
| `IMAGENETTE/` | `ImageNetteDataModule` | [README.md](IMAGENETTE/README.md) |
| `IMAGENET/` | `ImageNetDataModule` | [README.md](IMAGENET/README.md) |
| `COCO8/` | `COCO8DataModule` | [README.md](COCO8/README.md) |
| `COCO/` | `COCODataModule` | [README.md](COCO/README.md) |
| `head_eye_open/`、`head_age/`、`COCO_class/`，或仓库外的绝对路径 | `ImageClassifierDataModule` | [box_crop.md](box_crop.md) |
| `LFWA/` | 尚未接 DataModule | 先下网盘整包。下不了时只下图像，三个 `.mat` 放到 `lfw/`。见 [README.md](LFWA/README.md) |
| `CelebA/` | `AttributeFromDetectBoxDataModule` | 40 个属性。`celeba_attr_to_csv.py` 写 CSV，实验见 `configs/experiments/face_attr_CelebA_40_mobilenet_v2.yaml`。[README.md](CelebA/README.md) |
| `RAPV2/` | `AttributeFromDetectBoxDataModule` | 84928 张行人，98 个属性。`rapv2_attr_to_csv.py` 写 CSV，实验见 `configs/experiments/pedestrian_attr_RAPV2_54_mobilenet_v2.yaml`。[README.md](RAPV2/README.md) |
| `UTKFace/` | 尚未接 DataModule | 官方原图。年龄、性别、种族写在文件名里。见 [README.md](UTKFace/README.md) |
| `FairFace/` | 尚未接 DataModule | 对齐裁剪脸。年龄档、性别、种族在 CSV 里。见 [README.md](FairFace/README.md) |

在 `src/train` 下首次 `fit` 时，ImageNette、COCO8 会由对应 DataModule 准备文件并写 CSV。ImageNet 把压缩包和解压结果放在 `datasets/IMAGENET/imagenet`（可以是软链接），再用 `datasets/IMAGENET/imagenet_to_csv.py` 或首次 `fit` 写 CSV。COCO 把压缩包和解压结果放在 `datasets/COCO/coco`（可以是软链接）；首次 `fit` 或 `validate` 会下载缺失的标签、train2017、val2017、test2017 并解压，再写 CSV。已经手动解压时，用 `datasets/COCO/coco_to_csv.py` 只写 CSV。框级分类要事先放好 CSV。自有标注用 `data_management` 的 `scripts/export_box_classes_to_csv.py` 导出，流程见仓库根目录 README。LFWA 先从网盘下载整个文件夹，解开后把三个 `.mat` 移到 `datasets/LFWA/lfw/`。整包下不了时只下 `lfw.tgz`，`.mat` 仍放到同一位置。三个 `.mat` 就位后，用 `datasets/LFWA/lfwa_attr_to_csv.py` 写成 40 属性和 73 属性各一套 CSV。DataModule 还没接。CelebA 先从网盘下载整个文件夹，15 个 zip 解开后放到 `datasets/CelebA/celeba/`。整包下不了时用 `datasets/CelebA/download_celeba.py` 只下对齐 JPEG 和标注。对齐 JPEG 解开后，用 `datasets/CelebA/celeba_attr_to_csv.py` 按官方划分写成 `train.csv`、`val.csv`、`test.csv`，再由 `AttributeFromDetectBoxDataModule` 读取。RAP v2 的图像包用 `RAP_unzip_code.txt` 里 RAP2.0 那一行解开，放到 `datasets/RAPV2/RAP_dataset/`。标注是 OpenPAR 的 `rapv2_expand.pkl`。同目录的 `RAP_annotation.zip` 是 RAP v1，41585 张，密码在同一份解压码的 RAP1.0 那一行。`datasets/RAPV2/rapv2_attr_to_csv.py` 按第 0 组划分写成 `train.csv`、`val.csv`、`test.csv`，54 个实验属性和 44 个颜色、遮挡属性在同一张表里，再由 `AttributeFromDetectBoxDataModule` 读取。UTKFace 从官网下载 In-the-wild Faces 整包，放到 `datasets/UTKFace/utkface/`，先解外层 zip，再解 `part1.tar.gz`、`part2.tar.gz`、`part3.tar.gz`。标签从文件名解析。DataModule 还没接。FairFace 在 `(kaggle)` 环境用 `kaggle datasets download ghaidaalatoum/fairface` 下到 `datasets/FairFace/fairface/` 并解开。标签是 `fairface_label_train.csv`、`fairface_label_val.csv`。DataModule 还没接。
