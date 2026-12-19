# FairFace

FairFace 是带年龄档、性别、种族标注的人脸数据集，种族按 7 类尽量均衡。这次下的是对齐裁剪图，padding=0.25，也就是官方主实验用的那一套，不是 padding=1.25。论文是 WACV 2021 的 *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*。许可是 CC BY 4.0。官方页：[https://github.com/joojs/fairface](https://github.com/joojs/fairface)。

年龄是档，不是整数岁。没有眼镜、帽子、睁眼这类细属性。DataModule 还没接。

## 下载

在 `(kaggle)` 环境里用 Kaggle CLI。数据集页：[https://www.kaggle.com/datasets/ghaidaalatoum/fairface](https://www.kaggle.com/datasets/ghaidaalatoum/fairface)。这份镜像带官方标签 CSV，图像是 padding=0.25。页面若要求先接受条款，打开该页同意后再下。

```bash
mkdir -p datasets/FairFace/fairface
kaggle datasets download ghaidaalatoum/fairface \
  -p datasets/FairFace/fairface \
  --unzip
```

`--unzip` 会在下完后解开，并删掉 zip。Kaggle 这次给出的包大约 550M。解开后顶层是 `fairface/`，里面是两个 CSV 和 `train/`、`val/`。

官方标签也可以单独从 [alexstvn/fairface-labels](https://www.kaggle.com/datasets/alexstvn/fairface-labels) 下，文件同样是 `fairface_label_train.csv`、`fairface_label_val.csv`。图像已经在时不必再下一遍。

不要用把年龄改成整数的二次加工标签，例如 `jahidul99/human-face-ds` 里的 `face-label-train.csv`。官方年龄是 `0-2`、`3-9` 这种档。

## 核对

解开后按下面核对。训练 86744 张，验证 10954 张，合计 108501 张。标签行数含表头，所以分别是 86745 和 10955。

```bash
ls datasets/FairFace/fairface/fairface
head -n 3 datasets/FairFace/fairface/fairface/fairface_label_train.csv
echo "train:" $(ls datasets/FairFace/fairface/fairface/train | wc -l)
echo "val:" $(ls datasets/FairFace/fairface/fairface/val | wc -l)
wc -l datasets/FairFace/fairface/fairface/fairface_label_train.csv \
      datasets/FairFace/fairface/fairface/fairface_label_val.csv
```

标签表头应是：

```text
file,age,gender,race,service_test
train/1.jpg,50-59,Male,East Asian,True
```

`file` 相对 `fairface/`，训练图是 `train/1.jpg`，验证图是 `val/1.jpg`。

## 目录

```text
datasets/FairFace/
├── README.md
└── fairface/
    └── fairface/
        ├── fairface_label_train.csv
        ├── fairface_label_val.csv
        ├── train/
        │   └── 1.jpg
        └── val/
            └── 1.jpg
```

`datasets/FairFace/` 留在项目里，放这份 README。图像、压缩包和 CSV 不进 Git。

## 软链接

数据在别的磁盘时，把整个数据目录链成 `fairface`。`datasets/FairFace` 本身不要换成软链接。

```bash
ln -s /data/fairface datasets/FairFace/fairface
```

`/data/fairface` 里面就是解开后的 `fairface/`，或者再上一层、里面直接是两个 CSV 和 `train/`、`val/`。若链过去后多了一层或少了一层，按实际路径改上面的核对命令。

## 标签

| 字段 | 含义 |
|---|---|
| `file` | 相对路径，`train/1.jpg` 或 `val/….jpg` |
| `age` | 年龄档：`0-2`、`3-9`、`10-19`、`20-29`、`30-39`、`40-49`、`50-59`、`60-69`、`more than 70` |
| `gender` | `Male` 或 `Female` |
| `race` | `White`、`Black`、`Indian`、`East Asian`、`Southeast Asian`、`Middle Eastern`、`Latino_Hispanic` |
| `service_test` | 官方划分里的标记。`True` 的子集在种族、性别、年龄上更均衡 |

官方训练集年龄档大约是：`0-2` 一千八百张，`3-9` 一万张出头，`10-19` 一万张出头。`0-2` 可对现在的 `age_0`，`3-9` 和大部分 `10-19` 可对 `age_1`。`10-19` 里含 18、19 岁，接到现有年龄档前要单独处理。`3-9` 跨了 `age_0` 和 `age_1` 的边界。

图像由 dlib 检测后按 padding=0.25 裁切对齐。最小脸大约 50×50。官方没有测试集，只有训练和验证。
