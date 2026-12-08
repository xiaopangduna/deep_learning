# LFWA

DataModule 还没接。下载有两条途径，先走第一条。LFWA存在大量标注错误，已fiftyone验证，标签基本错误，不可用。

## 首要途径：下载整个文件夹

打开 [LFWA+ 网盘目录](https://drive.google.com/drive/folders/0B7EVK8r0v71pQ3NzdzRhVUhSams?resourcekey=0-Kpdd6Vctf-AdJYfS55VULA)，下载整个文件夹，不要逐个点文件。入口也列在 [CelebA 页面](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) 底部的 LFWA+。带 `resourcekey` 才能打开。

浏览器得到 `LFWA+-<时间>Z-<卷数>-<序号>.zip`。这次只有一卷，当前这份是 `datasets/LFWA/lfw/LFWA+-20261125T093552Z-1-001.zip`，185 MB。时间每次下载都会变。放到 `datasets/LFWA/lfw/` 后解开：

```bash
unzip ~/Downloads/LFWA+-*.zip -d /tmp/lfwa-plus
mv /tmp/lfwa-plus/LFWA+/*.mat datasets/LFWA/lfw/
```

解压后是 `LFWA+/` 里的三个 `.mat` 和 `lfw.zip`。三个 `.mat` 移到 `datasets/LFWA/lfw/` 即可。仓库里已经有这三个文件，字节数一致时不必覆盖。图像已经解开时不必再动 `lfw.zip`。还没有图像时，再把它解到同一层，里面的 `lfw/` 会落到 `datasets/LFWA/lfw/lfw/`：

```bash
unzip /tmp/lfwa-plus/LFWA+/lfw.zip -d datasets/LFWA/lfw
```

2026-11-25 打开这份 zip，四个成员都在 `LFWA+/` 下：

| 成员 | 大小 | 内容 |
|---|---|---|
| `lfw.zip` | 191778528 字节 | 13233 张 JPEG，5749 个身份，`lfw/<身份>/<身份>_0001.jpg` |
| `lfw_att_40.mat` | 6171224 字节 | MATLAB 7.3，2014-09-25。40 个二值属性 |
| `lfw_att_73.mat` | 6310861 字节 | MATLAB 7.3，2014-09-15。73 个属性 |
| `indices_train_test.mat` | 65227 字节 | MATLAB 7.3，2014-09-15。训练/测试划分 |

三个 `.mat` 的位置：

```text
datasets/LFWA/lfw/lfw_att_40.mat
datasets/LFWA/lfw/lfw_att_73.mat
datasets/LFWA/lfw/indices_train_test.mat
```

## 次要途径：只下载图像

整包下不下来时，只下图像，再把三个 `.mat` 放到 `datasets/LFWA/lfw/`。这三个文件已经在仓库里，从仓库拷过去即可；若是从别处下到的，移到同一位置。

图像只有这一条链接，得到 `lfw.tgz`，180566744 字节，SHA256 `055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0`。13233 张 JPEG，5749 个身份。包内没有属性。`lfw.zip` 和这份 `lfw.tgz` 是同一批图：路径一一对应，字节数和 SHA256 都相同。

```text
https://drive.usercontent.google.com/download?id=1JIgAXYqXrH-RbUvcsB3B6LXctLU9ijBA&export=download&confirm=t
```

```bash
curl -L -o datasets/LFWA/lfw/lfw.tgz \
  "https://drive.usercontent.google.com/download?id=1JIgAXYqXrH-RbUvcsB3B6LXctLU9ijBA&export=download&confirm=t"
```

三个 `.mat` 的目标路径：

```text
datasets/LFWA/lfw/lfw_att_40.mat
datasets/LFWA/lfw/lfw_att_73.mat
datasets/LFWA/lfw/indices_train_test.mat
```

## 目录

```text
datasets/LFWA/
├── README.md
├── lfwa_attr_to_csv.py
└── lfw/
    ├── LFWA+-20261125T093552Z-1-001.zip
    ├── lfw.tgz
    ├── lfw_att_40.mat
    ├── lfw_att_73.mat
    ├── indices_train_test.mat
    ├── train_40.csv
    ├── val_40.csv
    ├── test_40.csv
    ├── train_73.csv
    ├── val_73.csv
    ├── test_73.csv
    └── lfw/
        └── George_HW_Bush/George_HW_Bush_0001.jpg
```

`datasets/LFWA/` 留在项目里，放这份 README 和脚本。三个 `.mat` 进 Git。图像、压缩包和 CSV 不进 Git。

## 软链接

不要把 `datasets/LFWA/lfw` 换成软链接，否则会盖住已跟踪的三个 `.mat`。图像若在别的磁盘，链里面的图像目录：

```bash
ln -s /data/lfw/lfw datasets/LFWA/lfw/lfw
```

## 标签

训练用 `lfw_att_40.mat` 的 40 个属性。取值已经是 `0` / `1`，名字与 CelebA 的 40 个属性相同。下面两张表按眼、鼻、口、耳、头发、其他归类，只供对照。40 属性的 CSV 列顺序仍是 `lfw_att_40.mat` 里 `AttrName` 的原顺序，从 `5_o_Clock_Shadow` 到 `Young`。`lfw_att_73.mat` 是另一套 73 个属性，名字带空格，取值也是 `0` / `1`，单独成表，不和这 40 列写进同一个 CSV。73 属性的 CSV 列顺序仍是该 `.mat` 里 `AttrName` 的原顺序，从 `Male` 到 `Wearing Necklace`。`indices_train_test.mat` 是训练/测试划分。CSV 列名是 `attr_` 加英文原名，名字里的空白换成下划线。

### `lfw_att_40.mat` 的 40 个属性

| 五官 | 名称 | 中文 |
|---|---|---|
| 眼 | `Arched_Eyebrows` | 拱形眉 |
| 眼 | `Bags_Under_Eyes` | 眼袋 |
| 眼 | `Bushy_Eyebrows` | 浓眉 |
| 眼 | `Eyeglasses` | 戴眼镜 |
| 眼 | `Narrow_Eyes` | 细长眼 |
| 鼻 | `Big_Nose` | 大鼻子 |
| 鼻 | `Pointy_Nose` | 尖鼻 |
| 口 | `5_o_Clock_Shadow` | 胡茬 |
| 口 | `Big_Lips` | 厚嘴唇 |
| 口 | `Goatee` | 山羊胡 |
| 口 | `Mouth_Slightly_Open` | 嘴微张 |
| 口 | `Mustache` | 八字胡 |
| 口 | `No_Beard` | 无胡须 |
| 口 | `Smiling` | 微笑 |
| 口 | `Wearing_Lipstick` | 涂口红 |
| 耳 | `Wearing_Earrings` | 戴耳环 |
| 头发 | `Bald` | 秃顶 |
| 头发 | `Bangs` | 刘海 |
| 头发 | `Black_Hair` | 黑发 |
| 头发 | `Blond_Hair` | 金发 |
| 头发 | `Brown_Hair` | 棕发 |
| 头发 | `Gray_Hair` | 灰发 |
| 头发 | `Receding_Hairline` | 发际线后移 |
| 头发 | `Sideburns` | 鬓角 |
| 头发 | `Straight_Hair` | 直发 |
| 头发 | `Wavy_Hair` | 波浪发 |
| 其他 | `Attractive` | 有吸引力 |
| 其他 | `Blurry` | 模糊 |
| 其他 | `Chubby` | 圆胖 |
| 其他 | `Double_Chin` | 双下巴 |
| 其他 | `Heavy_Makeup` | 浓妆 |
| 其他 | `High_Cheekbones` | 高颧骨 |
| 其他 | `Male` | 男性 |
| 其他 | `Oval_Face` | 鹅蛋脸 |
| 其他 | `Pale_Skin` | 肤色苍白 |
| 其他 | `Rosy_Cheeks` | 脸颊红润 |
| 其他 | `Wearing_Hat` | 戴帽子 |
| 其他 | `Wearing_Necklace` | 戴项链 |
| 其他 | `Wearing_Necktie` | 戴领带 |
| 其他 | `Young` | 年轻 |

### `lfw_att_73.mat` 的 73 个属性

| 五官 | 名称 | 中文 |
|---|---|---|
| 眼 | `Arched Eyebrows` | 拱形眉 |
| 眼 | `Bags Under Eyes` | 眼袋 |
| 眼 | `Brown Eyes` | 棕色眼睛 |
| 眼 | `Bushy Eyebrows` | 浓眉 |
| 眼 | `Eyeglasses` | 戴眼镜 |
| 眼 | `Eyes Open` | 睁眼 |
| 眼 | `Frowning` | 皱眉 |
| 眼 | `Narrow Eyes` | 细长眼 |
| 眼 | `No Eyewear` | 不戴眼镜 |
| 眼 | `Sunglasses` | 戴墨镜 |
| 鼻 | `Big Nose` | 大鼻子 |
| 鼻 | `Pointy Nose` | 尖鼻 |
| 鼻 | `Strong Nose-Mouth Lines` | 鼻唇沟明显 |
| 口 | `5 o Clock Shadow` | 胡茬 |
| 口 | `Big Lips` | 厚嘴唇 |
| 口 | `Goatee` | 山羊胡 |
| 口 | `Mouth Closed` | 闭嘴 |
| 口 | `Mouth Slightly Open` | 嘴微张 |
| 口 | `Mouth Wide Open` | 嘴大张 |
| 口 | `Mustache` | 八字胡 |
| 口 | `No Beard` | 无胡须 |
| 口 | `Smiling` | 微笑 |
| 口 | `Teeth Not Visible` | 看不见牙齿 |
| 口 | `Wearing Lipstick` | 涂口红 |
| 耳 | `Wearing Earrings` | 戴耳环 |
| 头发 | `Bald` | 秃顶 |
| 头发 | `Bangs` | 刘海 |
| 头发 | `Black Hair` | 黑发 |
| 头发 | `Blond Hair` | 金发 |
| 头发 | `Brown Hair` | 棕发 |
| 头发 | `Curly Hair` | 卷发 |
| 头发 | `Fully Visible Forehead` | 额头完全可见 |
| 头发 | `Gray Hair` | 灰发 |
| 头发 | `Obstructed Forehead` | 额头被挡住 |
| 头发 | `Partially Visible Forehead` | 额头部分可见 |
| 头发 | `Receding Hairline` | 发际线后移 |
| 头发 | `Sideburns` | 鬓角 |
| 头发 | `Straight Hair` | 直发 |
| 头发 | `Wavy Hair` | 波浪发 |
| 其他 | `Asian` | 亚洲人 |
| 其他 | `Attractive Man` | 有吸引力的男性 |
| 其他 | `Attractive Woman` | 有吸引力的女性 |
| 其他 | `Baby` | 婴儿 |
| 其他 | `Black` | 黑人 |
| 其他 | `Blurry` | 模糊 |
| 其他 | `Child` | 儿童 |
| 其他 | `Chubby` | 圆胖 |
| 其他 | `Color Photo` | 彩色照片 |
| 其他 | `Double Chin` | 双下巴 |
| 其他 | `Flash` | 闪光灯 |
| 其他 | `Flushed Face` | 脸发红 |
| 其他 | `Harsh Lighting` | 硬光 |
| 其他 | `Heavy Makeup` | 浓妆 |
| 其他 | `High Cheekbones` | 高颧骨 |
| 其他 | `Indian` | 印度人 |
| 其他 | `Male` | 男性 |
| 其他 | `Middle Aged` | 中年 |
| 其他 | `Outdoor` | 户外 |
| 其他 | `Oval Face` | 鹅蛋脸 |
| 其他 | `Pale Skin` | 肤色苍白 |
| 其他 | `Posed Photo` | 摆拍 |
| 其他 | `Rosy Cheeks` | 脸颊红润 |
| 其他 | `Round Face` | 圆脸 |
| 其他 | `Round Jaw` | 圆下颌 |
| 其他 | `Senior` | 老年 |
| 其他 | `Shiny Skin` | 皮肤有光泽 |
| 其他 | `Soft Lighting` | 柔光 |
| 其他 | `Square Face` | 方脸 |
| 其他 | `Wearing Hat` | 戴帽子 |
| 其他 | `Wearing Necklace` | 戴项链 |
| 其他 | `Wearing Necktie` | 戴领带 |
| 其他 | `White` | 白人 |
| 其他 | `Youth` | 青年 |

40 个属性和 73 个属性各写一套 CSV。两套表里有 38 个名字加上 `attr_` 前缀后会变成同一列名，例如 `attr_Male`。放进同一个文件就分不清这列来自哪一套标签。图像、框和训练/验证/测试划分是同一套，实验要换标签时改 YAML 指向的文件名。

```bash
uv run --with h5py python datasets/LFWA/lfwa_attr_to_csv.py
uv run --with h5py python datasets/LFWA/lfwa_attr_to_csv.py --overwrite
```

脚本读 `datasets/LFWA/lfw/` 里的三个 `.mat`，再读每张 JPEG 的宽高。六个 CSV 都已存在时跳过写入，但仍检查 `.mat`。`--overwrite` 在 `.mat` 换过之后重写。

划分用 `indices_train_test.mat` 的图像下标，下标从 1 开始。测试集 6880 张、2989 人，原样写入 `test_40.csv` 和 `test_73.csv`。训练下标里的身份按名字排序，用 `RandomState(0)` 打乱，按这个顺序往验证集加人，加到图像数达到 626 为止。最后加入的那个人会把张数推过 626。这次的结果是训练 5618 张、2457 人，验证 645 张、275 人。同一个人只出现在一个文件里。`.mat` 里没有图的身份编号不写进行。没有属性的 90 张图也不写进行。

```text
path_img,class_name,class_id,cx,cy,w,h,img_w,img_h,attr_5_o_Clock_Shadow,...,attr_Young
lfw/Aaron_Eckhart/Aaron_Eckhart_0001.jpg,head,0,0.5,0.5,1,1,250,250,0,...,1
```

`path_img` 相对 `datasets/LFWA/lfw/`。这些图已经是脸，框是整张图。每一行的 `class_name` 是 `head`，`class_id` 是 `0`。`img_w`、`img_h` 来自 JPEG。属性列是 `attr_` 加属性名，名字里的空白换成下划线，顺序与 `.mat` 的 `AttrName` 一致。73 属性的表用同一套类别、框和路径，列名是 `attr_Male`、`attr_Eyes_Open` 这一类。要少训几个属性，在实验 YAML 的 `attribute_columns` 里点名，不用改 CSV。
