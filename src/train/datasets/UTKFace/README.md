# UTKFace

UTKFace 是带年龄、性别、种族标注的人脸数据集，年龄大约从 0 到 116 岁。这次下载的是官方 **In-the-wild Faces**，也就是带背景的原图，不是对齐裁剪后的 200×200 脸图。论文是 CVPR 2017 的 *Age Progression/Regression by Conditional Adversarial Autoencoder*。数据仅限非商业研究。官方页：[https://susanqq.github.io/UTKFace/](https://susanqq.github.io/UTKFace/)。

标注写在文件名里，没有单独的 CSV。官方页上的对齐裁剪图和 68 点关键点这次没有下。DataModule 还没接。

## 下载

打开 [UTKFace 官方页](https://susanqq.github.io/UTKFace/)，点 **In-the-wild Faces**。它指向 [这个网盘目录](https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G?usp=sharing)。下载整个文件夹，不要逐个点文件。目录名是 `UTKface_inthewild`，里面是三个分卷：

| 成员 | 字节 | MD5 | 修改日期 |
|---|---|---|---|
| `part1.tar.gz` | 873860912 | `4c987669d98b4385d5279056cecdd88b` | 2017-01-12 |
| `part2.tar.gz` | 458577713 | `ff9a734ffcab5ae235dc7c5e665900b8` | 2017-03-27 |
| `part3.tar.gz` | 56967299 | `9038f25ba7173fae23ea805c5f3ba1e4` | 2017-03-27 |

浏览器整包下载得到一个 zip。文件名不固定，这次是 `drive-download-20261218T141214Z-1-001.zip`，1389618435 字节。时间戳每次都会变。外层 zip 的字节数和 SHA256 不拿来核对，核对上面三个 `part*.tar.gz`。

把 zip 放到 `datasets/UTKFace/utkface/`。

## 解压

外层 zip 解开后是三个 `part*.tar.gz`，还没有散落的 jpg。再分别解开三个分卷，图像会落到 `part1/`、`part2/`、`part3/`：

```bash
mkdir -p datasets/UTKFace/utkface
unzip -n -q datasets/UTKFace/utkface/drive-download-*.zip \
  -d datasets/UTKFace/utkface
tar -xzf datasets/UTKFace/utkface/part1.tar.gz -C datasets/UTKFace/utkface
tar -xzf datasets/UTKFace/utkface/part2.tar.gz -C datasets/UTKFace/utkface
tar -xzf datasets/UTKFace/utkface/part3.tar.gz -C datasets/UTKFace/utkface
```

外层 zip 用目录里的 `drive-download-*.zip`，不要写死某一次的文件名。已经解开时，`unzip -n` 和再次 `tar` 不会覆盖已有文件。zip 和三个 `tar.gz` 留着。

2026-12-18 解开这份包，三个分卷的字节数和 MD5 与上表一致。图像文件 24108 个，其中 24106 个后缀是 `.jpg`：

| 目录 | 图像 | 说明 |
|---|---|---|
| `part1/` | 10137 | 全部是 `.jpg` 后缀 |
| `part2/` | 10719 | 全部是 `.jpg` 后缀 |
| `part3/` | 3252 | 3250 个 `.jpg`，另有 2 个后缀不完整的图像，以及一个 `.DS_Store` |

宽高不固定。这次量到的范围是宽 87 到 8198、高 69 到 8739。多数是 JPEG；`part1/` 里有 19 张实际是 PNG，只是后缀写成了 `.jpg`。

## 目录

```text
datasets/UTKFace/
├── README.md
└── utkface/
    ├── drive-download-20261218T141214Z-1-001.zip
    ├── part1.tar.gz
    ├── part2.tar.gz
    ├── part3.tar.gz
    ├── part1/
    │   └── 26_0_3_20170104214448709.jpg
    ├── part2/
    └── part3/
```

`datasets/UTKFace/` 留在项目里，放这份 README。图像和压缩包不进 Git。

## 软链接

数据在别的磁盘时，把整个数据目录链成 `utkface`。`datasets/UTKFace` 本身不要换成软链接。

```bash
ln -s /data/utkface datasets/UTKFace/utkface
```

`/data/utkface` 里面就是三个 `part*.tar.gz` 和 `part1/`、`part2/`、`part3/`。浏览器下的 zip 也可以放在这一层。

## 标签

文件名格式是 `[age]_[gender]_[race]_[date&time].jpg`。例如 `part2/100_0_0_20170112213500903.jpg`：

| 字段 | 含义 |
|---|---|
| `age` | 整数年龄。官方写 0 到 116。这次完整文件名里实际是 1 到 116 |
| `gender` | `0` 男，`1` 女 |
| `race` | `0` White，`1` Black，`2` Asian，`3` Indian，`4` Others |
| `date&time` | `yyyymmddHHMMSSFFF`，收入数据集的时间 |

完整文件名 24101 张。性别：男 12580，女 11521。种族：White 10221，Black 4557，Asian 3586，Indian 4027，Others 1710。三个分卷之间没有重名。

下面这些文件名缺字段、多空格或后缀不对，解析前要单独处理。图像本身还能打开：

| 路径 | 问题 |
|---|---|
| `part1/61_1_20170109142408075.jpg` | 缺种族 |
| `part1/61_3_20170109150557335.jpg` | 缺性别，现有字段像是种族 |
| `part2/39_1_20170116174525125.jpg` | 缺种族 |
| `part2/53__0_20170116184028385.jpg` | 性别字段是空的 |
| `part3/24_0_1_20170116220224657 .jpg` | `.jpg` 前有一个空格 |
| `part3/44_1_4_20170116235150272.pg` | 后缀是 `.pg`，内容是 JPEG |
| `part3/55_0_0_20170116232725357jpg` | 少了 `.` |
| `part3/.DS_Store` | 不是图像 |

官方说明里的年龄、性别、种族由 DEX 估计后再经人工核对。没有身份编号，也没有官方训练/验证/测试划分。
