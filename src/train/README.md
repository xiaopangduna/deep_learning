# lovely-deep-learning

统一的深度学习训练项目，基于 [PyTorch Lightning CLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html)。一份实验 YAML 驱动训练、断点续训、验证、测试、预测、导出和剪枝。命令入口是 [scripts/train.py](scripts/train.py)，实验配置位于 [configs/experiments/](configs/experiments/)。

项目与 [data_management](../../../data_management/README.md) 通过 CSV 衔接。后者管理 FiftyOne 标注及预测回写，本项目负责训练和评估。

## 环境安装

Python `>=3.10,<3.14`，依赖由 uv 管理。在本 README 所在的训练目录执行。

```bash
uv sync
```

`uv sync` 创建 `.venv` 并以可编辑方式安装本包。日常命令用 `uv run`，不必再进 shell。

主要依赖：PyTorch 2.8（CUDA 12.8 官方 wheel）、Lightning 2.5、Ultralytics、ONNX、torch-pruning。TensorRT 的库包来自 NVIDIA 源，清华镜像上只有占位包。CUDA 12.8 的 wheel 同时包含 Ampere `sm_86`（4060）和 Blackwell `sm_120`（5090）。驱动需支持 CUDA 12.8，`nvidia-smi` 右上角的 CUDA Version 至少为 12.8。

`data_management` 有自己的 `.venv`。导出 CSV 和写回预测在那个目录里用它的 `uv run`。

## 快速开始

公开数据集可以不经过 FiftyOne。首次 `fit` 时，对应 DataModule 会按需下载数据并生成 CSV。

```bash
# ImageNette 分类
uv run python scripts/train.py fit --config configs/experiments/image_classifiter/image_classifiter_IMAGE_NETTE.yaml

# COCO8 检测（小样，适合打通流程）
uv run python scripts/train.py fit --config configs/experiments/object_detect_COCO8.yaml
```

自有框级分类参见 [FiftyOne 框级分类全流程](docs/box-classification.md)。

## 文档导航

- [统一 CLI](docs/cli.md) · 训练、续训、验证、测试和预测
- [实验配置](docs/experiment-config.md) · YAML 结构和实验示例
- [数据格式与缓存](docs/datasets.md) · 分类、检测和框级分类的 CSV 约定
- [公开数据集索引](datasets/README.md) · 下载与目录布局
- [FiftyOne 框级分类全流程](docs/box-classification.md) · 导出标注、训练、测试和预测回写
- [导出与剪枝](docs/export-and-pruning.md) · ONNX/PT、结构化剪枝和微调
- [板端转换](exports/README.md) · 厂商 SDK、量化和转换
- [开发与维护](docs/development.md) · 源码结构、训练日志和测试
