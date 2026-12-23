# 开发与维护

## 仓库结构

```text
src/train/
├── src/lovely_deep_learning/   # 源码
│   ├── dataset/                # CSV → Dataset
│   ├── data_module/            # Lightning DataModule
│   ├── nn/                     # 网络积木（Conv、C2f、MobileNet 等）
│   ├── model/                  # StructureNet 与权重加载
│   ├── module/                 # LightningModule（分类 / 检测）
│   ├── loss/ metric/ postprocess/
│   ├── pruning/ export/        # 剪枝与 ONNX/PT 导出
│   └── cli/                    # Lightning CLI + export/prune 子命令
├── scripts/                    # 训练入口与数据表脚本
├── configs/
│   ├── experiments/            # 一份 YAML = 一次完整实验
│   ├── models/                 # 可复用的 StructureNet 结构
│   ├── callbacks/ optim/ pruner/ transforms/
├── tests/
├── datasets/                   # 数据不进 Git；各目录 README.md 说明下载与布局
├── logs/                       # TensorBoard 与 checkpoint
└── exports/                    # 板端转换脚本与本地 SDK
```

约定：`module` 组合 dataset / model / loss / metric；`scripts` 只负责调用，不写训练逻辑。

## 训练日志

```bash
tensorboard --logdir logs
```

checkpoint 与 `config.yaml` 在 `logs/<实验名>/version_N/`。分类实验的测试图、指标表和扩表默认写到这次运行的日志目录。YAML 里把回调的 `save_dir` 设成具体路径时，改写到该目录。

## 测试

```bash
uv run pytest -m "not cli"   # 单测（不跑完整 CLI）
uv run pytest -m cli         # CLI 集成测试（需要本地数据集）
```
