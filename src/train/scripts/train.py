import logging


def _preload_bundled_cudnn() -> None:
    """在 import torch 前以 RTLD_GLOBAL 预加载 venv 内 nvidia-cudnn 动态库。

    避免未设置 LD_LIBRARY_PATH 时 cuDNN 9 无法按需 dlopen libcudnn_graph.so.9。
    """
    try:
        import ctypes
        from pathlib import Path

        import nvidia.cudnn
    except ImportError:
        return
    for root in getattr(nvidia.cudnn, "__path__", ()):
        lib_dir = Path(root) / "lib"
        if not lib_dir.is_dir():
            continue
        for name in (
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_adv.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
        ):
            so_path = lib_dir / name
            if so_path.is_file():
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


_preload_bundled_cudnn()

import torch
from lovely_deep_learning.cli import LovelyLightningCLI

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
torch.set_float32_matmul_precision("medium")


def cli_main():
    LovelyLightningCLI(
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_kwargs={"overwrite": True},
    )


if __name__ == "__main__":
    cli_main()
