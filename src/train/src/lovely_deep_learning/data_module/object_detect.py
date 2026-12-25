# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   为目标检测各阶段挂上 ObjectDetectDataset。
"""

from pathlib import Path
from typing import Any

import pandas as pd

from ..dataset.object_detect import ObjectDetectDataset
from ..utils.sample_filter import load_map_class_id_to_class_name_from_csv
from .base import BaseDataModule


class ObjectDetectDataModule(BaseDataModule):
    """为 fit、validate、test、predict 挂上目标检测数据集。

    训练、验证、测试共用 key_map。预测表常常只有图像路径，用 predict_key_map。
    拼图只加在训练集上。类别映射在 setup 时解析，构造时只记下原始值。

    Methods:
        setup: 按 stage 建检测数据集，并解析类别映射。
        predict_dataloader: 带检测 collate 的预测 DataLoader。

    Attributes:
        key_map: 训练、验证、测试 CSV 的列名映射。None 用数据集默认映射。
        predict_key_map: 预测 CSV 的列名映射。None 时按传入值交给数据集。
        map_class_id_to_class_name: 类别 id 到名称。setup 之前是空字典。
        norm_mean: 可视化反归一化的均值。
        norm_std: 可视化反归一化的方差。
        mosaic: 训练集拼图概率，0 到 1。
        mosaic_size: 拼图前每张图的长边。只在 mosaic 大于 0 时使用。
        channels: 读图通道数，1 或 3。

    Note:
        stage 为 None 时，fit 和 validate 都会建验证集，后一次覆盖前一次，结果相同。
        映射若是 CSV 路径，setup 时文件必须已经存在。
        norm_mean 和 norm_std 供 tensor 转 numpy 时反标准化，不参与读样本。
    """

    def __init__(
        self,
        key_map=None,
        predict_key_map=None,
        map_class_id_to_class_name=None,
        norm_mean=None,
        norm_std=None,
        mosaic: float = 0.0,
        mosaic_size: int = 640,
        channels: int = 3,
        stack_train_images: bool = False,
        pack_train_targets: bool = False,
        mosaic_buffer_sampling: bool = False,
        yolo_train_aug: bool = False,
        yolo_scale: float = 0.5,
        yolo_translate: float = 0.1,
        yolo_hsv_h: float = 0.015,
        yolo_hsv_s: float = 0.7,
        yolo_hsv_v: float = 0.4,
        yolo_fliplr: float = 0.5,
        **kwargs,
    ) -> None:
        """记下检测配置。类别映射留到 setup 再解析。

        Args:
            key_map: 训练、验证、测试的列名映射。None 用数据集默认映射。
            predict_key_map: 预测表的列名映射。常比 key_map 少标签列。
            map_class_id_to_class_name: None、id 到名称的 dict，或含 class_id、class_name 的 CSV 路径。
            norm_mean: 与训练 Normalize 一致的均值。None 表示可视化时不反标准化。
            norm_std: 与 norm_mean 对应的方差。
            mosaic: 训练集拼图概率，0 到 1。验证、测试、预测固定为 0。
            mosaic_size: 拼图前每张图的长边。
            channels: 读图通道数，1 或 3。
            stack_train_images: 在训练 collate 中堆叠同尺寸图像。
            pack_train_targets: 在训练 collate 中合并检测标签。
            mosaic_buffer_sampling: 训练时从 worker 缓冲池抽取 Mosaic 辅图。
            yolo_train_aug: 训练集按官方做仿射、HSV 和左右翻转。验证集不启用。
            yolo_scale: 官方 scale。
            yolo_translate: 官方 translate。
            yolo_hsv_h: 官方 hsv_h。
            yolo_hsv_s: 官方 hsv_s。
            yolo_hsv_v: 官方 hsv_v。
            yolo_fliplr: 官方 fliplr。
            **kwargs: 交给 BaseDataModule，包括四段 CSV、变换、batch、worker 和 sampler_cfg。
        """
        super().__init__(**kwargs)
        self.key_map = key_map
        self.predict_key_map = predict_key_map
        self._map_class_id_to_class_name_spec = map_class_id_to_class_name
        self.map_class_id_to_class_name: dict[int, str] = {}
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.mosaic = float(mosaic)
        self.mosaic_size = int(mosaic_size)
        self.channels = int(channels)
        self.stack_train_images = stack_train_images
        self.pack_train_targets = pack_train_targets
        self.mosaic_buffer_sampling = mosaic_buffer_sampling
        self.yolo_train_aug = bool(yolo_train_aug)
        self.yolo_scale = float(yolo_scale)
        self.yolo_translate = float(yolo_translate)
        self.yolo_hsv_h = float(yolo_hsv_h)
        self.yolo_hsv_s = float(yolo_hsv_s)
        self.yolo_hsv_v = float(yolo_hsv_v)
        self.yolo_fliplr = float(yolo_fliplr)

    def setup(self, stage: str | None = None) -> None:
        """按 stage 建检测数据集。stage 为空时四个阶段都建。

        Args:
            stage: ``fit``、``validate``、``test``、``predict`` 之一。None 表示全部。

        Raises:
            FileNotFoundError: 类别映射 CSV 不存在。
            TypeError: map_class_id_to_class_name 不是 None、dict 或 CSV 路径。
            FileNotFoundError: 样本 CSV 不存在。
        """
        self.map_class_id_to_class_name = self._resolve_map_class_id_spec(
            self._map_class_id_to_class_name_spec
        )
        if stage == "fit" or stage is None:
            self._setup_fit()
        if stage == "validate" or stage is None:
            self.val_dataset = self._make_dataset(
                self.val_csv_paths,
                self.key_map,
                self.transform_val,
                batch_size=self.batch_size,
            )
        if stage == "test" or stage is None:
            self.test_dataset = self._make_dataset(
                self.test_csv_paths,
                self.key_map,
                self.transform_test,
                batch_size=self.batch_size,
            )
        if stage == "predict" or stage is None:
            self.pred_dataset = self._make_dataset(
                self.predict_csv_paths,
                self.predict_key_map,
                self.transform_predict,
            )

    def predict_dataloader(self):
        """带检测 collate 的预测 DataLoader。

        Returns:
            不打乱。collate 写入 img；有标注时写入 batch_idx。
        """
        return self._make_dataloader(
            self.pred_dataset,
            self.DEFAULT_EVAL_SAMPLER_CFG,
            collate_fn=self.pred_dataset.get_collate_fn_for_dataloader(),
        )

    @staticmethod
    def _resolve_map_class_id_spec(spec: Any) -> dict[int, str]:
        """把 None、dict 或已存在的 CSV 解析成类别 id 到名称。路径不存在则报错。"""
        if spec is None:
            return {}
        if isinstance(spec, dict):
            return {int(k): str(v) for k, v in spec.items()}
        if isinstance(spec, str):
            path = Path(spec).expanduser()
            if not path.is_file():
                raise FileNotFoundError(
                    "map_class_id_to_class_name 指定的 CSV 不存在（须先成功执行 prepare_data 或修正路径）："
                    f" {path}"
                )
            return load_map_class_id_to_class_name_from_csv(path)
        raise TypeError(
            "map_class_id_to_class_name 须为 None、dict 或 str（CSV 路径），"
            f"收到 {type(spec)!r}"
        )

    def _setup_fit(self) -> None:
        """fit 时建训练集和验证集。只有训练集带上拼图参数。"""
        self.train_dataset = self._make_dataset(
            self.train_csv_paths,
            self.key_map,
            self.transform_train,
            batch_size=self.batch_size,
            mosaic=self.mosaic,
            mosaic_size=self.mosaic_size,
            stack_images=self.stack_train_images,
            pack_targets=self.pack_train_targets,
            mosaic_buffer_sampling=self.mosaic_buffer_sampling,
            yolo_train_aug=self.yolo_train_aug,
            yolo_scale=self.yolo_scale,
            yolo_translate=self.yolo_translate,
            yolo_hsv_h=self.yolo_hsv_h,
            yolo_hsv_s=self.yolo_hsv_s,
            yolo_hsv_v=self.yolo_hsv_v,
            yolo_fliplr=self.yolo_fliplr,
        )
        self.val_dataset = self._make_dataset(
            self.val_csv_paths,
            self.key_map,
            self.transform_val,
            batch_size=self.batch_size,
        )

    def _make_dataset(self, csv_paths, key_map, transform, **kwargs):
        """用当前类别映射、归一化和通道数建一份检测数据集。"""
        return ObjectDetectDataset(
            csv_paths,
            key_map=key_map,
            transform=transform,
            map_class_id_to_class_name=self.map_class_id_to_class_name,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            channels=self.channels,
            **kwargs,
        )


    @staticmethod
    def _map_spec_effective_for_csv_generation(spec: Any) -> dict[int, str]:
        """生成 CSV 时解析类别映射，路径上的文件还不存在时当作空映射。"""
        if spec is None:
            return {}
        if isinstance(spec, dict):
            return {int(k): str(v) for k, v in spec.items()}
        if isinstance(spec, str):
            path = Path(spec).expanduser()
            if path.is_file():
                return load_map_class_id_to_class_name_from_csv(path)
            return {}
        raise TypeError(
            "map_class_id_to_class_name 须为 None、dict 或 str（CSV 路径），"
            f"收到 {type(spec)!r}"
        )

    @staticmethod
    def _write_map_class_id_to_class_name_csv(
        path: Path, class_name_to_idx: dict[str, int]
    ) -> None:
        """把类别名到 id 写成表头为 class_id、class_name 的 CSV。"""
        rows = sorted((idx, name) for name, idx in class_name_to_idx.items())
        pd.DataFrame(rows, columns=["class_id", "class_name"]).to_csv(path, index=False)
