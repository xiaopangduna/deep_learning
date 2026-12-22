# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/17
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按框裁剪的图像分类 DataModule。
"""

from typing import Optional

from ..dataset.image_classifier import ImageClassifierDataset
from .base import BaseDataModule


class ImageClassifierDataModule(BaseDataModule):
    """为各阶段挂上按框裁剪的图像分类数据集。

    训练、验证、测试共用 key_map，并且必须映出图像路径和框列。
    预测表没有类别列时，绘图名称用同一次 setup 里训练集推导出的那份。
    背景块只加在训练集上。

    Methods:
        setup: 按 stage 建分类数据集。
        predict_dataloader: 带分类 collate 的预测 DataLoader。

    Attributes:
        key_map: 训练、验证、测试的列名映射。必须包含框列。
        predict_key_map: 预测表的列名映射。None 时沿用 key_map。
        norm_mean: 可视化反归一化的均值。
        norm_std: 可视化反归一化的方差。
        class_groups: 训练 id 到原始 class_id。None 表示 CSV 里的类别全部训练。
        box_scale: 裁剪前按中心外扩的倍数。
        min_side_px: 短边小于该像素的框丢掉。
        background_ratio: 相对正样本数的背景块比例，只用于训练集。
        background_iou: 背景块与禁区的重叠达到该值则重抽。
        cache_labels: 为 True 时读写分类样本表 cache。
        cache_dir: cache 目录。None 时使用默认目录。

    Note:
        stage 为 None 时，fit 和 validate 都会建验证集，后一次覆盖前一次。
        单独 predict、训练集尚未建立时，预测图上的名字是数字 id。
        训练模块在每个 epoch 开始取 batch 之前调用训练集的 refresh_sample_path_table。
        整图框外扩后会被图像边界裁回整张图。
        cache_labels 为 True 时，分类数据集把筛完的正样本表写入 cache。
    """

    def __init__(
        self,
        key_map=None,
        predict_key_map=None,
        norm_mean=None,
        norm_std=None,
        class_groups=None,
        box_scale: float = 1.2,
        min_side_px: float = 16.0,
        background_ratio: float = 0.0,
        background_iou: float = 0.3,
        cache_labels: bool = True,
        cache_dir=None,
        **kwargs,
    ) -> None:
        """记下列映射、类别分组和裁剪参数。

        Args:
            key_map: 训练、验证、测试的列名映射。必须传入，且包含框列。
            predict_key_map: 预测表的列名映射。None 时沿用 key_map。仍须包含框列。
            norm_mean: 与训练 Normalize 一致的均值。None 表示可视化时不反标准化。
            norm_std: 与 norm_mean 对应的方差。
            class_groups: 训练 id 到原始 class_id 列表。值为 background 的项没有 CSV 行。
                None 表示全部训练。
            box_scale: 裁剪前按中心外扩的倍数。
            min_side_px: 短边小于该像素的框丢掉。整图要保留全部图片时写 0。
            background_ratio: 相对正样本数的背景块比例，只用于训练集。
            background_iou: 背景块与禁区的重叠达到该值则重抽。重叠含 IoU 和互相覆盖的比例。
            cache_labels: 为 True 时读写分类样本表 cache。False 时每次现场建表。
            cache_dir: cache 目录。None 时使用默认目录。
            **kwargs: 交给 BaseDataModule，包括四段 CSV、变换、batch、worker 和 sampler_cfg。
        """
        super().__init__(**kwargs)
        self.key_map = key_map
        self.predict_key_map = predict_key_map
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.class_groups = class_groups
        self.box_scale = float(box_scale)
        self.min_side_px = float(min_side_px)
        self.background_ratio = float(background_ratio)
        self.background_iou = float(background_iou)
        if self.background_ratio > 0 and self.persistent_workers:
            raise ValueError(
                "background_ratio > 0 时每个 epoch 会重抽背景样本，不能开启 persistent_workers"
            )
        self.cache_labels = bool(cache_labels)
        self.cache_dir = cache_dir

    def setup(self, stage: str | None = None) -> None:
        """按 stage 建分类数据集。stage 为空时四个阶段都建。

        Args:
            stage: ``fit``、``validate``、``test``、``predict`` 之一。None 表示全部。

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: key_map 为空、缺少框列，或筛完没有样本。
            ValueError: background_ratio 大于 0，但分组里没有 background。
        """
        if stage == "fit" or stage is None:
            self.train_dataset = self._make_classifier_dataset(
                self.train_csv_paths,
                self.key_map,
                self.transform_train,
                for_train=True,
                map_class_id_to_class_name=None,
            )
            self.val_dataset = self._make_classifier_dataset(
                self.val_csv_paths,
                self.key_map,
                self.transform_val,
                map_class_id_to_class_name=None,
            )
        if stage == "validate" or stage is None:
            self.val_dataset = self._make_classifier_dataset(
                self.val_csv_paths,
                self.key_map,
                self.transform_val,
                map_class_id_to_class_name=None,
            )
        if stage == "test" or stage is None:
            self.test_dataset = self._make_classifier_dataset(
                self.test_csv_paths,
                self.key_map,
                self.transform_test,
                map_class_id_to_class_name=None,
            )
        if stage == "predict" or stage is None:
            predict_key_map = self.key_map if self.predict_key_map is None else self.predict_key_map
            self.pred_dataset = self._make_classifier_dataset(
                self.predict_csv_paths,
                predict_key_map,
                self.transform_predict,
                map_class_id_to_class_name=self._class_names_for_predict(),
            )

    def predict_dataloader(self):
        """带分类 collate 的预测 DataLoader。

        Returns:
            不打乱，batch 与训练相同。
        """
        return self._make_dataloader(
            self.pred_dataset,
            self.DEFAULT_EVAL_SAMPLER_CFG,
            collate_fn=self.pred_dataset.get_collate_fn_for_dataloader(),
            persistent_workers=False,
        )

    def _make_classifier_dataset(
        self, csv_paths, key_map, transform, *, for_train: bool = False, map_class_id_to_class_name=None
    ):
        """训练集按 background_ratio 追加背景行，其余阶段比例为 0。"""
        return ImageClassifierDataset(
            csv_paths,
            key_map=key_map,
            transform=transform,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            box_scale=self.box_scale,
            min_side_px=self.min_side_px,
            class_groups=self.class_groups,
            background_ratio=self.background_ratio if for_train else 0.0,
            background_iou=self.background_iou,
            map_class_id_to_class_name=map_class_id_to_class_name,
            cache_labels=self.cache_labels,
            cache_dir=self.cache_dir,
        )

    def _class_names_for_predict(self) -> Optional[dict[int, str]]:
        """预测表没有类别列时，返回同一次 setup 里训练集推导出的名称。"""
        train = self.train_dataset
        if train is not None and train.map_class_id_to_class_name:
            return dict(train.map_class_id_to_class_name)
        return None
