# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   目标检测数据集。一行图像配一份 YOLO 检测标签。
"""

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union, Sequence, Callable, List

import numpy as np
import torch
import cv2
from torchvision import tv_tensors

from ..transforms.mosaic import mosaic4, resize_long_side
from ..transforms.yolo_train import apply_yolo_train_augment
from ..utils.batch import collate_stacked_net_in, prepare_net_in_sample, unwrap_tv_tensor
from ..utils.box import cxcywh_pixels_to_xyxy_numpy, xyxy_abs_pixels_to_xywh_norm
from ..utils.plot import (
    draw_label_on_numpy as _draw_label_on_numpy,
    draw_target_and_predict_label_on_numpy as _draw_target_and_predict_label_on_numpy,
)
from ..utils.image import (
    convert_img_from_numpy_to_tensor_uint8,
    read_img,
)
from .image import ImageDataset


class ObjectDetectDataset(ImageDataset):
    """一行图像配一份 YOLO 检测标签，返回 (net_in, net_out)。

    没有标签列时只返回图像。``mosaic`` 大于 0 时，按这个概率把四张图拼成一张，再交给单样本变换。

    Methods:
        __getitem__: 按下标取一张图和检测框。
        prepare_label_cache: 把图像路径和 YOLO 标签读进内存。
        prepare_train_cache: 准备标签缓存和训练图像缓冲。
        load_raw: 从缓冲取缩放图、类别和像素框。
        get_collate_fn_for_dataloader: 给每个框写上 batch 内的图像序号。
        read_yolo_detection_labels: 从 YOLO txt 读出类别和归一化框。
        convert_bboxes_from_cxcywh_relative_to_xyxy_absolute: 归一化中心宽高转成像素 XYXY。
        draw_target_and_predict_label_on_numpy: 左边画预测框，右边画真值框。
        draw_label_on_numpy: 在图像上画像素 XYXY 框和类别文字。

    Attributes:
        map_class_id_to_class_name: 绘图用的类别 id 到名称。
        batch_size: 用来估算训练图像缓冲能放多少张。
        mosaic: 拼图概率，0 到 1。0 表示不拼图。
        mosaic_size: 拼图前每张图的长边，画布边长是它的两倍。
        image_channels: 读图通道数。1 为灰度，否则为彩色。
        ims: 训练缓冲里的缩放图。未缓存的位置为 None。
        buffer: 缓冲中的样本下标。超出 max_buffer 时丢掉最早的一张。
        max_buffer: 缓冲最多保留的图像张数。

    Note:
        key_map 默认把 path_img 映成 img_path，把 path_label_detect_yolo 映成 object_label_path。
        没有 object_label_path 列时不读标签。
        load_raw 须在 prepare_train_cache 之后调用。
        标签是 YOLO txt 的归一化中心宽高。路径为空、文件不存在或文件为空时当作没有目标。
        ``mosaic`` 只在变换不自己读数据集时生效。验证变换自己读图，不要把概率设成大于 0。
    """

    def __init__(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str] = {"img_path": "path_img",
                                   "object_label_path": "path_label_detect_yolo"},
        transform: Optional[Callable] = None,
        map_class_id_to_class_name: Optional[Union[Dict[Any, str], str]] = None,
        norm_mean: Optional[List[float]] = None,
        norm_std: Optional[List[float]] = None,
        batch_size: int = 16,
        mosaic: float = 0.0,
        mosaic_size: int = 640,
        channels: int = 3,
        stack_images: bool = False,
        pack_targets: bool = False,
        mosaic_buffer_sampling: bool = False,
        yolo_train_aug: bool = False,
        yolo_scale: float = 0.5,
        yolo_translate: float = 0.1,
        yolo_hsv_h: float = 0.015,
        yolo_hsv_s: float = 0.7,
        yolo_hsv_v: float = 0.4,
        yolo_fliplr: float = 0.5,
    ):
        """读入图像表，有标签列时记下标签路径。

        Args:
            csv_paths: 至少一张已存在的 CSV。约定同 BaseDataset。
            key_map: 键是读入后的列名，值是 CSV 表头。
            transform: 作用于图像和框的变换。None 表示不变换。
            map_class_id_to_class_name: 类别 id 到绘图名称。也可以是一份映射文件路径。
            norm_mean: 可视化反归一化用的均值。None 表示不按均值方差还原。
            norm_std: 与 norm_mean 对应的方差。
            batch_size: 训练图像缓冲按 batch 的倍数估算容量。
            mosaic: 拼图概率，须在 0 到 1 之间。
            mosaic_size: 拼图前每张图的长边像素。
            mosaic_buffer_sampling: 从当前 worker 缓冲中抽取不同辅图，缺额从全库补齐。
            channels: 读图通道数，1 或 3。
            yolo_train_aug: 为真时按官方训练做仿射、HSV 和左右翻转，输出边长为 mosaic_size。
            yolo_scale: 官方 scale。
            yolo_translate: 官方 translate。
            yolo_hsv_h: 官方 hsv_h。
            yolo_hsv_s: 官方 hsv_s。
            yolo_hsv_v: 官方 hsv_v。
            yolo_fliplr: 官方 fliplr。

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: csv_paths 为空。
            ValueError: 表头重复。
            ValueError: key_map 指向的表头不存在。
            ValueError: mosaic 不在 0 到 1 之间。
            ValueError: channels 不是 1 或 3。
        """
        super().__init__(
            csv_paths=csv_paths,
            key_map=key_map,
            transform=transform,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        if not 0.0 <= float(mosaic) <= 1.0:
            raise ValueError(f"mosaic 须在 0 到 1 之间，当前 {mosaic}")
        if int(channels) not in (1, 3):
            raise ValueError(f"channels 须为 1 或 3，当前 {channels}")
        self.map_class_id_to_class_name = map_class_id_to_class_name
        self.batch_size = int(batch_size)
        self.mosaic = float(mosaic)
        self.mosaic_size = int(mosaic_size)
        self.stack_images = stack_images
        self.pack_targets = pack_targets
        self.mosaic_buffer_sampling = mosaic_buffer_sampling
        self.yolo_train_aug = bool(yolo_train_aug)
        self.yolo_scale = float(yolo_scale)
        self.yolo_translate = float(yolo_translate)
        self.yolo_hsv_h = float(yolo_hsv_h)
        self.yolo_hsv_s = float(yolo_hsv_s)
        self.yolo_hsv_v = float(yolo_hsv_v)
        self.yolo_fliplr = float(yolo_fliplr)
        self.image_channels = int(channels)
        self._has_label = "object_label_path" in self.sample_path_table.columns
        self._img_paths: list[str] | None = None
        self._labels: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.ims: list[np.ndarray | None] | None = None
        self._im_hw: list[tuple[int, int] | None] | None = None
        self.buffer: list[int] = []
        self.max_buffer = 0
        self._cache_imgsz = 0
        reads_dataset = self.transform is not None and getattr(self.transform, "reads_dataset", False)
        if reads_dataset:
            self.transform.bind(self)
        elif self.mosaic > 0.0:
            if self.mosaic_buffer_sampling and len(self) < 4:
                raise ValueError("Mosaic 缓冲池去重采样至少需要 4 张图片")
            self.prepare_train_cache(self.mosaic_size)

    def __getitem__(self, index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """按下标取一张图和检测框。

        Args:
            index: 样本表中的行号。

        Returns:
            (net_in, net_out)。没有标签时 net_out 为空字典。
            有标签时含原始类别、归一化框，以及变换后的类别和像素 XYXY 框。
        """
        img_path = str(self.sample_path_table["img_path"].iloc[index])
        if not self._has_label:
            return self._item_without_label(img_path)
        if self.transform is not None and getattr(self.transform, "reads_dataset", False):
            return self._item_from_bound_transform(index)
        if self.mosaic > 0.0 and random.random() < self.mosaic:
            return self._item_mosaic(index)
        return self._item_from_disk(index, img_path)

    def prepare_label_cache(self) -> None:
        """把图像路径和 YOLO 标签读进内存。

        训练、验证变换的 bind 都会调用。已经读过则直接返回。
        """
        if not self._has_label:
            return
        if self._img_paths is not None and self._labels is not None:
            return
        self._img_paths = self.sample_path_table["img_path"].astype(str).tolist()
        label_paths = self.sample_path_table["object_label_path"].astype(str).tolist()
        labels: list[tuple[np.ndarray, np.ndarray]] = []
        for path in label_paths:
            if not path or path.lower() == "nan":
                labels.append(
                    (
                        np.zeros((0,), dtype=np.int32),
                        np.zeros((0, 4), dtype=np.float32),
                    )
                )
                continue
            labels.append(ObjectDetectDataset.read_yolo_detection_labels(path))
        self._labels = labels

    def prepare_train_cache(self, imgsz: int) -> None:
        """准备标签缓存，以及长边为 imgsz 的缩放图缓冲。

        Args:
            imgsz: 缓冲图像的长边像素。
        """
        if not self._has_label:
            return
        self.prepare_label_cache()
        n = len(self)
        self._cache_imgsz = int(imgsz)
        self.ims = [None] * n
        self._im_hw = [None] * n
        self.buffer = []
        self.max_buffer = min(n, max(self.batch_size, 1) * 8, 1000)

    def load_raw(self, index: int) -> tuple[np.ndarray, tuple[int, int], np.ndarray, np.ndarray]:
        """从缓冲取缩放图、高宽、类别和像素 XYXY。命中缓冲时不再读盘。

        Args:
            index: 样本表中的行号。

        Returns:
            BGR 图、高宽、类别、像素 XYXY。

        Raises:
            RuntimeError: 还没有调用 prepare_train_cache。
            FileNotFoundError: 图像打不开。
        """
        if self.ims is None or self._im_hw is None or self._img_paths is None or self._labels is None:
            raise RuntimeError("load_raw 须在 prepare_train_cache 之后调用")
        cached = self.ims[index]
        hw = self._im_hw[index]
        if cached is None or hw is None:
            flag = (
                cv2.IMREAD_GRAYSCALE
                if int(self.image_channels) == 1
                else cv2.IMREAD_COLOR
            )
            img = cv2.imread(self._img_paths[index], flag)
            if img is None:
                raise FileNotFoundError(self._img_paths[index])
            if img.ndim == 2:
                img = img[:, :, None]
            img, _boxes = resize_long_side(
                img, np.zeros((0, 4), dtype=np.float32), self._cache_imgsz
            )
            hw = (int(img.shape[0]), int(img.shape[1]))
            self.ims[index] = img
            self._im_hw[index] = hw
            self.buffer.append(index)
            while len(self.buffer) > self.max_buffer:
                old = self.buffer.pop(0)
                self.ims[old] = None
                self._im_hw[old] = None
            cached = img
        cls, rel = self._labels[index]
        xyxy = ObjectDetectDataset.convert_bboxes_from_cxcywh_relative_to_xyxy_absolute(
            rel, hw
        )
        return cached, hw, cls, xyxy

    def get_collate_fn_for_dataloader(self):
        """返回 DataLoader 的 collate_fn。

        Returns:
            默认返回逐图输入元组。stack_images 开启时，返回含批图像张量的输入字典。
            pack_targets 开启时，标签合并为一张批级表，否则保留逐图元组。
            有框时给每个框写上它在 batch 里的图像序号。
        """

        stack_images = self.stack_images
        pack_targets = self.pack_targets

        def collate_fn(x):
            if pack_targets:
                net_in = (
                    collate_stacked_net_in(x)
                    if stack_images
                    else tuple(prepare_net_in_sample(ni) for ni, _ in x)
                )
                rows = []
                for index, (image, target) in enumerate(x):
                    if not target:
                        continue
                    classes = unwrap_tv_tensor(target["cls_tv_transformed"]).float().reshape(-1, 1)
                    if classes.numel() == 0:
                        continue
                    boxes = unwrap_tv_tensor(target["bboxes_xyxy_abs_tv_transformed"]).float()
                    height, width = image["img_tv_transformed"].shape[-2:]
                    xywh = xyxy_abs_pixels_to_xywh_norm(boxes, height, width)
                    batch_idx = torch.full_like(classes, index)
                    rows.append(torch.cat((batch_idx, classes, xywh), dim=1))
                table = torch.cat(rows, dim=0) if rows else torch.empty((0, 6), dtype=torch.float32)
                return net_in, {"target_rows": table}

            net_in_tuple, net_out_tuple = list(zip(*x))
            net_in_list: list[Dict[str, Any]] = []
            net_out_list: list[Dict[str, Any]] = []
            for i, (ni0, no0) in enumerate(zip(net_in_tuple, net_out_tuple)):
                if not stack_images:
                    net_in_list.append(prepare_net_in_sample(ni0))
                if not no0:
                    net_out_list.append({})
                    continue
                no = dict(no0)
                cls_t = no["cls_tv_transformed"]
                boxes = no["bboxes_xyxy_abs_tv_transformed"]
                if hasattr(boxes, "data"):
                    boxes = boxes.data
                elif hasattr(boxes, "as_tensor"):
                    boxes = boxes.as_tensor()
                n = int(cls_t.shape[0])
                if n == 0:
                    net_out_list.append(no)
                    continue
                device = boxes.device if hasattr(boxes, "device") else torch.device("cpu")
                no["batch_idx"] = torch.full(
                    (n,), float(i), device=device, dtype=torch.float32
                )
                net_out_list.append(no)
            net_in = collate_stacked_net_in(x) if stack_images else tuple(net_in_list)
            return net_in, tuple(net_out_list)

        return collate_fn

    @staticmethod
    def read_yolo_detection_labels(file_path: str):
        """从 YOLO txt 读出类别和归一化框。

        路径为空、文件不存在或文件为空时返回空数组。文件内容不再做校验。

        Args:
            file_path: 标签文件路径。

        Returns:
            类别 id，以及 txt 里的归一化中心宽高。
        """
        text = ""
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
            except FileNotFoundError:
                text = ""
        labels = [x.split() for x in text.strip().splitlines() if len(x)]
        labels = np.array(labels, dtype=np.float32)
        if labels.size == 0:
            labels = np.empty((0, 5), dtype=np.float32)
        elif labels.ndim == 1:
            labels = labels.reshape(1, -1)

        cls = labels[:, 0].astype(np.int32)
        bbox = labels[:, 1:5].astype(np.float32)
        return cls, bbox

    @staticmethod
    def convert_bboxes_from_cxcywh_relative_to_xyxy_absolute(
        bboxes_rel: np.ndarray, img_shape: tuple
    ) -> np.ndarray:
        """把归一化中心宽高转成像素 XYXY。

        Args:
            bboxes_rel: 每行是 cx、cy、w、h，相对图像宽高。
            img_shape: 图像高和宽。

        Returns:
            每行是 x1、y1、x2、y2，单位是像素。
        """
        height, width = img_shape[0], img_shape[1]
        scale = np.array([width, height, width, height], dtype=np.float32)
        return cxcywh_pixels_to_xyxy_numpy(np.asarray(bboxes_rel, dtype=np.float32) * scale)

    draw_target_and_predict_label_on_numpy = staticmethod(_draw_target_and_predict_label_on_numpy)
    draw_label_on_numpy = staticmethod(_draw_label_on_numpy)

    def _item_without_label(self, img_path: str):
        """没有标签时按 image_channels 读图并返回。"""
        img_np, img_shape = self._read_bgr(img_path)
        img_tv = ObjectDetectDataset._bgr_to_image(img_np)
        net_in: Dict[str, Any] = {
            "img_path": img_path,
            "img_shape": img_shape,
            "img_tv_transformed": (
                self.transform(img_tv) if self.transform else img_tv
            ),
        }
        return net_in, {}

    def _item_from_bound_transform(self, index: int):
        """由已绑定的训练变换读取缓存并返回样本。"""
        assert self._img_paths is not None and self._labels is not None
        img_tv, cls_tensor, bboxes_tv = self.transform(index, self)
        cls0, rel0 = self._labels[index]
        out_h, out_w = int(img_tv.shape[-2]), int(img_tv.shape[-1])
        net_in = {
            "img_path": self._img_paths[index],
            "img_shape": (out_h, out_w),
            "img_tv_transformed": img_tv,
        }
        net_out = {
            "cls_np": cls0,
            "bboxes_cxcywh_rel_np": rel0,
            "cls_tv_transformed": cls_tensor,
            "bboxes_xyxy_abs_tv_transformed": bboxes_tv,
        }
        return net_in, net_out

    def _item_mosaic(self, index: int):
        """抽四张原始图拼成一张，再交给单样本 transform。"""
        # 先加载主图，保证首次拼图时缓冲池也有可用图片。
        main, _, main_cls, main_boxes = self.load_raw(index)
        if self.mosaic_buffer_sampling:
            candidates = [j for j in self.buffer if j != index]
            if len(candidates) >= 3:
                extras = random.sample(candidates, 3)
            else:
                extras = candidates
                # 冷启动时只需排除至多三个下标，无需遍历整张样本表。
                while len(extras) < 3:
                    j = random.randrange(len(self))
                    if j != index and j not in extras:
                        extras.append(j)
        else:
            extras = [random.randrange(len(self)) for _ in range(3)]
        images = [main]
        boxes_list = [main_boxes]
        cls_list = [main_cls]
        for j in extras:
            im, _hw, cls_j, xyxy_j = self.load_raw(j)
            images.append(im)
            boxes_list.append(xyxy_j)
            cls_list.append(cls_j)
        canvas, xyxy, cls = mosaic4(images, boxes_list, cls_list, imgsz=self.mosaic_size)
        if self.yolo_train_aug:
            canvas, xyxy, cls = self._apply_yolo_train_aug(canvas, xyxy, cls, mosaic=True)
        hw = (int(canvas.shape[0]), int(canvas.shape[1]))
        rel = ObjectDetectDataset._cxcywh_rel_from_xyxy(xyxy, hw)
        img_path = str(self.sample_path_table["img_path"].iloc[index])
        return self._finish_item(img_path, hw, canvas, cls, rel, xyxy)

    def _item_from_disk(self, index: int, img_path: str):
        """从磁盘读图和 YOLO 标签，再交给 transform。"""
        img_np, img_shape = self._read_bgr(img_path)
        object_label_path = str(self.sample_path_table["object_label_path"].iloc[index])
        cls, bboxes_cxcywh_rel = ObjectDetectDataset.read_yolo_detection_labels(
            object_label_path
        )
        bboxes_abs_xyxy = (
            ObjectDetectDataset.convert_bboxes_from_cxcywh_relative_to_xyxy_absolute(
                bboxes_cxcywh_rel, img_shape
            )
        )
        if self.yolo_train_aug:
            img_np, bboxes_abs_xyxy, cls = self._apply_yolo_train_aug(
                img_np, bboxes_abs_xyxy, cls, mosaic=False
            )
            img_shape = img_np.shape
            bboxes_cxcywh_rel = ObjectDetectDataset._cxcywh_rel_from_xyxy(
                bboxes_abs_xyxy, (int(img_shape[0]), int(img_shape[1]))
            )
        return self._finish_item(
            img_path, img_shape, img_np, cls, bboxes_cxcywh_rel, bboxes_abs_xyxy
        )

    def _apply_yolo_train_aug(self, img, xyxy, cls, *, mosaic: bool):
        """按官方训练增强处理一张图。输出边长是 mosaic_size。"""
        return apply_yolo_train_augment(
            img,
            xyxy,
            cls,
            imgsz=self.mosaic_size,
            mosaic=mosaic,
            scale=self.yolo_scale,
            translate=self.yolo_translate,
            hsv_h=self.yolo_hsv_h,
            hsv_s=self.yolo_hsv_s,
            hsv_v=self.yolo_hsv_v,
            fliplr=self.yolo_fliplr,
        )

    def _finish_item(
        self,
        img_path: str,
        img_shape: tuple,
        img_np: np.ndarray,
        cls: np.ndarray,
        rel: np.ndarray,
        xyxy: np.ndarray,
    ):
        """把 BGR 图和像素框交给 transform，装成 (net_in, net_out)。"""
        img_tv = ObjectDetectDataset._bgr_to_image(img_np)
        cls_tensor = torch.from_numpy(np.asarray(cls, dtype=np.int32))
        bboxes_tv = tv_tensors.BoundingBoxes(
            torch.from_numpy(np.asarray(xyxy, dtype=np.float32)),
            format="XYXY",
            canvas_size=(int(img_shape[0]), int(img_shape[1])),
        )
        target = {"cls": cls_tensor, "bboxes": bboxes_tv}
        if self.transform:
            img_tv, t = self.transform(img_tv, target)
            cls_tensor = t["cls"]
            bboxes_tv = t["bboxes"]
        net_in: Dict[str, Any] = {
            "img_path": img_path,
            "img_shape": img_shape,
            "img_tv_transformed": img_tv,
        }
        net_out = {
            "cls_np": cls,
            "bboxes_cxcywh_rel_np": rel,
            "cls_tv_transformed": cls_tensor,
            "bboxes_xyxy_abs_tv_transformed": bboxes_tv,
        }
        return net_in, net_out

    def _read_bgr(self, img_path: str) -> tuple[np.ndarray, tuple]:
        """按 image_channels 读一张 BGR 或单通道图。"""
        if int(self.image_channels) == 1:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(img_path)
            gray = img[:, :, None]
            return gray, gray.shape
        return read_img(img_path, None)

    @staticmethod
    def _bgr_to_image(img: np.ndarray) -> tv_tensors.Image:
        """BGR 或单通道 uint8 转成 RGB 或单通道 Image。"""
        if img.ndim == 2:
            img = img[:, :, None]
        if int(img.shape[-1]) == 1:
            chw = np.ascontiguousarray(img.transpose(2, 0, 1))
            return tv_tensors.Image(torch.from_numpy(chw))
        return tv_tensors.Image(convert_img_from_numpy_to_tensor_uint8(img))

    @staticmethod
    def _cxcywh_rel_from_xyxy(xyxy: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        """像素 XYXY 转成相对画布的中心宽高。"""
        boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        if boxes.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        height, width = float(hw[0]), float(hw[1])
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        return np.stack(
            (
                (x1 + x2) / 2.0 / width,
                (y1 + y2) / 2.0 / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ),
            axis=1,
        ).astype(np.float32)
