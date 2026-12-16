# -*- coding: utf-8 -*-
"""
@File    :   object_detect.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   目标检测数据集、框格式转换和检测结果后处理。
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union, Sequence, Callable, List

import numpy as np
import pandas as pd
import torch
import cv2
from torchvision import tv_tensors
from torchvision.ops import batched_nms
from ultralytics.utils.ops import non_max_suppression

from ..utils.batch import prepare_net_in_sample
from .base import BaseDataset
from ..nn.head import Detect
from ..transforms.mosaic import resize_long_side
from ..utils.image import (
    convert_img_from_numpy_to_tensor_uint8,
    convert_img_from_tensor_to_numpy_uint8,
    read_img,
)


def iou_xyxy_pair(a: np.ndarray, b: np.ndarray) -> float:
    """计算一对像素 XYXY 框的 IoU。

    Args:
        a: 第一个框，四个数为 x1、y1、x2、y2。
        b: 第二个框，顺序与 a 相同。

    Returns:
        交并比。并集加上一个很小的数，避免除零。
    """
    ax1, ay1, ax2, ay2 = (float(a[i]) for i in range(4))
    bx1, by1, bx2, by2 = (float(b[i]) for i in range(4))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-7
    return inter / union


def greedy_match_pred_gt_iou(
    bboxes_pred: np.ndarray,
    classes_pred: np.ndarray,
    bboxes_gt: np.ndarray,
    classes_gt: np.ndarray,
    iou_threshold: float,
    pred_order: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """在同一类别内按 IoU 贪心匹配预测框和真值框。

    每个真值框最多匹配一个预测框，每个预测框最多匹配一个真值框。

    Args:
        bboxes_pred: 预测框，像素 XYXY。
        classes_pred: 预测类别。
        bboxes_gt: 真值框，像素 XYXY。
        classes_gt: 真值类别。
        iou_threshold: 低于该值不算匹配。
        pred_order: 预测框的匹配顺序。空则按原下标。

    Returns:
        pred_matched、gt_matched。长度分别为预测框数和真值框数。
    """
    n_p = int(bboxes_pred.shape[0])
    n_g = int(bboxes_gt.shape[0])
    pred_matched = np.zeros(n_p, dtype=bool)
    gt_matched = np.zeros(n_g, dtype=bool)
    gt_taken = np.zeros(n_g, dtype=bool)
    if pred_order is None:
        pred_order = np.arange(n_p)
    for pi in pred_order:
        best_j, best_iou = -1, -1.0
        cp = int(classes_pred[pi])
        for gj in range(n_g):
            if gt_taken[gj]:
                continue
            if cp != int(classes_gt[gj]):
                continue
            iou = iou_xyxy_pair(bboxes_pred[pi], bboxes_gt[gj])
            if iou > best_iou:
                best_iou = iou
                best_j = gj
        if best_j >= 0 and best_iou >= iou_threshold:
            pred_matched[pi] = True
            gt_taken[best_j] = True
    gt_matched[:] = gt_taken
    return pred_matched, gt_matched


def cxcywh_pixels_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """把像素中心宽高框转成像素 XYXY。

    Args:
        boxes: 最后一维为 cx、cy、w、h。

    Returns:
        最后一维为 x1、y1、x2、y2。
    """
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), dim=-1
    )


def xyxy_pixels_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """把像素 XYXY 转成像素中心宽高。

    Args:
        boxes: 最后一维为 x1、y1、x2、y2。

    Returns:
        最后一维为 cx、cy、w、h。
    """
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        ((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1), dim=-1
    )


def cxcywh_pixels_to_xyxy_numpy(boxes: np.ndarray) -> np.ndarray:
    """把像素中心宽高框转成像素 XYXY。

    Args:
        boxes: 每行是 cx、cy、w、h。

    Returns:
        每行是 x1、y1、x2、y2。几何与 cxcywh_pixels_to_xyxy 相同。
    """
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - w * 0.5
    y1 = cy - h * 0.5
    x2 = cx + w * 0.5
    y2 = cy + h * 0.5
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def boxes_layout_to_xyxy_numpy(boxes: np.ndarray, box_format: str) -> np.ndarray:
    """把检测框转成像素 XYXY。

    Args:
        boxes: 每行四个数。
        box_format: xyxy、cxcywh 或 xywh。xywh 是左上角加宽高。

    Returns:
        像素 XYXY。不认识的格式原样返回。空框返回零行四列。
    """
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    bf = box_format.lower()
    b = boxes.reshape(-1, 4).astype(np.float32)
    if bf == "xyxy":
        return b
    if bf == "cxcywh":
        return cxcywh_pixels_to_xyxy_numpy(b)
    if bf == "xywh":
        x1, y1, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        return np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)
    return b


def metric_pred_item_to_xyxy_cls_score_numpy(
    pr: dict[str, Any],
    box_format: str,
    conf_thres: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """取出一张图的预测框、类别和分数。

    Args:
        pr: 含 boxes、scores、labels。
        box_format: boxes 的排列方式。
        conf_thres: 分数下限。空则不过滤。

    Returns:
        像素 XYXY、类别、分数。
    """
    pb = pr["boxes"].detach().cpu().float().numpy()
    ps = pr["scores"].detach().cpu().float().numpy()
    plb = pr["labels"].detach().cpu().numpy().astype(np.int32)
    if conf_thres is not None:
        m = ps >= float(conf_thres)
        pb, ps, plb = pb[m], ps[m], plb[m]
    pb_xyxy = boxes_layout_to_xyxy_numpy(pb, box_format)
    return pb_xyxy, plb, ps


def xyxy_abs_pixels_to_xywh_norm(
    xyxy: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """把像素 XYXY 转成归一化中心宽高。

    Args:
        xyxy: 像素框。
        height: 图像高。
        width: 图像宽。

    Returns:
        最后一维为 cx、cy、w、h，相对图像宽高。
    """
    x1 = xyxy[..., 0]
    y1 = xyxy[..., 1]
    x2 = xyxy[..., 2]
    y2 = xyxy[..., 3]
    w = float(width)
    h = float(height)
    cx = (x1 + x2) * 0.5 / w
    cy = (y1 + y2) * 0.5 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack((cx, cy, bw, bh), dim=-1)


def apply_nms_to_detections(
    dets: torch.Tensor, conf_thres: float, nms_iou: float
) -> torch.Tensor:
    """按类别做 NMS，并补回固定行数。

    Args:
        dets: 每行是 cx、cy、w、h、score、cls_id，坐标为像素。
        conf_thres: 置信度下限。
        nms_iou: NMS 的 IoU 阈值。

    Returns:
        与输入同样的行数。每张图前面是保留的框，其余行补零。
    """
    B, M, _ = dets.shape
    device, dtype = dets.device, dets.dtype
    out = torch.zeros(B, M, 6, device=device, dtype=dtype)
    max_keep = M
    for b in range(B):
        row = dets[b]  # (M, 6)
        # 置信度阈值过滤后：从 (M, 6) -> (K, 6)，K<=M
        mask = row[:, 4] > conf_thres
        if not mask.any():
            continue
        xywh = row[mask, :4]          # (K, 4), cxcywh(pixel)
        scores = row[mask, 4]         # (K,)
        cls_ids = row[mask, 5].long()  # (K,)
        boxes_xyxy = cxcywh_pixels_to_xyxy(xywh)  # (K, 4), xyxy(pixel)
        keep = batched_nms(boxes_xyxy, scores, cls_ids, nms_iou)
        keep = keep[:max_keep]  # (N,), N<=K<=M
        if keep.numel() == 0:
            continue
        xywh_k = xywh[keep]              # (N, 4)
        sc_k = scores[keep]              # (N,)
        cl_k = cls_ids[keep].to(dtype=dtype)  # (N,)
        n = keep.numel()
        # 写回固定形状输出：out[b] 仍为 (M, 6)，仅前 n 行有效
        out[b, :n, :4] = xywh_k
        out[b, :n, 4] = sc_k
        out[b, :n, 5] = cl_k
    return out


def _official_nms_to_padded_cxcywh(
    outputs: list[torch.Tensor],
    *,
    batch_size: int,
    max_det: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """把官方 NMS 的 XYXY 列表收成固定行数的像素中心宽高。"""
    out = torch.zeros(batch_size, max_det, 6, device=device, dtype=dtype)
    for b, pred in enumerate(outputs):
        if pred is None or pred.numel() == 0:
            continue
        n = min(int(pred.shape[0]), max_det)
        out[b, :n, :4] = xyxy_pixels_to_cxcywh(pred[:n, :4])
        out[b, :n, 4] = pred[:n, 4]
        out[b, :n, 5] = pred[:n, 5]
    return out


def postprocess_detections(
    raw: torch.Tensor,
    max_det: int,
    nc: int,
    nms: bool,
    conf_thres: float,
    nms_iou: float,
    multi_label: bool = True,
) -> torch.Tensor:
    """把检测头输出收成固定行数的像素框。

    Args:
        raw: 检测头输出，通道在中间。
        max_det: 每张图最多保留的框数。
        nc: 类别数。
        nms: 为真时走官方 NMS，不先做 top-k。为假时只做 top-k。
        conf_thres: 置信度下限。
        nms_iou: NMS 的 IoU 阈值。
        multi_label: 一个框可否同时属于多个类别。

    Returns:
        每行是像素 cxcywh、置信度、类别 id。

    Note:
        官方 NMS 的超时上限设得很大。超时后它会跳过当前 batch 后面的图，那些图会变成没有框。
    """
    max_det = int(max_det)
    if not nms:
        return Detect.postprocess(raw.permute(0, 2, 1), max_det, nc)

    outputs = non_max_suppression(
        raw,
        conf_thres=float(conf_thres),
        iou_thres=float(nms_iou),
        nc=int(nc),
        multi_label=bool(multi_label),
        max_det=max_det,
        in_place=False,
        max_time_img=1.0e6,
    )
    return _official_nms_to_padded_cxcywh(
        outputs,
        batch_size=int(raw.shape[0]),
        max_det=max_det,
        device=raw.device,
        dtype=raw.dtype,
    )


class ObjectDetectDataset(BaseDataset):
    """一行图像配一份 YOLO 检测标签，返回 (net_in, net_out)。

    没有标签列时只返回图像。训练变换可以先把标签和缩放图缓存在数据集上。

    Methods:
        __getitem__: 按下标取一张图和检测框。
        prepare_label_cache: 把图像路径和 YOLO 标签读进内存。
        prepare_train_cache: 准备标签缓存和训练图像缓冲。
        reorder_samples: 按给定顺序重排样本。
        load_raw: 从缓冲取缩放图、类别和像素框。
        get_collate_fn_for_dataloader: 给每个框写上 batch 内的图像序号。
        read_yolo_detection_labels: 从 YOLO txt 读出类别和归一化框。
        convert_bboxes_from_cxcywh_relative_to_xyxy_absolute: 归一化中心宽高转成像素 XYXY。
        convert_cxcywh_relative_to_absolute: 归一化中心宽高转成像素中心宽高。
        convert_cxcywh_to_xyxy_absolute: 像素中心宽高转成像素 XYXY。
        convert_img_from_tensor_to_numpy: 把张量转成 BGR 数组，供可视化。
        draw_target_and_predict_label_on_numpy: 左边画预测框，右边画真值框。
        draw_label_on_numpy: 在图像上画像素 XYXY 框和类别文字。

    Attributes:
        map_class_id_to_class_name: 绘图用的类别 id 到名称。
        norm_mean: 可视化反归一化用的均值。None 表示不按均值方差还原。
        norm_std: 与 norm_mean 对应的方差。
        batch_size: 用来估算训练图像缓冲能放多少张。
        image_channels: 读图通道数。1 为灰度，否则为彩色。
        ims: 训练缓冲里的缩放图。未缓存的位置为 None。
        buffer: 缓冲中的样本下标。超出 max_buffer 时丢掉最早的一张。
        max_buffer: 缓冲最多保留的图像张数。

    Note:
        key_map 默认把 path_img 映成 img_path，把 path_label_detect_yolo 映成 object_label_path。
        没有 object_label_path 列时不读标签。
        load_raw 须在 prepare_train_cache 之后调用。
        标签是 YOLO txt 的归一化中心宽高。路径为空、文件不存在或文件为空时当作没有目标。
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

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: csv_paths 为空。
            ValueError: 表头重复。
            ValueError: key_map 指向的表头不存在。
        """
        super().__init__(csv_paths=csv_paths, key_map=key_map, transform=transform)
        self.map_class_id_to_class_name = map_class_id_to_class_name
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.batch_size = int(batch_size)
        self.image_channels = 3
        self._has_label = "object_label_path" in self.sample_path_table.columns
        self._img_paths: list[str] | None = None
        self._labels: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.ims: list[np.ndarray | None] | None = None
        self._im_hw: list[tuple[int, int] | None] | None = None
        self.buffer: list[int] = []
        self.max_buffer = 0
        self._cache_imgsz = 0
        if self.transform is not None and getattr(self.transform, "reads_dataset", False):
            self.transform.bind(self)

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

    def reorder_samples(self, order: Sequence[int]) -> None:
        """按给定顺序重排样本、标签和图像缓冲。

        Args:
            order: 新的样本下标。验证时按宽高比排序，同一 batch 才能堆成同一形状。
        """
        order_list = [int(i) for i in order]
        self.sample_path_table = self.sample_path_table.iloc[order_list].reset_index(drop=True)
        if self._img_paths is not None:
            self._img_paths = [self._img_paths[i] for i in order_list]
        if self._labels is not None:
            self._labels = [self._labels[i] for i in order_list]
        if self.ims is not None:
            self.ims = [self.ims[i] for i in order_list]
        if self._im_hw is not None:
            self._im_hw = [self._im_hw[i] for i in order_list]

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

    @staticmethod
    def get_collate_fn_for_dataloader():
        """返回 DataLoader 的 collate_fn。

        Returns:
            把一批 (net_in, net_out) 收成两个元组的函数。
            有框时给每个框写上它在 batch 里的图像序号。
        """

        def collate_fn(x):
            net_in_tuple, net_out_tuple = list(zip(*x))
            net_in_list: list[Dict[str, Any]] = []
            net_out_list: list[Dict[str, Any]] = []
            for i, (ni0, no0) in enumerate(zip(net_in_tuple, net_out_tuple)):
                ni = prepare_net_in_sample(ni0)
                if not no0:
                    net_in_list.append(ni)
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
                    net_in_list.append(ni)
                    net_out_list.append(no)
                    continue
                device = boxes.device if hasattr(boxes, "device") else torch.device("cpu")
                no["batch_idx"] = torch.full(
                    (n,), float(i), device=device, dtype=torch.float32
                )
                net_in_list.append(ni)
                net_out_list.append(no)
            return (tuple(net_in_list), tuple(net_out_list))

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
        abs_cxcywh = ObjectDetectDataset.convert_cxcywh_relative_to_absolute(
            bboxes_rel, img_shape
        )
        return ObjectDetectDataset.convert_cxcywh_to_xyxy_absolute(abs_cxcywh)

    @staticmethod
    def convert_cxcywh_relative_to_absolute(
        bboxes_rel: np.ndarray, img_shape: tuple
    ) -> np.ndarray:
        """把归一化中心宽高转成像素中心宽高。

        Args:
            bboxes_rel: 每行是 cx、cy、w、h，相对图像宽高。
            img_shape: 图像高和宽。

        Returns:
            像素中心宽高。
        """
        H, W = img_shape[0], img_shape[1]
        scale = np.array([W, H, W, H], dtype=np.float32)
        return np.asarray(bboxes_rel, dtype=np.float32) * scale

    @staticmethod
    def convert_cxcywh_to_xyxy_absolute(bboxes_abs_cxcywh: np.ndarray) -> np.ndarray:
        """把像素中心宽高转成像素 XYXY。

        Args:
            bboxes_abs_cxcywh: 每行是 cx、cy、w、h，单位是像素。

        Returns:
            每行是 x1、y1、x2、y2。
        """
        t = np.asarray(bboxes_abs_cxcywh, dtype=np.float32)
        x_c, y_c, bw, bh = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
        x1 = x_c - bw / 2
        y1 = y_c - bh / 2
        x2 = x_c + bw / 2
        y2 = y_c + bh / 2
        return np.column_stack((x1, y1, x2, y2))

    def convert_img_from_tensor_to_numpy(self, img: torch.Tensor) -> np.ndarray:
        """把张量转成 BGR 数组，供可视化。

        Args:
            img: (C, H, W) 张量。

        Returns:
            BGR uint8 数组。

        Note:
            值在 [0, 1] 或 [0, 255] 时按该范围还原。否则用 norm_mean、norm_std 反归一化。
        """
        img = img.detach().cpu()
        img_min = img.min().item()
        img_max = img.max().item()
        # 按数值范围区分 [0, 1]、[0, 255] 和已经做过均值方差的张量。
        if img_min >= 0 and img_max <= 1.0:
            img_clamped = torch.clamp(img, 0, 1)
        elif img_min >= 0 and img_max <= 255:
            img_clamped = torch.clamp(img, 0, 255) / 255.0
        else:
            if self.norm_mean is not None and self.norm_std is not None:
                mean = torch.tensor(self.norm_mean).view(3, 1, 1)
                std = torch.tensor(self.norm_std).view(3, 1, 1)
                img = img * std + mean
            img_clamped = torch.clamp(img, 0, 1)

        img_uint8 = (img_clamped * 255).to(torch.uint8)
        return convert_img_from_tensor_to_numpy_uint8(img_uint8)

    @staticmethod
    def draw_target_and_predict_label_on_numpy(
        image: np.ndarray,
        bboxes_pred: np.ndarray,
        classes_pred: np.ndarray,
        bboxes_gt: np.ndarray,
        classes_gt: np.ndarray,
        class_names: Optional[Dict[int, str]] = None,
        pred_scores: Optional[np.ndarray] = None,
        match_by_iou: bool = True,
        iou_match_threshold: float = 0.5,
        color_match: Tuple[int, int, int] = (80, 240, 120),
        color_mismatch: Tuple[int, int, int] = (30, 30, 210),
        color_pred: Tuple[int, int, int] = (0, 140, 255),
        color_gt: Tuple[int, int, int] = (80, 240, 120),
        gap_px: int = 3,
        gap_color: Tuple[int, int, int] = (0, 0, 0),
        thickness: int = 2,
        cached_match: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """左边画预测框，右边画真值框，再拼成一张图。

        按类别和 IoU 贪心匹配时，配上的框用 color_match，其余用 color_mismatch。
        有置信度时，预测框按分数从高到低匹配。不匹配时左右各用一种颜色。

        Args:
            image: BGR 图像。函数不改这张图。
            bboxes_pred: 预测框，像素 XYXY。
            classes_pred: 预测类别。
            bboxes_gt: 真值框，像素 XYXY。
            classes_gt: 真值类别。
            class_names: 类别 id 到名称。
            pred_scores: 与预测框等长的置信度。
            match_by_iou: 是否按 IoU 和类别着色。
            iou_match_threshold: IoU 阈值。
            color_match: 匹配上的框的颜色。
            color_mismatch: 没匹配上的框的颜色。
            color_pred: 不做匹配时左侧的颜色。
            color_gt: 不做匹配时右侧的颜色。
            gap_px: 左右图之间的分隔宽度。
            gap_color: 分隔条颜色。
            thickness: 线宽。
            cached_match: 已经算好的匹配结果。有值时不再重算。

        Returns:
            左右拼接后的 BGR 图像。右侧尺寸不同时先缩放到与左侧一致。
        """
        left = image.copy()
        right = image.copy()
        bboxes_pred = np.asarray(bboxes_pred, dtype=np.float32).reshape(-1, 4)
        classes_pred = np.asarray(classes_pred).reshape(-1)
        bboxes_gt = np.asarray(bboxes_gt, dtype=np.float32).reshape(-1, 4)
        classes_gt = np.asarray(classes_gt).reshape(-1)
        n_p, n_g = bboxes_pred.shape[0], bboxes_gt.shape[0]

        if match_by_iou:
            ObjectDetectDataset._paint_iou_sides(
                left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
                n_p, n_g, class_names, pred_scores, iou_match_threshold,
                color_match, color_mismatch, color_pred, color_gt, thickness, cached_match,
            )
        else:
            ObjectDetectDataset._paint_plain_sides(
                left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
                class_names, pred_scores, color_pred, color_gt, thickness,
            )
        return ObjectDetectDataset._join_side_by_side(left, right, gap_px, gap_color)

    @staticmethod
    def draw_label_on_numpy(
        image: np.ndarray,
        bboxes: np.ndarray,
        classes: np.ndarray,
        class_names: Optional[Dict[int, str]] = None,
        colors: Optional[List[Tuple[int, int, int]]] = [(0, 255, 0)],
        thickness: int = 2,
        scores: Optional[np.ndarray] = None,
        box_colors: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """在图像上画像素 XYXY 框和类别文字。

        Args:
            image: BGR 图像。函数会直接改这张图。
            bboxes: 每行是 x1、y1、x2、y2，单位是像素。
            classes: 与框一一对应的类别 id。
            class_names: 类别 id 到名称。空则用类别数字。
            colors: BGR 颜色。多于一种时按类别轮换。
            thickness: 线宽。
            scores: 与框一一对应的置信度，写在名称后面。
            box_colors: 逐框 BGR。有值时优先于 colors。

        Returns:
            画完的图像，就是传入的那一张。
        """
        h_img, w_img = image.shape[:2]

        if colors is None:
            colors = [(0, 255, 0)]

        for i, (bbox, cls_id) in enumerate(zip(bboxes, classes)):
            ObjectDetectDataset._draw_one_xyxy(
                image, bbox, cls_id, i, class_names, colors, thickness, scores, box_colors,
                h_img, w_img,
            )
        return image


    def _item_without_label(self, img_path: str):
        """没有标签时只返回图像。"""
        img_np, img_shape = read_img(img_path, None)
        img_tv = tv_tensors.Image(
            convert_img_from_numpy_to_tensor_uint8(img_np)
        )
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

    def _item_from_disk(self, index: int, img_path: str):
        """从磁盘读图和 YOLO 标签，再交给 transform。"""
        img_np, img_shape = read_img(img_path, None)
        img_tv = tv_tensors.Image(
            convert_img_from_numpy_to_tensor_uint8(img_np)
        )
        object_label_path = str(
            self.sample_path_table["object_label_path"].iloc[index]
        )
        cls, bboxes_cxcywh_rel = ObjectDetectDataset.read_yolo_detection_labels(
            object_label_path
        )
        bboxes_abs_xyxy = (
            ObjectDetectDataset.convert_bboxes_from_cxcywh_relative_to_xyxy_absolute(
                bboxes_cxcywh_rel, img_shape
            )
        )
        cls_tensor = torch.from_numpy(cls)
        bboxes_tv = tv_tensors.BoundingBoxes(
            torch.from_numpy(bboxes_abs_xyxy.astype(np.float32, copy=False)),
            format="XYXY",
            canvas_size=(img_shape[0], img_shape[1]),
        )

        net_in: Dict[str, Any] = {
            "img_path": img_path,
            "img_shape": img_shape,
        }
        target = {"cls": cls_tensor, "bboxes": bboxes_tv}
        if self.transform:
            img_tv_transformed, t = self.transform(img_tv, target)
            cls_tensor_transformed = t["cls"]
            bboxes_tv_transformed = t["bboxes"]
        else:
            img_tv_transformed = img_tv
            cls_tensor_transformed = cls_tensor
            bboxes_tv_transformed = bboxes_tv

        net_in["img_tv_transformed"] = img_tv_transformed
        net_out = {
            "cls_np": cls,
            "bboxes_cxcywh_rel_np": bboxes_cxcywh_rel,
            "cls_tv_transformed": cls_tensor_transformed,
            "bboxes_xyxy_abs_tv_transformed": bboxes_tv_transformed,
        }
        return net_in, net_out


    @staticmethod
    def _paint_iou_sides(
        left,
        right,
        bboxes_pred,
        classes_pred,
        bboxes_gt,
        classes_gt,
        n_p,
        n_g,
        class_names,
        pred_scores,
        iou_match_threshold,
        color_match,
        color_mismatch,
        color_pred,
        color_gt,
        thickness,
        cached_match,
    ):
        """按 IoU 匹配结果把预测画在左侧、真值画在右侧。"""
        pred_colors, gt_colors = ObjectDetectDataset._iou_box_colors(
            bboxes_pred, classes_pred, bboxes_gt, classes_gt, n_p, n_g,
            pred_scores, iou_match_threshold, color_match, color_mismatch, cached_match,
        )
        ObjectDetectDataset.draw_label_on_numpy(
            left,
            bboxes_pred,
            classes_pred,
            class_names=class_names,
            colors=[color_pred],
            thickness=thickness,
            scores=pred_scores,
            box_colors=pred_colors,
        )
        ObjectDetectDataset.draw_label_on_numpy(
            right,
            bboxes_gt,
            classes_gt,
            class_names=class_names,
            colors=[color_gt],
            thickness=thickness,
            scores=None,
            box_colors=gt_colors,
        )

    @staticmethod
    def _iou_box_colors(
        bboxes_pred, classes_pred, bboxes_gt, classes_gt, n_p, n_g,
        pred_scores, iou_match_threshold, color_match, color_mismatch, cached_match,
    ):
        """按 IoU 匹配结果给出预测框和真值框的颜色。"""
        if cached_match is not None:
            pred_ok, gt_ok = cached_match
        else:
            pred_order = None
            if pred_scores is not None and n_p > 0:
                pred_order = np.argsort(-np.asarray(pred_scores, dtype=np.float32))
            pred_ok, gt_ok = greedy_match_pred_gt_iou(
                bboxes_pred, classes_pred, bboxes_gt, classes_gt,
                float(iou_match_threshold), pred_order=pred_order,
            )
        cm = np.array(color_match, dtype=np.uint8)
        mismatch = np.array(color_mismatch, dtype=np.uint8)
        pred_colors = np.tile(mismatch, (max(n_p, 1), 1))[:n_p] if n_p else np.zeros((0, 3), dtype=np.uint8)
        gt_colors = np.tile(mismatch, (max(n_g, 1), 1))[:n_g] if n_g else np.zeros((0, 3), dtype=np.uint8)
        if n_p:
            pred_colors[pred_ok] = cm
        if n_g:
            gt_colors[gt_ok] = cm
        return pred_colors, gt_colors

    @staticmethod
    def _paint_plain_sides(
        left, right, bboxes_pred, classes_pred, bboxes_gt, classes_gt,
        class_names, pred_scores, color_pred, color_gt, thickness,
    ):
        """不按匹配结果着色，左侧画预测，右侧画真值。"""
        ObjectDetectDataset.draw_label_on_numpy(
            left, bboxes_pred, classes_pred, class_names=class_names,
            colors=[color_pred], thickness=thickness, scores=pred_scores,
        )
        ObjectDetectDataset.draw_label_on_numpy(
            right, bboxes_gt, classes_gt, class_names=class_names,
            colors=[color_gt], thickness=thickness, scores=None,
        )

    @staticmethod
    def _join_side_by_side(left, right, gap_px, gap_color):
        """左右拼图。右侧尺寸不同时先缩放到左侧。"""
        h, wl = left.shape[:2]
        hr, wr = right.shape[:2]
        if (h, wl) != (hr, wr):
            right = cv2.resize(right, (wl, h), interpolation=cv2.INTER_LINEAR)
        sep = np.full((h, max(gap_px, 0), 3), np.asarray(gap_color, dtype=np.uint8), dtype=np.uint8)
        return np.hstack([left, sep, right])


    @staticmethod
    def _draw_one_xyxy(
        image, bbox, cls_id, i, class_names, colors, thickness, scores, box_colors, h_img, w_img,
    ):
        """在图上画一个像素 XYXY 框和类别文字。"""
        x1, y1, x2, y2 = (float(bbox[j]) for j in range(4))
        x1 = int(round(max(0, min(x1, w_img - 1))))
        x2 = int(round(max(0, min(x2, w_img - 1))))
        y1 = int(round(max(0, min(y1, h_img - 1))))
        y2 = int(round(max(0, min(y2, h_img - 1))))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if box_colors is not None and i < box_colors.shape[0]:
            color = (int(box_colors[i, 0]), int(box_colors[i, 1]), int(box_colors[i, 2]))
        elif len(colors) > 1:
            color = colors[cls_id % len(colors)]
        else:
            color = colors[0]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = f"Class: {cls_id}"
        if class_names and cls_id in class_names:
            label = class_names[cls_id]
        if scores is not None and i < len(scores):
            label = f"{label} {float(scores[i]):.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
        cv2.rectangle(image, (x1, y1 - text_size[1] - 10), (x1 + text_size[0], y1), color, -1)
        # 浅色底用深字，深色底用浅字。
        luminance = 0.114 * float(color[0]) + 0.587 * float(color[1]) + 0.299 * float(color[2])
        text_color = (20, 20, 20) if luminance >= 150 else (245, 245, 245)
        cv2.putText(image, label, (x1, y1 - 5), font, font_scale, text_color, 1, cv2.LINE_AA)
