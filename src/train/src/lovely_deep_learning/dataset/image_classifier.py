# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/16
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按框裁剪的图像分类数据集。整张图是 cx、cy 为 0.5 且 w、h 为 1 的框。
"""

import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from torchvision import tv_tensors

from ..utils import image as image_ops
from ..utils.batch import collate_stacked_net_in
from ..utils.image import (
    convert_img_from_numpy_to_tensor_uint8,
    image_file_wh,
    read_rgb_tensor,
)
from ..utils.sample_filter import (
    filter_box_geometry,
    filter_class_groups,
    normalize_class_name_map,
    normalized_box_mask,
    parse_class_groups,
    require_merged_samples,
)
from .base import BaseDataset
from .image import ImageDataset
from .table_cache import (
    TABLE_CACHE_VERSION,
    build_table_cache_spec,
    load_table_cache,
    save_table_cache,
    table_cache_hash,
    table_cache_path,
)

logger = logging.getLogger(__name__)

_BOX_COLUMNS = ("cx", "cy", "w", "h", "img_w", "img_h")
_EXAMPLE_LIMIT = 3


class ImageClassifierDataset(ImageDataset):
    """一行一个框，返回 (net_in, net_out)。整张图写成 cx=cy=0.5、w=h=1。

    建表时先删掉无效行，再按 class_groups 改写类别，然后丢掉无效框或短边过小的框。
    background_ratio 大于 0 时，背景行追加在正样本后面。

    Methods:
        __getitem__: 按该行的框裁图，返回 (net_in, net_out)。
        refresh_sample_path_table: 重抽表尾背景行。正样本行和表长度不变。
        get_collate_fn_for_dataloader: 把一批图像堆成 ``[B, C, H, W]``。有标签时 class_id 为 long。
        class_name_for_id: 返回绘图用的类别名称。
        draw_target_and_predict_label_on_numpy: 在图像顶部写下真值和预测。
        draw_label_on_numpy: 在指定位置写一行类别文字。

    Attributes:
        map_class_id_to_class_name: 绘图用的训练 id 到名称，不参与筛样本。
            有类别列时按筛选结果生成。没有类别列时使用构造参数。
        class_groups: None 表示不按类别筛选。否则键是训练 id，值是要合并进来的原始 class_id。
        background_id: class_groups 里值为 background 的训练 id。
        box_scale: 裁剪前按中心外扩的倍数。缩放交给外部 transform。
        min_side_px: 短边小于该像素的框丢掉。0 表示不按短边筛选。
        background_ratio: 相对正样本数的背景块比例。0 表示不追加。
        background_iou: 背景块外扩后与禁区的重叠达到该值则重抽。范围 [0, 1]。
        kept_image_paths: 保留的正样本框所属图像。
        cache_labels: 为 True 时读写分类样本表 cache。
        cache_dir: cache 目录。None 表示使用默认目录。

    Note:
        带标签的表使用 DEFAULT_KEY_MAP，预测表使用 PREDICT_KEY_MAP。
        分组里某个原始 id 在当前 CSV 中没有行时写警告日志。筛选后某个训练 id 没有样本时只警告。
        检查图像时只读文件头，并按 EXIF 交换宽高。
        背景行数是正样本数乘 background_ratio 后四舍五入。禁区使用类别过滤前、落在图内的全部归一化框。
        cache_labels 为 True 时，筛完的正样本表写到 cache 目录。CSV 内容和建表参数的 hash 一致则直接装表，
        跳过读 CSV、读图像文件头、改类别和筛框。背景行不进 cache。图像同名替换不会使 cache 失效。
        分类可视化回调固定调用 ``class_name_for_id`` 和
        ``draw_target_and_predict_label_on_numpy``。测试写混淆矩阵时读取
        ``map_class_id_to_class_name``。结果表扩列读取 ``sample_path_table``、
        ``csv_paths`` 和 ``key_map``。
    """

    DEFAULT_KEY_MAP = {
        "img_path": "path_img",
        "class_name": "class_name",
        "class_id": "class_id",
        "cx": "cx",
        "cy": "cy",
        "w": "w",
        "h": "h",
        "img_w": "img_w",
        "img_h": "img_h",
    }
    PREDICT_KEY_MAP = {
        "img_path": "path_img",
        "cx": "cx",
        "cy": "cy",
        "w": "w",
        "h": "h",
        "img_w": "img_w",
        "img_h": "img_h",
    }
    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)
    BACKGROUND_NAME = "background"
    _BACKGROUND_ATTEMPTS = 128

    def __init__(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        transform: Optional[Callable] = None,
        norm_mean: Optional[Sequence[float]] = _IMAGENET_MEAN,
        norm_std: Optional[Sequence[float]] = _IMAGENET_STD,
        box_scale: float = 1.0,
        min_side_px: float = 16.0,
        class_groups: Optional[Dict[Any, Any]] = None,
        background_ratio: float = 0.0,
        background_iou: float = 0.3,
        map_class_id_to_class_name: Optional[Dict[Any, str]] = None,
        cache_labels: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """读入框表，筛选后再按比例准备背景块。

        Args:
            csv_paths: 至少一张已存在的 CSV。约定同 BaseDataset。
            key_map: 键是读入后的列名，值是 CSV 表头。必须传入，且能映出框列。
            transform: 作用于裁剪后图像的变换。None 表示不变换。
            norm_mean: 与训练时 Normalize 一致的均值，供反归一化。省略时使用 ImageNet 常数。
                None 表示跳过均值方差反归一化。
            norm_std: 与 norm_mean 对应的方差。
            box_scale: 裁剪前按中心外扩的倍数，须为正数。
            min_side_px: 短边小于该像素的框丢掉。0 表示不按短边筛选。
            class_groups: {训练 id: [原始 class_id, ...]}。None 表示全部训练。
                值为 background 的项没有 CSV 行，background_ratio 大于 0 时用来抽背景块。
            background_ratio: 相对正样本数的背景块比例。0 表示不抽。
                大于 0 时 class_groups 里须有 background。
            background_iou: 外扩后的背景块与禁区的 IoU，或二者互相盖住的比例，达到该值则重抽。范围 [0, 1]。
            map_class_id_to_class_name: 训练 id 到绘图名称。有类别列时忽略，名称按筛选结果生成。
                没有类别列时使用这份映射；None 表示空映射。
            cache_labels: 为 True 时读写分类样本表 cache。False 时每次现场建表。
            cache_dir: cache 目录。None 时使用 ``cache/image_classifier``。

        Raises:
            FileNotFoundError: CSV 不存在。
            ValueError: key_map 为空。
            ValueError: csv_paths 为空。
            ValueError: background_ratio 为负。
            ValueError: background_iou 不在 [0, 1]。
            ValueError: box_scale 非正。
            ValueError: min_side_px 为负。
            ValueError: key_map 指向的表头不存在。
            ValueError: 缺少框列。
            ValueError: 表为空。
            ValueError: class_id 全空。
            ValueError: 有类别却没有 class_name。
            ValueError: 图像全部解不开。
            ValueError: 删完没有样本。
            ValueError: 筛完没有样本。
            ValueError: 没有类别列时 background_ratio 大于 0。
            ValueError: background_ratio 大于 0，但 class_groups 里没有 background。
        """
        self._init_filter_args(
            key_map,
            box_scale,
            min_side_px,
            background_ratio,
            background_iou,
        )
        self.cache_labels = bool(cache_labels)
        self.cache_dir = cache_dir
        self.class_groups, self.background_id = parse_class_groups(class_groups)
        self._given_class_names = normalize_class_name_map(map_class_id_to_class_name)
        self._n_positive = 0
        self._indexed_table: Optional[pd.DataFrame] = None
        self._path_buf: bytes = b""
        self._path_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self._boxes: np.ndarray = np.empty((0, 4), dtype=np.float32)
        self._class_ids: Optional[np.ndarray] = None
        self._class_name_vocab: tuple[Any, ...] = ()
        self._class_name_indices: Optional[np.ndarray] = None
        restored = self._try_restore_table_cache(
            csv_paths,
            key_map,
            transform,
            norm_mean,
            norm_std,
            map_class_id_to_class_name,
        )
        if restored:
            return
        self._build_from_csv(
            csv_paths,
            key_map,
            transform,
            norm_mean,
            norm_std,
        )
        self._save_table_cache(csv_paths, key_map, map_class_id_to_class_name)

    def __getitem__(self, index: int):
        """按下标裁一块。图像按 EXIF 转正后再裁。

        Args:
            index: 样本表中的行号。

        Returns:
            (net_in, net_out)。有类别列时 net_out 含 class_name 和 class_id。

        Raises:
            FileNotFoundError: 图像解不开。
        """
        if self._indexed_table is not self.sample_path_table:
            self._rebuild_row_index()
        n_rows = len(self._boxes)
        if index < 0:
            index += n_rows
        if index < 0 or index >= n_rows:
            raise IndexError(f"index {index} out of range for dataset of size {n_rows}")

        start = int(self._path_offsets[index])
        end = int(self._path_offsets[index + 1])
        img_path = self._path_buf[start:end].decode("utf-8")

        img_tensor = read_rgb_tensor(img_path)
        if img_tensor is None:
            raise FileNotFoundError(f"图像解不开：{img_path}")
        img_shape = (int(img_tensor.shape[1]), int(img_tensor.shape[2]), int(img_tensor.shape[0]))
        cx, cy, w, h = self._boxes[index]
        crop = image_ops.crop_cxcywh_tensor(
            img_tensor,
            float(cx),
            float(cy),
            float(w),
            float(h),
            self.box_scale,
        )
        if self._has_label and self._class_ids is not None and self._class_name_indices is not None:
            class_id = int(self._class_ids[index])
            class_name = self._class_name_vocab[int(self._class_name_indices[index])]
        else:
            class_name = None
            class_id = None
        return self._pack_crop(img_path, img_shape, crop, class_name, class_id)

    def refresh_sample_path_table(self) -> None:
        """重抽表尾背景行。正样本行和表长度不变。

        行数是正样本数乘 background_ratio 后四舍五入。不足 0.5 时不追加。
        """
        if self._n_positive <= 0 or self.background_ratio <= 0:
            return
        count = int(self._n_positive * self.background_ratio + 0.5)
        if count <= 0:
            return
        positives = self.sample_path_table.iloc[: self._n_positive].copy()
        extra = pd.DataFrame(self._background_records(count), columns=positives.columns)
        self.sample_path_table = pd.concat([positives, extra], ignore_index=True)
        self._rebuild_row_index()

    def _rebuild_row_index(self) -> None:
        """把 sample_path_table 压成连续字节缓冲与纯 numpy 列，避免多进程 fork COW 和 iloc 开销。"""
        table = self.sample_path_table
        encoded = [str(p).encode("utf-8") for p in table["img_path"].tolist()]
        lengths = np.fromiter((len(b) for b in encoded), dtype=np.int64, count=len(encoded))
        offsets = np.empty(len(encoded) + 1, dtype=np.int64)
        offsets[0] = 0
        if len(lengths):
            np.cumsum(lengths, out=offsets[1:])
        self._path_buf = b"".join(encoded)
        self._path_offsets = offsets
        self._boxes = table[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float32, copy=True)
        if self._has_label:
            self._class_ids = table["class_id"].to_numpy(dtype=np.int64, copy=True)
            codes, uniques = pd.factorize(table["class_name"], sort=False, use_na_sentinel=False)
            self._class_name_vocab = tuple(uniques.tolist())
            self._class_name_indices = codes.astype(np.int32, copy=False)
        else:
            self._class_ids = None
            self._class_name_vocab = ()
            self._class_name_indices = None
        self._indexed_table = table

    @staticmethod
    def get_collate_fn_for_dataloader():
        """返回 DataLoader 的 collate_fn。

        Returns:
            把一批 (net_in, net_out) 收成批次的函数。``net_in["img"]`` 是
            ``[B, C, H, W]``，路径和原图尺寸是列表。有 class_id 时它是 long 张量。
            没有标签时第二项为空字典。
        """

        def collate_fn(samples):
            net_in = collate_stacked_net_in(samples)
            net_out_tuple = tuple(no for _, no in samples)
            if not net_out_tuple or all(not no for no in net_out_tuple):
                return net_in, {}
            if "class_id" not in net_out_tuple[0]:
                return net_in, {}
            return net_in, {
                "class_id": torch.tensor(
                    [no["class_id"] for no in net_out_tuple], dtype=torch.long
                ),
                "class_name": [no["class_name"] for no in net_out_tuple],
            }

        return collate_fn

    def class_name_for_id(self, class_id: int) -> str:
        """返回绘图用的类别名称。

        Args:
            class_id: 训练 id。

        Returns:
            映射中的名称。没有该 id 时返回 id 的字符串。
        """
        return str(self.map_class_id_to_class_name.get(int(class_id), class_id))

    def draw_target_and_predict_label_on_numpy(
        self,
        img: np.ndarray,
        class_name: Optional[str] = None,
        class_id: Optional[int] = None,
        class_name_pred: Optional[str] = None,
        class_id_pred: Optional[int] = None,
        class_id_conf: Optional[float] = None,
    ):
        """在图像顶部写下真值和预测。类别一致为绿色，不一致为红色。

        Args:
            img: BGR 图像。
            class_name: 真值名称。
            class_id: 真值 id。
            class_name_pred: 预测名称。
            class_id_pred: 预测 id。
            class_id_conf: 预测置信度。

        Returns:
            写上文字后的图像。
        """
        return image_ops.draw_target_and_predict_label_on_numpy(
            img,
            class_name,
            class_id,
            class_name_pred,
            class_id_pred,
            class_id_conf,
        )

    def draw_label_on_numpy(
        self,
        img: np.ndarray,
        class_name: Optional[str] = "",
        class_id: Optional[int] = None,
        class_id_conf: Optional[float] = None,
        color=(0, 255, 0),
        pos=(5, 15),
        font_scale=0.5,
        font=None,
    ):
        """在指定位置写一行类别文字。有置信度时当作预测，否则当作真值。

        Args:
            img: BGR 图像。
            class_name: 类别名称。
            class_id: 类别 id。
            class_id_conf: 置信度。有值时这行当作预测。
            color: 文字颜色。
            pos: 文字左下角位置。
            font_scale: 字号。
            font: 字体。空则使用默认字体。

        Returns:
            写上文字后的图像。
        """
        extra = {} if font is None else {"font": font}
        return image_ops.draw_label_on_numpy(
            img,
            class_name,
            class_id,
            class_id_conf,
            color=color,
            pos=pos,
            font_scale=font_scale,
            **extra,
        )


    def _init_filter_args(
        self,
        key_map: Dict[str, str],
        box_scale: float,
        min_side_px: float,
        background_ratio: float,
        background_iou: float,
    ) -> None:
        """检查并保存筛框、裁剪和背景参数。"""
        if not key_map:
            raise ValueError("key_map 必须传入")
        if background_ratio < 0:
            raise ValueError(f"background_ratio 不能为负，收到 {background_ratio}")
        if not 0.0 <= background_iou <= 1.0:
            raise ValueError(f"background_iou 须在 [0, 1]，收到 {background_iou}")
        if box_scale <= 0:
            raise ValueError(f"box_scale 须为正数，收到 {box_scale}")
        if min_side_px < 0:
            raise ValueError(f"min_side_px 不能为负，收到 {min_side_px}")
        self.background_ratio = float(background_ratio)
        self.background_iou = float(background_iou)
        self.box_scale = float(box_scale)
        self.min_side_px = float(min_side_px)

    def _try_restore_table_cache(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        transform: Optional[Callable],
        norm_mean: Optional[Sequence[float]],
        norm_std: Optional[Sequence[float]],
        map_class_id_to_class_name: Optional[Dict[Any, str]],
    ) -> bool:
        """cache 命中时恢复正样本表。未命中返回 False。"""
        if not self.cache_labels:
            return False
        cache_hash, cache_file = self._table_cache_location(
            csv_paths, key_map, map_class_id_to_class_name
        )
        payload = load_table_cache(cache_file, cache_hash)
        if payload is None:
            return False
        if self.background_ratio > 0 and "background_index" not in payload:
            return False
        self._restore_table_cache(
            csv_paths, key_map, transform, norm_mean, norm_std, payload
        )
        logger.info("已加载分类样本表 cache：%s", cache_file)
        return True

    def _restore_table_cache(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        transform: Optional[Callable],
        norm_mean: Optional[Sequence[float]],
        norm_std: Optional[Sequence[float]],
        payload: Dict[str, Any],
    ) -> None:
        """用 cache 内容初始化样本表，需要时再抽背景。"""
        positive_table = payload["positive_table"].copy()
        super().__init__(
            csv_paths=csv_paths,
            key_map=key_map,
            transform=transform,
            norm_mean=norm_mean,
            norm_std=norm_std,
            sample_path_table=positive_table,
        )
        self._has_label = bool(payload["has_label"])
        self.map_class_id_to_class_name = dict(payload["class_map"])
        self._n_positive = int(payload["n_positive"])
        self.kept_image_paths = set(payload["kept_image_paths"])
        if self.background_ratio > 0:
            self._restore_background_index(payload["background_index"])
            self.refresh_sample_path_table()
        else:
            self._rebuild_row_index()

    def _build_from_csv(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        transform: Optional[Callable],
        norm_mean: Optional[Sequence[float]],
        norm_std: Optional[Sequence[float]],
    ) -> None:
        """按 CSV 现场建表、改类别并筛框。"""
        self._validate_csvs(csv_paths, key_map)
        super().__init__(
            csv_paths=csv_paths,
            key_map=key_map,
            transform=transform,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        self._has_label = "class_id" in self.sample_path_table.columns
        self.sample_path_table = self._build_table()
        raw = self.sample_path_table
        grouped = filter_class_groups(
            raw,
            self.class_groups,
            has_label=self._has_label,
            allow_background=True,
            background_id=self.background_id,
            background_name=self.BACKGROUND_NAME,
            given_class_names=self._given_class_names,
        )
        self.sample_path_table = grouped.kept
        self.map_class_id_to_class_name = grouped.class_map
        self._prepare_boxes(raw)

    def _save_table_cache(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        map_class_id_to_class_name: Optional[Dict[Any, str]],
    ) -> None:
        """把筛完的正样本表写入 cache。关闭 cache 时直接返回。"""
        if not self.cache_labels:
            return
        cache_hash, cache_file = self._table_cache_location(
            csv_paths, key_map, map_class_id_to_class_name
        )
        payload: Dict[str, Any] = {
            "version": TABLE_CACHE_VERSION,
            "hash": cache_hash,
            "has_label": self._has_label,
            "class_map": dict(self.map_class_id_to_class_name),
            "positive_table": self.sample_path_table.iloc[: self._n_positive].copy(),
            "n_positive": self._n_positive,
            "kept_image_paths": sorted(self.kept_image_paths),
        }
        if self.background_ratio > 0:
            payload["background_index"] = self._background_index_payload()
        save_table_cache(cache_file, payload)

    def _table_cache_location(
        self,
        csv_paths: Sequence[Union[str, Path]],
        key_map: Dict[str, str],
        map_class_id_to_class_name: Optional[Dict[Any, str]],
    ) -> tuple[str, Path]:
        """计算当前 CSV 和建表参数对应的 hash 与 cache 路径。"""
        resolved = [Path(path).expanduser().resolve() for path in csv_paths]
        for path in resolved:
            if not path.is_file():
                raise FileNotFoundError(f"CSV 文件不存在：{path}")
        spec = build_table_cache_spec(
            resolved,
            self._table_cache_build_fields(key_map, map_class_id_to_class_name),
        )
        cache_hash = table_cache_hash(spec)
        return cache_hash, table_cache_path(cache_hash, self.cache_dir)

    def _table_cache_build_fields(
        self,
        key_map: Dict[str, str],
        map_class_id_to_class_name: Optional[Dict[Any, str]],
    ) -> Dict[str, Any]:
        """收集进入 cache hash 的建表参数。"""
        return {
            "key_map": dict(key_map),
            "class_groups": self.class_groups,
            "background_id": self.background_id,
            "min_side_px": self.min_side_px,
            "background_ratio": self.background_ratio,
            "background_iou": self.background_iou,
            "box_scale": self.box_scale,
            "map_class_id_to_class_name": map_class_id_to_class_name,
        }

    def _background_index_payload(self) -> Dict[str, Any]:
        """导出抽背景所需的禁区和正样本索引。"""
        return {
            "exclusion_boxes": self._exclusion_boxes,
            "positive_image_paths": list(self._positive_image_paths),
            "positive_wh": self._positive_wh,
            "row_template": self._row_template,
        }

    def _restore_background_index(self, payload: Dict[str, Any]) -> None:
        """从 cache 恢复抽背景所需的索引。"""
        self._exclusion_boxes = payload["exclusion_boxes"]
        self._positive_image_paths = list(payload["positive_image_paths"])
        self._positive_wh = payload["positive_wh"]
        self._row_template = payload["row_template"]

    @staticmethod
    def _validate_csvs(csv_paths: Sequence[Union[str, Path]], key_map: Dict[str, str]) -> None:
        """初始化前逐个检查 CSV 的表头和标签。不创建样本表。"""
        if not csv_paths:
            raise ValueError("csv_paths 不能为空")
        required = {"img_path", *_BOX_COLUMNS}
        rows = 0
        saw_class_id = False
        any_class_id = False
        missing_class_name = False
        for raw_path in csv_paths:
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"CSV 文件不存在：{path}")
            headers = BaseDataset.read_csv_fieldnames(path)
            missing_map = [csv_col for csv_col in key_map.values() if csv_col not in headers]
            if missing_map:
                raise ValueError(f"key_map 指向的表头不在 {path.name} 中：{missing_map}")
            columns = ImageClassifierDataset._mapped_columns(headers, key_map)
            missing = sorted(required - columns)
            if missing:
                raise ValueError(f"框级 CSV 缺少列 {missing}")
            frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
            rows += len(frame)
            if "class_id" not in columns:
                continue
            saw_class_id = True
            source = key_map.get("class_id", "class_id")
            if frame[source].astype(str).str.strip().ne("").any():
                any_class_id = True
            if "class_name" not in columns:
                missing_class_name = True
        if rows == 0:
            raise ValueError("校验后没有样本")
        if any_class_id and missing_class_name:
            raise ValueError("框级 CSV 缺少列 ['class_name']")
        if saw_class_id and not any_class_id:
            raise ValueError("class_id 列全为空")

    @staticmethod
    def _mapped_columns(headers: Sequence[str], key_map: Dict[str, str]) -> set[str]:
        """key_map 改名之后的列名。未出现在映射值里的表头保持原名。"""
        rename = {csv_col: inner for inner, csv_col in key_map.items()}
        return {rename.get(name, name) for name in headers}

    def _build_table(self) -> pd.DataFrame:
        """去掉路径空白，删除无效行，并按文件头改正图像宽高。"""
        frame = self.sample_path_table.copy()
        frame["img_path"] = frame["img_path"].map(lambda value: str(value).strip())
        bad_label = pd.Series(False, index=frame.index)
        if self._has_label:
            bad_label = ~frame["class_id"].astype(str).str.strip().str.isdigit()
        bad_box = pd.Series(False, index=frame.index)
        for name in _BOX_COLUMNS:
            bad_box = bad_box | pd.to_numeric(frame[name], errors="coerce").isna()
        self._warn_rows("class_id 无效，已删除", frame.loc[bad_label, "img_path"])
        self._warn_rows("框字段不是数字，已删除", frame.loc[bad_box, "img_path"])
        drop = bad_label | bad_box
        bad_images, resized = self._sync_image_wh(frame, drop)
        checked = int((~(bad_label | bad_box)).sum())
        if checked > 0 and len(bad_images) == checked:
            shown = "，".join(bad_images[:_EXAMPLE_LIMIT])
            raise ValueError(f"图像全部解不开。例如 {shown}")
        self._warn_rows("图像解不开，已删除", bad_images)
        self._warn_rows("图像宽高与 CSV 不一致，已改 img_w、img_h", resized)
        kept = frame.loc[~drop].reset_index(drop=True)
        if len(kept) == 0:
            raise ValueError("校验后没有样本")
        return kept

    @staticmethod
    def _warn_rows(reason: str, paths) -> None:
        """按原因汇总警告，最多带三条路径。"""
        items = [str(path) for path in paths]
        if not items:
            return
        shown = "，".join(items[:_EXAMPLE_LIMIT])
        logger.warning("%s：%d 行。例如 %s", reason, len(items), shown)

    @staticmethod
    def _sync_image_wh(frame: pd.DataFrame, drop: pd.Series) -> tuple[list[str], list[str]]:
        """按文件头删除打不开的图，并改正不一致的宽高。同一张图只读一次文件头。"""
        decoded: Dict[str, Optional[tuple[int, int]]] = {}
        bad_images: list[str] = []
        resized: list[str] = []
        for index in frame.index[~drop]:
            path = str(frame.at[index, "img_path"])
            if path not in decoded:
                decoded[path] = image_file_wh(path)
            size = decoded[path]
            if size is None:
                bad_images.append(path)
                drop.at[index] = True
                continue
            width, height = size
            if float(frame.at[index, "img_w"]) != width or float(frame.at[index, "img_h"]) != height:
                frame.at[index, "img_w"] = str(width)
                frame.at[index, "img_h"] = str(height)
                resized.append(path)
        return bad_images, resized

    def _prepare_boxes(self, raw) -> None:
        """按几何条件留行，再把背景行追加到表尾。"""
        geometry = filter_box_geometry(self.sample_path_table, self.min_side_px)
        if self._has_label and self.class_groups:
            require_merged_samples(geometry.kept, self.class_groups)
        if len(geometry.kept) == 0:
            raise ValueError("筛选后没有样本。检查 class_groups、min_side_px，以及框是否落在图内")
        self.sample_path_table = geometry.kept
        self._n_positive = len(geometry.kept)
        self.kept_image_paths = (
            set(geometry.kept["img_path"].astype(str)) if len(geometry.kept) else set()
        )
        self._append_background(raw)
        if self._indexed_table is not self.sample_path_table:
            self._rebuild_row_index()


    def _pack_crop(self, img_path, img_shape, crop, class_name, class_id):
        """把裁块收成 (net_in, net_out)。有类别时写入 class_name 和 class_id。"""
        if torch.is_tensor(crop):
            img_tv = tv_tensors.Image(crop)
        else:
            img_tv = tv_tensors.Image(convert_img_from_numpy_to_tensor_uint8(crop))
        if self.transform:
            img_tv = self.transform(img_tv)
        net_in = {
            "img_path": img_path,
            "img_shape": img_shape,
            "img_tv_transformed": img_tv,
        }
        net_out: Dict[str, Any] = {}
        if class_name is not None:
            net_out["class_name"] = class_name
            net_out["class_id"] = class_id
        return net_in, net_out


    def _append_background(self, raw) -> None:
        """按 background_ratio 把背景行追加到正样本后面。"""
        if not self._has_label:
            if self.background_ratio > 0:
                raise ValueError("没有类别列时不能抽背景，background_ratio 须为 0")
            return
        if self.background_ratio == 0:
            return
        if self.background_id is None:
            raise ValueError(
                f"background_ratio 为 {self.background_ratio}，但 class_groups 里没有 {self.BACKGROUND_NAME}"
            )
        self._build_background_index(raw)
        self.refresh_sample_path_table()

    def _build_background_index(self, raw) -> None:
        """用过滤前的有效框作禁区，并用留下的正样本记录背景尺寸和行模板。"""
        # 禁区用类别过滤前、落在图内的框。
        valid = raw.loc[normalized_box_mask(raw)]
        exclusion: Dict[str, np.ndarray] = {}
        for img_path, group in valid.groupby(valid["img_path"].astype(str), sort=False):
            boxes = group[["cx", "cy", "w", "h"]].astype(float).to_numpy(dtype=np.float32)
            exclusion[str(img_path)] = boxes
        self._exclusion_boxes = exclusion
        paths: list[str] = []
        sizes: Dict[str, np.ndarray] = {}
        templates: Dict[str, dict] = {}
        # 背景尺寸和行模板只用留下的正样本。
        filtered = self.sample_path_table
        grouped = filtered.groupby(filtered["img_path"].astype(str), sort=False)
        for img_path, group in grouped:
            key = str(img_path)
            paths.append(key)
            sizes[key] = group[["w", "h"]].astype(float).to_numpy(dtype=np.float32)
            templates[key] = group.iloc[0].to_dict()
        self._positive_image_paths = paths
        self._positive_wh = sizes
        self._row_template = templates

    def _background_records(self, count: int) -> list[dict]:
        """抽 count 条背景行，类别写成 background。"""
        columns = list(self.sample_path_table.columns)
        records = []
        for _ in range(count):
            img_path, cx, cy, box_w, box_h = self._sample_background_box()
            template = self._row_template[img_path]
            record = {column: template.get(column, "") for column in columns}
            record["img_path"] = img_path
            record["cx"] = cx
            record["cy"] = cy
            record["w"] = box_w
            record["h"] = box_h
            if "class_id" in record:
                record["class_id"] = int(self.background_id)
            if "class_name" in record:
                record["class_name"] = self.BACKGROUND_NAME
            records.append(record)
        return records

    def _sample_background_box(self):
        """从有正样本的图上抽一块，外扩后与禁区的重叠低于 background_iou。"""
        if not self._positive_image_paths:
            raise RuntimeError("没有可抽背景的图像")
        for _ in range(self._BACKGROUND_ATTEMPTS):
            img_path = random.choice(self._positive_image_paths)
            size = self._pick_background_size(img_path)
            if size is None:
                continue
            box_w, box_h = size
            scaled_w = box_w * self.box_scale
            scaled_h = box_h * self.box_scale
            cx = self._axis_center(scaled_w)
            cy = self._axis_center(scaled_h)
            zones = self._exclusion_boxes.get(img_path)
            if zones is None:
                overlap = 0.0
            else:
                # 重叠取 IoU、候选块被盖住的比例、禁区被盖住的比例三者的最大值。
                overlap = image_ops.max_overlap_cxcywh(cx, cy, scaled_w, scaled_h, zones)
            if overlap < self.background_iou:
                return img_path, cx, cy, box_w, box_h
        raise RuntimeError(
            f"尝试 {self._BACKGROUND_ATTEMPTS} 次仍无法裁出与禁区重叠低于 {self.background_iou} 的背景块"
        )

    def _pick_background_size(self, img_path: str) -> Optional[tuple[float, float]]:
        """从该图的正样本框里抽一个外扩后不会盖住整张图的宽高。没有则返回 None。"""
        sizes = self._positive_wh[img_path]
        indexes = list(range(len(sizes)))
        random.shuffle(indexes)
        for index in indexes:
            box_w = float(sizes[index][0])
            box_h = float(sizes[index][1])
            if box_w * self.box_scale < 1.0 or box_h * self.box_scale < 1.0:
                return box_w, box_h
        return None

    @staticmethod
    def _axis_center(scaled: float) -> float:
        """外扩后的边长已经盖住该轴时，中心只能放在 0.5。"""
        if scaled >= 1.0:
            return 0.5
        low = scaled / 2.0
        high = 1.0 - low
        if high <= low:
            return 0.5
        return random.uniform(low, high)
