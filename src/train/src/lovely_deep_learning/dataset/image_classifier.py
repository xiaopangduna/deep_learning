# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/15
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
from ..utils.image import convert_img_from_numpy_to_tensor_uint8, image_file_wh, read_bgr
from .base import BaseDataset
from .batch import collate_net_in_tuple
from .sample_filter import (
    filter_box_geometry,
    filter_class_groups,
    load_map_class_id_to_class_name_from_csv as read_class_name_map,
    normalize_class_name_map,
    normalized_box_mask,
    parse_class_groups as parse_groups,
    require_merged_samples,
)

logger = logging.getLogger(__name__)

_BOX_COLUMNS = ("cx", "cy", "w", "h", "img_w", "img_h")
_EXAMPLE_LIMIT = 3


def _warn_rows(reason: str, paths) -> None:
    """按原因汇总警告，最多带三条路径。"""
    items = [str(path) for path in paths]
    if not items:
        return
    shown = "，".join(items[:_EXAMPLE_LIMIT])
    logger.warning("%s：%d 行。例如 %s", reason, len(items), shown)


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


def _mapped_columns(headers: Sequence[str], key_map: Dict[str, str]) -> set[str]:
    """key_map 改名之后的列名。未出现在映射值里的表头保持原名。"""
    rename = {csv_col: inner for inner, csv_col in key_map.items()}
    return {rename.get(name, name) for name in headers}


def _validate_csvs(csv_paths: Sequence[Union[str, Path]], key_map: Dict[str, str]) -> None:
    """初始化前逐个检查 CSV 的表头和标签。不创建样本表。

    Args:
        csv_paths: 至少一张 CSV。
        key_map: 键是读入后的列名，值是 CSV 表头。

    Raises:
        FileNotFoundError: CSV 不存在。
        ValueError: key_map 指向的表头不存在、映射后缺少框列、表为空、
            class_id 全空，或有标签却没有 class_name。
    """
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
        columns = _mapped_columns(headers, key_map)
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


class ImageClassifierDataset(BaseDataset):
    """一行一个框，返回 (net_in, net_out)。整张图写成 cx=cy=0.5、w=h=1。

    先按 class_groups 改写类别，再丢掉无效框或短边过小的框。background_ratio 大于 0 时，
    背景行追加在正样本后面。__getitem__ 按该行的框裁图。

    Methods:
        __getitem__: 按该行的框裁图，返回 (net_in, net_out)。
        refresh_background: 替换表尾的背景行，正样本行保持不变。
        get_collate_fn_for_dataloader: 把一批 class_id 收成张量。

    Attributes:
        norm_mean, norm_std: 可视化反归一化用的均值和方差。省略时使用 ImageNet 常数。
            None 表示不做均值方差反归一化。
        map_class_id_to_class_name: 绘图用的训练 id 到名称，不参与筛样本。
            有类别列时按筛选结果生成，构造参数里的映射被忽略。没有类别列时使用构造参数。
        class_groups: None 表示不按类别筛选。否则键是训练 id，值是要合并进来的原始 class_id。
        background_id: class_groups 里值为 background 的训练 id。
        box_scale: 裁剪前按中心外扩的倍数，默认 1.2。缩放交给外部 transform。
        min_side_px: 短边小于该像素的框丢掉。0 表示不按短边筛选。
        background_ratio: 相对正样本数的背景块比例。0 表示不追加。验证、测试、预测保持 0。
        background_iou: 背景块外扩后，与禁区的 IoU 或互相覆盖比例达到该值则重抽。范围 [0, 1]。
        kept_image_paths: 保留的正样本框所属图像。
        _has_label: 表中有 class_id 列，且至少一行非空。

    Note:
        key_map 必须传入。映射后的表要有 img_path、cx、cy、w、h、img_w、img_h。
        带标签的表使用 DEFAULT_KEY_MAP，预测表使用 PREDICT_KEY_MAP。
        不传 class_groups 时，CSV 里出现的 class_id 全部保留。
        分组里某个原始 id 在当前 CSV 中没有行时写警告日志。
        筛选后某个训练 id 没有样本时只警告。初始化前按 csv_paths 和 key_map 检查每个 CSV。
        生成样本表之后再检查图像和框，删掉不合格的行。检查图像时只读文件头，并按 EXIF 交换宽高。
        background_ratio 大于 0 时，追加四舍五入(正样本数 * background_ratio) 个背景行，
        且 class_groups 里必须有 background。禁区使用类别过滤前、落在图内的全部归一化框。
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
        box_scale: float = 1.2,
        min_side_px: float = 16.0,
        class_groups: Optional[Dict[Any, Any]] = None,
        background_ratio: float = 0.0,
        background_iou: float = 0.3,
        map_class_id_to_class_name: Optional[Dict[Any, str]] = None,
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

        Raises:
            ValueError: key_map 为空、background_ratio 为负、background_iou 不在 [0, 1]、
                box_scale 非正、min_side_px 为负，或表里缺少 cx、cy、w、h、img_w、img_h。
        """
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
        self._n_positive = 0
        _validate_csvs(csv_paths, key_map)
        super().__init__(csv_paths=csv_paths, key_map=key_map, transform=transform)
        self._has_label = (
            "class_id" in self.sample_path_table.columns
            and len(self.sample_path_table) > 0
            and not self.sample_path_table["class_id"].astype(str).str.strip().eq("").all()
        )

        self.norm_mean = None if norm_mean is None else list(norm_mean)
        self.norm_std = None if norm_std is None else list(norm_std)
        self.class_groups, self.background_id = parse_groups(class_groups)
        self._given_class_names = normalize_class_name_map(map_class_id_to_class_name)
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

    def __getitem__(self, index: int):
        """按下标裁一块。图像按 EXIF 转正后再裁。"""
        row = self.sample_path_table.iloc[index]
        img_path = str(row["img_path"])
        img_np = read_bgr(img_path)
        if img_np is None:
            raise FileNotFoundError(f"图像解不开：{img_path}")
        crop = image_ops.crop_cxcywh(
            img_np,
            float(row["cx"]),
            float(row["cy"]),
            float(row["w"]),
            float(row["h"]),
            self.box_scale,
        )
        class_name = row["class_name"] if self._has_label else None
        class_id = int(row["class_id"]) if self._has_label else None
        return self._pack_crop(img_path, img_np.shape, crop, class_name, class_id)

    def class_name_for_id(self, class_id: int) -> str:
        """绘图用名称。映射里没有该 id 时返回 id 本身的字符串。"""
        return str(self.map_class_id_to_class_name.get(int(class_id), class_id))

    def _build_table(self) -> pd.DataFrame:
        """去掉路径空白，删除无效行，并按文件头改正图像宽高。

        同一张图只读一次文件头。个别行无效时警告并删除。

        Returns:
            留下的表。img_w、img_h 可能已被改成转正后的像素宽高。

        Raises:
            ValueError: 图像全部打不开，或删完没有样本。
        """
        frame = self.sample_path_table.copy()
        frame["img_path"] = frame["img_path"].map(lambda value: str(value).strip())
        bad_label = pd.Series(False, index=frame.index)
        if self._has_label:
            bad_label = ~frame["class_id"].astype(str).str.strip().str.isdigit()
        bad_box = pd.Series(False, index=frame.index)
        for name in _BOX_COLUMNS:
            bad_box = bad_box | pd.to_numeric(frame[name], errors="coerce").isna()
        _warn_rows("class_id 无效，已删除", frame.loc[bad_label, "img_path"])
        _warn_rows("框字段不是数字，已删除", frame.loc[bad_box, "img_path"])
        drop = bad_label | bad_box
        bad_images, resized = _sync_image_wh(frame, drop)
        checked = int((~(bad_label | bad_box)).sum())
        if checked > 0 and len(bad_images) == checked:
            shown = "，".join(bad_images[:_EXAMPLE_LIMIT])
            raise ValueError(f"图像全部解不开。例如 {shown}")
        _warn_rows("图像解不开，已删除", bad_images)
        _warn_rows("图像宽高与 CSV 不一致，已改 img_w、img_h", resized)
        kept = frame.loc[~drop].reset_index(drop=True)
        if len(kept) == 0:
            raise ValueError("校验后没有样本")
        return kept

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

    @staticmethod
    def get_collate_fn_for_dataloader():
        """返回 DataLoader 的 collate_fn。有标签时 class_id 为 long 张量。"""

        def collate_fn(samples):
            net_in = collate_net_in_tuple(samples)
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

    def convert_img_from_tensor_to_numpy(self, img: torch.Tensor) -> np.ndarray:
        """把 (C, H, W) 张量转成 BGR uint8 数组，供可视化。算法在 ``utils.image.tensor_to_bgr``。"""
        return image_ops.tensor_to_bgr(img, self.norm_mean, self.norm_std)

    def draw_target_and_predict_label_on_numpy(
        self,
        img: np.ndarray,
        class_name: Optional[str] = None,
        class_id: Optional[int] = None,
        class_name_pred: Optional[str] = None,
        class_id_pred: Optional[int] = None,
        class_id_conf: Optional[float] = None,
    ):
        """在图像顶部写下真值和预测。类别一致为绿色，不一致为红色。"""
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
        """在 pos 处写一行类别文字。有置信度时当作预测，否则当作真值。"""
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

    @staticmethod
    def load_map_class_id_to_class_name_from_csv(path: Union[str, Path]) -> Dict[int, str]:
        """读取表头为 class_id, class_name 的 CSV，返回 {int: str}。"""
        return read_class_name_map(path)

    @staticmethod
    def parse_class_groups(class_groups: Optional[Dict[Any, Any]]):
        """返回 (分组, background 的训练 id)。算法在 ``sample_filter.parse_class_groups``。"""
        return parse_groups(class_groups)

    @staticmethod
    def crop_cxcywh(
        img: np.ndarray,
        cx: float,
        cy: float,
        w: float,
        h: float,
        box_scale: float,
    ) -> np.ndarray:
        """归一化 cxcywh 外扩 box_scale 后裁切。算法在 ``utils.image.crop_cxcywh``。"""
        return image_ops.crop_cxcywh(img, cx, cy, w, h, box_scale)

    def _pack_crop(self, img_path, img_shape, crop, class_name, class_id):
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

    def _background_count(self) -> int:
        """背景行数。正样本数乘比例后四舍五入。不足 0.5 时为 0。"""
        if self._n_positive <= 0 or self.background_ratio <= 0:
            return 0
        return int(self._n_positive * self.background_ratio + 0.5)

    def _sample_background_box(self):
        """从有正样本的图上抽一块。外扩后与禁区的重叠低于 background_iou。

        重叠取 IoU、候选块被盖住的比例、禁区被盖住的比例三者的最大值。
        这样小块落进大框、或大块把小目标包住时都会重抽。
        """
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
        count = self._background_count()
        if count <= 0:
            return
        self._build_background_index(raw)
        self._replace_background_rows(count)

    def refresh_background(self) -> None:
        """替换表尾的背景行。正样本行和表长度不变。"""
        count = self._background_count()
        if count <= 0:
            return
        self._replace_background_rows(count)

    def _replace_background_rows(self, count: int) -> None:
        positives = self.sample_path_table.iloc[: self._n_positive].copy()
        extra = pd.DataFrame(self._background_records(count), columns=positives.columns)
        self.sample_path_table = pd.concat([positives, extra], ignore_index=True)

    def _background_records(self, count: int) -> list[dict]:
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

    def _build_background_index(self, raw) -> None:
        """禁区用过滤前的有效框。背景尺寸和行模板只用留下的正样本。"""
        valid = raw.loc[normalized_box_mask(raw)]
        exclusion: Dict[str, np.ndarray] = {}
        for img_path, group in valid.groupby(valid["img_path"].astype(str), sort=False):
            boxes = group[["cx", "cy", "w", "h"]].astype(float).to_numpy(dtype=np.float32)
            exclusion[str(img_path)] = boxes
        self._exclusion_boxes = exclusion
        paths: list[str] = []
        sizes: Dict[str, np.ndarray] = {}
        templates: Dict[str, dict] = {}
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
