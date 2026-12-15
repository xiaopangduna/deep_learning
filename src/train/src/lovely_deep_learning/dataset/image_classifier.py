# -*- coding: utf-8 -*-
"""
@File    :   image_classifier.py
@Time    :   2026/12/15
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   按框裁剪的图像分类数据集。整张图是 cx、cy 为 0.5 且 w、h 为 1 的框。
"""

import csv
import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import tv_tensors

from ..utils.image import (
    convert_img_from_numpy_to_tensor_uint8,
    convert_img_from_tensor_to_numpy_uint8,
    image_file_wh,
    read_bgr,
)
from .base import BaseDataset
from .batch import collate_net_in_tuple
from .sample_filter import filter_box_geometry, filter_class_groups, normalized_box_mask

logger = logging.getLogger(__name__)

_BOX_COLUMNS = ("cx", "cy", "w", "h", "img_w", "img_h")
_EXAMPLE_LIMIT = 3


def _class_id_ok(value: Any) -> bool:
    """class_id 去空白后能转成整数。"""
    text = str(value).strip()
    if text == "":
        return False
    try:
        int(text)
    except ValueError:
        return False
    return True


def _warn_rows(reason: str, paths) -> None:
    """按原因汇总警告，最多带三条路径。"""
    items = [str(path) for path in paths]
    if not items:
        return
    shown = "，".join(items[:_EXAMPLE_LIMIT])
    logger.warning("%s：%d 行。例如 %s", reason, len(items), shown)


def validate_rows(table: pd.DataFrame, *, has_label: bool) -> pd.DataFrame:
    """删掉标签、框字段或图像不正常的行。宽高不一致时改成文件头里的尺寸。

    没有 class_id 列时不查标签。同一张图在这次调用里只读一次文件头，不解码像素。
    img_path 会去掉首尾空白后写回。有 class_id 列时必须同时有 class_name，且不能整列为空。
    参与读图的行全部失败，或删完没有样本时抛出 ValueError。

    Args:
        table: 读入后的样本表。
        has_label: 表中有 class_id，且至少一行非空。

    Returns:
        留下的表。img_w、img_h 可能已被改成转正后的像素宽高。

    Raises:
        ValueError: 缺少列、class_id 全空、有 class_id 却没有 class_name、
            图像全部打不开，或删完没有样本。
    """
    required = ["img_path", *_BOX_COLUMNS]
    if has_label:
        required.append("class_id")
        required.append("class_name")
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError(f"框级 CSV 缺少列 {missing}")
    if len(table) == 0:
        raise ValueError("校验后没有样本")

    frame = table.copy()
    frame["img_path"] = frame["img_path"].map(lambda value: str(value).strip())
    if "class_id" in frame.columns:
        class_text = frame["class_id"].map(lambda value: str(value).strip())
        if class_text.eq("").all():
            raise ValueError("class_id 列全为空")
    bad_label = pd.Series(False, index=frame.index)
    if has_label:
        bad_label = ~frame["class_id"].map(_class_id_ok)
    bad_box = pd.Series(False, index=frame.index)
    for name in _BOX_COLUMNS:
        bad_box = bad_box | pd.to_numeric(frame[name], errors="coerce").isna()
    _warn_rows("class_id 无效，已删除", frame.loc[bad_label, "img_path"])
    _warn_rows("框字段不是数字，已删除", frame.loc[bad_box, "img_path"])

    drop = bad_label | bad_box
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
        筛选后某个训练 id 没有样本时只警告。校验只读图像文件头，并按 EXIF 交换宽高。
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
        super().__init__(csv_paths=csv_paths, key_map=key_map, transform=transform)

        self.norm_mean = None if norm_mean is None else list(norm_mean)
        self.norm_std = None if norm_std is None else list(norm_std)
        self.class_groups, self.background_id = self.parse_class_groups(class_groups)
        self._given_class_names = self.normalize_class_name_map(map_class_id_to_class_name)
        self._has_label = (
            "class_id" in self.sample_path_table.columns
            and len(self.sample_path_table) > 0
            and not self.sample_path_table["class_id"].astype(str).str.strip().eq("").all()
        )
        self.sample_path_table = validate_rows(self.sample_path_table, has_label=self._has_label)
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
        crop = self.crop_cxcywh(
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

    def _prepare_boxes(self, raw) -> None:
        """检查框列，按几何条件留行，再把背景行追加到表尾。"""
        missing = [
            name
            for name in ("cx", "cy", "w", "h", "img_w", "img_h")
            if name not in self.sample_path_table.columns
        ]
        if missing:
            raise ValueError(f"框级 CSV 缺少列 {missing}")
        geometry = filter_box_geometry(self.sample_path_table, self.min_side_px)
        if self._has_label and self.class_groups:
            self.require_merged_samples(geometry.kept, self.class_groups)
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
        """把 (C, H, W) 张量转成 BGR uint8 数组，供可视化。

        配置了 norm_mean 和 norm_std 时先反归一化，不再用最小值和最大值猜测值域。
        没配置时只接受 [0, 1] 或 [0, 255]。通道数必须和均值方差一致。
        """
        img = img.detach().cpu().float()
        if img.ndim != 3:
            raise ValueError(f"图像张量须为 (C, H, W)，收到 shape={tuple(img.shape)}")
        if self.norm_mean is not None and self.norm_std is not None:
            channels = img.shape[0]
            if len(self.norm_mean) != channels or len(self.norm_std) != channels:
                raise ValueError(
                    "norm_mean、norm_std 的通道数须与图像一致："
                    f"图像 C={channels}，mean={len(self.norm_mean)}，std={len(self.norm_std)}"
                )
            mean = torch.tensor(self.norm_mean, dtype=img.dtype).view(channels, 1, 1)
            std = torch.tensor(self.norm_std, dtype=img.dtype).view(channels, 1, 1)
            img = torch.clamp(img * std + mean, 0, 1)
        else:
            img_min = float(img.min())
            img_max = float(img.max())
            if 0 <= img_min and img_max <= 1:
                img = torch.clamp(img, 0, 1)
            elif 0 <= img_min and img_max <= 255:
                img = torch.clamp(img, 0, 255) / 255.0
            else:
                raise ValueError(
                    "图像像是标准化结果，但没有 norm_mean 和 norm_std："
                    f"min={img_min}，max={img_max}"
                )
        img_uint8 = (img * 255).to(torch.uint8)
        return convert_img_from_tensor_to_numpy_uint8(img_uint8)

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
        color = (0, 255, 0)
        has_target = class_id is not None
        has_pred = class_id_pred is not None
        if has_target and has_pred:
            if class_id != class_id_pred:
                color = (0, 0, 255)
            positions = self._label_positions(img, lines=2)
            if len(positions) == 2:
                img = self.draw_label_on_numpy(
                    img, class_name, class_id, color=color, pos=positions[0]
                )
                img = self.draw_label_on_numpy(
                    img,
                    class_name_pred,
                    class_id_pred,
                    class_id_conf,
                    color=color,
                    pos=positions[1],
                )
        elif has_target:
            positions = self._label_positions(img, lines=1)
            if positions:
                img = self.draw_label_on_numpy(
                    img, class_name, class_id, color=color, pos=positions[0]
                )
        elif has_pred:
            positions = self._label_positions(img, lines=1)
            if positions:
                img = self.draw_label_on_numpy(
                    img,
                    class_name_pred,
                    class_id_pred,
                    class_id_conf,
                    color=color,
                    pos=positions[0],
                )
        return img

    @staticmethod
    def _label_positions(img: np.ndarray, lines: int) -> list[tuple[int, int]]:
        """在图像顶部铺白底，返回每行文字的位置。底的高度不超过图像。"""
        height, width = img.shape[:2]
        band = min(height, 20 * lines)
        if band <= 0 or width <= 0:
            return []
        cv2.rectangle(img, (0, 0), (width, band), (255, 255, 255), -1)
        if lines == 1:
            baselines = [band - 4]
        else:
            baselines = [max(band // 2 - 2, 1), band - 4]
        return [(5, max(int(baseline), 1)) for baseline in baselines[:lines]]

    def draw_label_on_numpy(
        self,
        img: np.ndarray,
        class_name: Optional[str] = "",
        class_id: Optional[int] = None,
        class_id_conf: Optional[float] = None,
        color=(0, 255, 0),
        pos=(5, 15),
        font_scale=0.5,
        font=cv2.FONT_HERSHEY_SIMPLEX,
    ):
        """在 pos 处写一行类别文字。有置信度时当作预测，否则当作真值。"""
        name = "" if class_name is None else str(class_name)
        id_text = "---" if class_id is None else f"{int(class_id):03d}"
        if class_id_conf is not None:
            text = f"pred   id:{id_text} c:{class_id_conf:.1f} n:{name:<15} "
        else:
            text = f"target id:{id_text} n:{name:<15}"
        cv2.putText(img, text, pos, font, font_scale, color, 1, cv2.LINE_AA)
        return img

    @staticmethod
    def load_map_class_id_to_class_name_from_csv(path: Union[str, Path]) -> Dict[int, str]:
        """读取表头为 class_id, class_name 的 CSV，返回 {int: str}。"""
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"类别映射 CSV 不存在：{p}")
        with p.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"CSV 无表头：{p}")
            lower = {name.lower(): name for name in reader.fieldnames}
            if "class_id" not in lower or "class_name" not in lower:
                raise ValueError(
                    f"CSV 须包含 class_id、class_name 列（表头不区分大小写）：{p}"
                )
            id_col, name_col = lower["class_id"], lower["class_name"]
            out: Dict[int, str] = {}
            for row in reader:
                raw_id = row.get(id_col)
                if raw_id is None or str(raw_id).strip() == "":
                    continue
                cid = int(str(raw_id).strip())
                name = str(row.get(name_col, "")).strip()
                if cid in out and out[cid] != name:
                    raise ValueError(
                        f"同一 class_id 在映射 CSV 中对应多个 class_name：id={cid} "
                        f"{out[cid]!r} vs {name!r}（{p}）"
                    )
                out[cid] = name
            return out


    @staticmethod
    def normalize_class_name_map(class_names: Optional[Dict[Any, str]]) -> Dict[int, str]:
        """把构造参数收成 {int: str}。None 和空字典都是空映射。"""
        if not class_names:
            return {}
        if not isinstance(class_names, dict):
            raise TypeError(
                "map_class_id_to_class_name 须为 dict 或 None，"
                f"收到 {type(class_names)!r}"
            )
        return {int(class_id): str(name) for class_id, name in class_names.items()}

    @staticmethod
    def parse_class_groups(
        class_groups: Optional[Dict[Any, Any]],
    ) -> tuple[Optional[Dict[int, list[int]]], Optional[int]]:
        """返回 (分组, background 的训练 id)。

        None 或空字典表示全部训练，背景 id 为 None。
        值为 background 的键没有原始 id。其余值是原始 class_id 列表。
        分组键和背景 id 合在一起须为 0..max。原始 id 不能重复，组不能为空。
        只有背景、没有原始 id 列表时，分组是空字典，表示不保留任何 CSV 类别。
        """
        if not class_groups:
            return None, None
        groups: Dict[int, list[int]] = {}
        background_id: Optional[int] = None
        background_name = ImageClassifierDataset.BACKGROUND_NAME
        for key, members in class_groups.items():
            group_id = int(key)
            if isinstance(members, str):
                if members != background_name:
                    raise ValueError(
                        f"class_groups[{group_id}] 的字符串只能是 {background_name}，收到 {members!r}"
                    )
                if background_id is not None:
                    raise ValueError(f"class_groups 里有多个 {background_name}")
                background_id = group_id
                continue
            if isinstance(members, (bytes, bytearray)) or not isinstance(members, Sequence):
                raise TypeError(
                    f"class_groups[{group_id}] 须为原始 class_id 列表或 {background_name}，收到 {members!r}"
                )
            original_ids = [int(member) for member in members]
            if not original_ids:
                raise ValueError(f"class_groups[{group_id}] 为空")
            if len(original_ids) != len(set(original_ids)):
                raise ValueError(f"class_groups[{group_id}] 含重复 id: {original_ids}")
            groups[group_id] = original_ids
        occupied = set(groups)
        if background_id is not None:
            occupied.add(background_id)
        last = max(occupied)
        expected = set(range(last + 1))
        if occupied != expected:
            detail = f"，背景 id {background_id}" if background_id is not None else ""
            raise ValueError(
                f"class_groups 的键须组成连续的 0..{last}，收到 {sorted(groups)}{detail}"
            )
        seen: Dict[int, int] = {}
        for group_id, original_ids in groups.items():
            for original_id in original_ids:
                if original_id in seen:
                    raise ValueError(
                        f"原始 class_id {original_id} 同时出现在组 {seen[original_id]} 和组 {group_id}"
                    )
                seen[original_id] = group_id
        return groups, background_id

    @staticmethod
    def names_by_original_id(table) -> Dict[int, str]:
        """原始 class_id 到 class_name。同一个 id 出现两个名字则报错。"""
        found: Dict[int, str] = {}
        for raw_id, raw_name in zip(table["class_id"], table["class_name"]):
            text = str(raw_id).strip()
            if text == "":
                continue
            original_id = int(text)
            name = str(raw_name).strip()
            previous = found.get(original_id)
            if previous is not None and previous != name:
                raise ValueError(
                    f"原始 class_id {original_id} 对应多个 class_name：{previous!r} 与 {name!r}"
                )
            found[original_id] = name
        return found

    @staticmethod
    def group_names(table, groups: Dict[int, list[int]]) -> Dict[int, str]:
        """分组训练 id 到用 + 拼起来的原名。

        某个原始 id 在当前表里没有行时写警告日志，名字里跳过它。
        合并后的训练 id 是否还有样本，由 require_merged_samples 在筛选之后警告。
        """
        names = ImageClassifierDataset.names_by_original_id(table)
        missing = sorted(
            {
                original_id
                for members in groups.values()
                for original_id in members
                if original_id not in names
            }
        )
        if missing:
            logger.warning("class_groups 中的原始 class_id 在 CSV 里不存在: %s", missing)
        return {
            group_id: "+".join(
                names[original_id] for original_id in members if original_id in names
            )
            for group_id, members in groups.items()
        }

    @staticmethod
    def require_merged_samples(table, groups: Dict[int, list[int]]) -> None:
        """筛选后没有行的训练 id 只警告。"""
        if not groups:
            return
        present = set()
        if len(table) and "class_id" in table.columns:
            for value in table["class_id"]:
                text = str(value).strip()
                if text:
                    present.add(int(text))
        missing = sorted(group_id for group_id in groups if group_id not in present)
        if missing:
            logger.warning("筛选后训练 id %s 没有样本。检查 class_groups", missing)

    @staticmethod
    def rows_in_groups(table, groups: Dict[int, list[int]], merged: Dict[int, str]):
        """留下分组成员，并把 class_id、class_name 改成训练 id 和组名。"""
        if not groups:
            return table.iloc[0:0].reset_index(drop=True)
        original_to_group = {
            original_id: group_id
            for group_id, members in groups.items()
            for original_id in members
        }
        original_ids = table["class_id"].map(
            lambda value: int(str(value).strip()) if str(value).strip() else -1
        )
        keep = original_ids.isin(original_to_group)
        filtered = table.loc[keep].copy()
        filtered["class_id"] = original_ids.loc[keep].map(original_to_group).astype(int)
        filtered["class_name"] = filtered["class_id"].map(merged)
        return filtered.reset_index(drop=True)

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
                overlap = self.max_overlap_cxcywh(cx, cy, scaled_w, scaled_h, zones)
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

    @staticmethod
    def crop_cxcywh(
        img: np.ndarray,
        cx: float,
        cy: float,
        w: float,
        h: float,
        box_scale: float,
    ) -> np.ndarray:
        """归一化 cxcywh 外扩 box_scale 后裁切。与图像不相交时抛出 ValueError。

        外扩后的真实框先判断是否相交，再保证裁切至少 1 像素。img 为 (H, W, C)。
        """
        height, width = img.shape[:2]
        true_w = w * width * box_scale
        true_h = h * height * box_scale
        abs_cx = cx * width
        abs_cy = cy * height
        raw_x1 = abs_cx - true_w / 2.0
        raw_y1 = abs_cy - true_h / 2.0
        raw_x2 = abs_cx + true_w / 2.0
        raw_y2 = abs_cy + true_h / 2.0
        if raw_x2 <= 0 or raw_y2 <= 0 or raw_x1 >= width or raw_y1 >= height:
            raise ValueError(
                f"框与图像不相交：cx={cx}, cy={cy}, w={w}, h={h}，图像 {width}x{height}"
            )
        abs_w = max(true_w, 1.0)
        abs_h = max(true_h, 1.0)
        x1 = int(np.clip(np.floor(abs_cx - abs_w / 2.0), 0, width - 1))
        y1 = int(np.clip(np.floor(abs_cy - abs_h / 2.0), 0, height - 1))
        x2 = int(np.clip(np.ceil(abs_cx + abs_w / 2.0), x1 + 1, width))
        y2 = int(np.clip(np.ceil(abs_cy + abs_h / 2.0), y1 + 1, height))
        return img[y1:y2, x1:x2]

    @staticmethod
    def max_overlap_cxcywh(cx: float, cy: float, w: float, h: float, boxes: np.ndarray) -> float:
        """返回候选框与 boxes (N, 4) 的最大重叠。

        重叠是 IoU、交集占候选框的比例、交集占禁区框的比例三者的最大值。
        """
        if boxes.size == 0:
            return 0.0
        ax1, ay1 = cx - w / 2.0, cy - h / 2.0
        ax2, ay2 = cx + w / 2.0, cy + h / 2.0
        bx1 = boxes[:, 0] - boxes[:, 2] / 2.0
        by1 = boxes[:, 1] - boxes[:, 3] / 2.0
        bx2 = boxes[:, 0] + boxes[:, 2] / 2.0
        by2 = boxes[:, 1] + boxes[:, 3] / 2.0
        ix1 = np.maximum(ax1, bx1)
        iy1 = np.maximum(ay1, by1)
        ix2 = np.minimum(ax2, bx2)
        iy2 = np.minimum(ay2, by2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
        iou = inter / (area_a + area_b - inter + 1e-7)
        cover_candidate = inter / (area_a + 1e-7)
        cover_zone = inter / (area_b + 1e-7)
        stacked = np.maximum(np.maximum(iou, cover_candidate), cover_zone)
        return float(np.max(stacked))
