"""YOLOv8 检测头输出解码与稀疏化（StructureNet 多尺度特征 → raw → NMS / top-k）。"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision.ops import batched_nms
from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.tal import dist2bbox, make_anchors

from ..nn.block import DFL
from ..nn.head import Detect
from ..utils.box import cxcywh_pixels_to_xyxy, xyxy_pixels_to_cxcywh


def _cxcywh_pixels_to_xywh_tl(boxes: torch.Tensor) -> torch.Tensor:
    """像素 cxcywh → 左上角 xywh（与 torchmetrics ``box_format='xywh'`` 常见约定一致）。"""
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - w * 0.5
    y1 = cy - h * 0.5
    return torch.stack((x1, y1, w, h), dim=-1)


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
    batch, rows, _ = dets.shape
    device, dtype = dets.device, dets.dtype
    out = torch.zeros(batch, rows, 6, device=device, dtype=dtype)
    for b in range(batch):
        row = dets[b]
        mask = row[:, 4] > conf_thres
        if not mask.any():
            continue
        xywh = row[mask, :4]
        scores = row[mask, 4]
        cls_ids = row[mask, 5].long()
        keep = batched_nms(cxcywh_pixels_to_xyxy(xywh), scores, cls_ids, nms_iou)
        keep = keep[:rows]
        if keep.numel() == 0:
            continue
        n = keep.numel()
        out[b, :n, :4] = xywh[keep]
        out[b, :n, 4] = scores[keep]
        out[b, :n, 5] = cls_ids[keep].to(dtype=dtype)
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


class YOLOv8Decode(nn.Module):
    """Detect 多尺度原始头 → 官方推理 dense ``raw`` ``(B, 4+nc, A)``。

    输入为各尺度 ``(B, 4*reg_max+nc, H_i, W_i)``；输出像素 cxcywh + sigmoid 分类分。
    无 NMS，可供 ONNX ``export_head`` 与 :class:`YOLOv8PostProcessor` 共用。
    """

    def __init__(self, nc: int, reg_max: int, stride: Sequence[float]) -> None:
        super().__init__()
        self.nc = int(nc)
        self.reg_max = int(reg_max)
        # 与 Ultralytics Detect.dfl 相同：4D Transpose + 1x1 Conv。3D permute+matmul
        # 在 ONNX 里会留下 perm=[0,2,1] 的 Transpose，SGS IPU 转 NHWC 后 rank 与 perm 对不上。
        self.dfl: nn.Module = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self.register_buffer(
            "stride",
            torch.tensor(list(stride), dtype=torch.float32),
            persistent=False,
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        return YOLOv8PostProcessor.feats_to_raw_yolov8(
            feats, self.nc, self.reg_max, self.stride, dfl=self.dfl
        )


class YOLOv8PostProcessor(nn.Module):
    """
    将 ``StructureNet`` 检测分支输出解码为像素 cxcywh + 类概率的 ``raw``，再可选 ``postprocess_detections``。

    检测头 merge / 通道拆分 / DFL 期望与 :class:`~lovely_deep_learning.loss.object_detect.DetectionLossYOLOv8`
    共用本类下方静态方法；密集解码走 :class:`YOLOv8Decode`。可将模型输出转为
    ``MeanAveragePrecision.update`` 所需的 ``preds`` 列表（框布局由 ``map_pred_box_format``
    约定，须与 ``metrics.box_format`` 一致）；``targets`` 由 ``ObjectDetectMetric`` 从
    ``net_out`` 组装 ``targets``。另提供 ``(B, max_det, 6)`` 张量供 ``predict`` 等。
    """

    @staticmethod
    def merge_yolov8_head_feats(feats: List[torch.Tensor], no: int) -> torch.Tensor:
        """多层 ``(B, no, H_i, W_i)`` → ``(B, no, A)``，``A = Σ_i H_i W_i``。

        ``reshape`` 而不是 ``view``：channels_last 的特征图按 NCHW 不连续，``view`` 会失败。
        """
        batch_size = feats[0].shape[0]
        return torch.cat([xi.reshape(batch_size, no, -1) for xi in feats], dim=2)

    @staticmethod
    def split_merged_head_reg_cls(
        merged: torch.Tensor, reg_max: int, nc: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        ``(B, no, A)`` → 回归 ``(B, 4*reg_max, A)`` 与分类 ``(B, nc, A)``（与 ``raw`` 解码同一布局）。
        """
        return merged.split((reg_max * 4, nc), dim=1)

    @staticmethod
    def split_merged_head_to_loss_pred_scores_and_distri(
        merged: torch.Tensor, reg_max: int, nc: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        ``(B, no, A)`` → ``pred_scores`` ``(B, A, nc)``、``pred_distri`` ``(B, A, 4*reg_max)``（TAL / 损失用）。
        """
        pred_reg, pred_cls = YOLOv8PostProcessor.split_merged_head_reg_cls(
            merged, reg_max, nc
        )
        pred_scores = pred_cls.permute(0, 2, 1).contiguous()
        pred_distri = pred_reg.permute(0, 2, 1).contiguous()
        return pred_scores, pred_distri

    @staticmethod
    def dfl_logits_to_ltrb_b_a4(pred_distri: torch.Tensor, reg_max: int) -> torch.Tensor:
        """
        DFL logits → 期望 ltrb，``(B, A, 4*reg_max)`` → ``(B, A, 4)``；``reg_max <= 1`` 时原样返回。

        与 Ultralytics / ``v8DetectionLoss`` 一致：``softmax`` 后对 bin 索引 ``matmul``。
        """
        if reg_max <= 1:
            return pred_distri
        b, a, _c = pred_distri.shape
        p = pred_distri.view(b, a, 4, reg_max).softmax(-1)
        proj = torch.arange(reg_max, device=pred_distri.device, dtype=torch.float32).to(
            pred_distri.dtype
        )
        return p.matmul(proj)

    @staticmethod
    def feats_to_raw_yolov8(
        feats: List[torch.Tensor],
        nc: int,
        reg_max: int,
        stride: torch.Tensor,
        dfl: nn.Module | None = None,
    ) -> torch.Tensor:
        """多尺度 head → 密集 ``raw`` ``(B, 4+nc, A)``（像素 cxcywh + sigmoid cls）。

        DFL 走官方 ``(B, 4, 16, A)`` 再 ``transpose(2,1)`` 的 Conv 路径（与 ``Detect.dfl`` 一致），
        而不是 ``(B, A, 64)`` 上的 3D permute。损失仍用 :meth:`dfl_logits_to_ltrb_b_a4`。
        """
        no = nc + reg_max * 4
        merged = YOLOv8PostProcessor.merge_yolov8_head_feats(feats, no)
        pred_dist_bca, cls_bca = YOLOv8PostProcessor.split_merged_head_reg_cls(
            merged, reg_max, nc
        )
        if reg_max > 1:
            if dfl is None:
                dfl = DFL(reg_max).to(
                    device=pred_dist_bca.device, dtype=pred_dist_bca.dtype
                )
            pred_dist_b4a = dfl(pred_dist_bca)
        else:
            pred_dist_b4a = pred_dist_bca
        stride = stride.to(device=pred_dist_b4a.device, dtype=pred_dist_b4a.dtype)
        anchors, strides = (
            x.transpose(0, 1) for x in make_anchors(feats, stride, 0.5)
        )
        dbox = dist2bbox(pred_dist_b4a, anchors.unsqueeze(0), xywh=True, dim=1) * strides
        return torch.cat((dbox, cls_bca.sigmoid()), 1)

    def __init__(
        self,
        nc: int,
        reg_max: int,
        stride: Sequence[float],
        max_det: int,
        nms: bool = True,
        nms_iou: float = 0.7,
        inference_conf_thres: float = 0.001,
        multi_label: bool = True,
        map_pred_box_format: str = "xyxy",
    ) -> None:
        super().__init__()
        self.nc = int(nc)
        self.reg_max = int(reg_max)
        self.max_det = int(max_det)
        self.nms = bool(nms)
        self.nms_iou = float(nms_iou)
        self.inference_conf_thres = float(inference_conf_thres)
        self.multi_label = bool(multi_label)
        self.map_pred_box_format = str(map_pred_box_format).lower()
        self.register_buffer(
            "stride",
            torch.tensor(list(stride), dtype=torch.float32),
            persistent=False,
        )
        self.decode = YOLOv8Decode(nc=self.nc, reg_max=self.reg_max, stride=stride)

    def dag_out_to_raw(self, dag_out: tuple) -> torch.Tensor:
        """``StructureNet`` 单输出元组（多尺度特征 list）→ ``raw`` ``(B, 4+nc, A)``（像素 cxcywh + sigmoid cls）。"""
        feats = dag_out[0]
        if not isinstance(feats, list):
            if isinstance(feats, tuple):
                return feats[0]
            return feats
        return self.decode(feats)

    def raw_to_detections(self, raw: torch.Tensor) -> torch.Tensor:
        """``raw`` ``(B, 4+nc, A)`` → ``(B, max_det, 6)``（cxcywh, conf, cls）。"""
        return postprocess_detections(
            raw=raw,
            max_det=self.max_det,
            nc=self.nc,
            nms=self.nms,
            conf_thres=self.inference_conf_thres,
            nms_iou=self.nms_iou,
            multi_label=self.multi_label,
        )

    def dag_out_to_detections(self, dag_out: tuple) -> torch.Tensor:
        """
        从 **检测头多尺度特征** 一步得到 **稀疏检测结果**（本方法内部无状态，仅串联两步）。

        输入 ``dag_out``
            ``StructureNet`` 前向的 **单输出节点** 包装：``dag_out[0]`` 一般为各尺度的
            ``List[Tensor]``，每层 ``(B, no, H, W)``，``no = 4*reg_max + nc``；也兼容
            ``dag_out[0]`` 已是 ``(B, 4+nc, A)`` 的 ``raw`` 或 ``(raw, feats)`` 元组等少量格式
            （与 :meth:`dag_out_to_raw` 一致）。

        处理流程
            #. :meth:`dag_out_to_raw` — 锚点 + DFL 解码 → 密集 ``raw`` ``(B, 4+nc, A)``（像素 cxcywh + 类分）。
            #. :meth:`raw_to_detections` — 全部锚点 conf 过滤、``multi_label``、按类 NMS、
               ``max_det`` 截断 → 每图至多 ``max_det`` 行，每行 ``[cx, cy, w, h, conf, cls]``
               （像素 cxcywh）。

        返回值
            ``Tensor``，形状 ``(B, max_det, 6)``；不足 ``max_det`` 的位置通常为补零行，
            具体约定见 :func:`~lovely_deep_learning.postprocess.yolov8.postprocess_detections`。

        命名说明
            当前名强调 ``StructureNet`` 的 ``tuple`` 包装；若希望与具体网络解耦，可改为侧重
            **「head 特征 → 最终框」** 或 **「decode + postprocess」** 语义的名称（例如
            与 ``forward``、``predict``、``decode`` 等团队约定对齐），再全局替换调用处即可。
        """
        return self.raw_to_detections(self.dag_out_to_raw(dag_out))

    def detections_to_mean_ap_preds(
        self,
        detections: torch.Tensor,
        *,
        conf_thres: float | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """
        ``(B, max_det, 6)``（cxcywh, conf, cls）→ ``MeanAveragePrecision.update`` 的 ``preds`` 列表。

        每元素为 ``dict``，含 ``boxes`` ``(N,4)``、``scores`` ``(N,)``、``labels`` ``(N,)`` long。
        ``boxes`` 的布局由 ``map_pred_box_format`` 决定，**须与构造 ``MeanAveragePrecision`` 时的
        ``box_format`` 一致**（例如均为 ``xyxy``）。
        """
        thr = float(self.inference_conf_thres if conf_thres is None else conf_thres)
        bf = self.map_pred_box_format
        preds: list[dict[str, torch.Tensor]] = []
        for det_row in detections:
            pred_mask = det_row[:, 4] > thr
            row = det_row[pred_mask]
            if row.numel() == 0:
                z4 = det_row.new_zeros((0, 4))
                zs = det_row.new_zeros((0,))
                zl = torch.zeros((0,), device=det_row.device, dtype=torch.long)
                preds.append({"boxes": z4, "scores": zs, "labels": zl})
                continue
            cxcywh = row[:, :4].float()
            if bf == "xyxy":
                pred_boxes = cxcywh_pixels_to_xyxy(cxcywh)
            elif bf in ("cxcywh", "xywh"):
                pred_boxes = (
                    cxcywh if bf == "cxcywh" else _cxcywh_pixels_to_xywh_tl(cxcywh)
                )
            else:
                raise ValueError(
                    f"map_pred_box_format 须为 xyxy / cxcywh / xywh，收到 {bf!r}"
                )
            preds.append(
                {
                    "boxes": pred_boxes,
                    "scores": row[:, 4].float(),
                    "labels": row[:, 5].long(),
                }
            )
        return preds

    def run(
        self,
        dag_out: tuple,
        *,
        conf_thres: float | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """
        从 ``StructureNet`` 检测输出得到 **最终预测**（解码 + NMS / top-k），格式为
        ``MeanAveragePrecision.update`` 所需的 ``preds`` 列表。

        同一结果可用于 metrics、可视化、统计等。
        """
        dets = self.dag_out_to_detections(dag_out)
        return self.detections_to_mean_ap_preds(dets, conf_thres=conf_thres)
