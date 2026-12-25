"""用本项目的测试数据管线与 ObjectDetectMetric 评估官方 YOLO 权重。

目的：官方 best.pt 与项目 Lightning checkpoint 使用同一套 LetterBox 数据、
YOLOv8PostProcessor（NMS 0.7、conf 0.001、max_det 300）和 DetMetrics，只换模型。

用法（在 src/train 下）：
    uv run python scripts/eval_official_yolo_project_metric.py \
        --weights runs/ultralytics/head_official_rgb_e100/weights/best.pt \
        --config configs/experiments/head_v008_yolov8n_rgb.yaml \
        --out runs/eval/official_best_project_metric.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from ultralytics import YOLO

from lovely_deep_learning.data_module.object_detect import ObjectDetectDataModule
from lovely_deep_learning.metric.object_detect import ObjectDetectMetric
from lovely_deep_learning.module.base import model_float_images, stack_batch_images
from lovely_deep_learning.postprocess.yolov8 import YOLOv8PostProcessor
from lovely_deep_learning.transforms.letterbox import LetterBox

logger = logging.getLogger("eval_official_project_metric")


def build_test_loader(cfg: dict, num_workers: int):
    init = cfg["data"]["init_args"]
    dm = ObjectDetectDataModule(
        train_csv_paths=init["train_csv_paths"],
        val_csv_paths=init["val_csv_paths"],
        test_csv_paths=init["test_csv_paths"],
        predict_csv_paths=[],
        transform_train=None,
        transform_val=LetterBox(size=640, fill=114),
        key_map=init.get("key_map"),
        map_class_id_to_class_name=init.get("map_class_id_to_class_name"),
        norm_mean=None,
        norm_std=None,
        channels=int(init.get("channels", 3)),
        batch_size=int(init.get("batch_size", 16)),
        num_workers=num_workers,
    )
    dm.setup("test")
    return dm.test_dataloader()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pp_args = cfg["model"]["init_args"]["postprocess"]["init_args"]

    model = YOLO(args.weights).model.float().to(args.device).eval()
    post = YOLOv8PostProcessor(
        nc=int(pp_args["nc"]),
        reg_max=int(pp_args["reg_max"]),
        stride=pp_args["stride"],
        max_det=int(pp_args["max_det"]),
        nms=bool(pp_args["nms"]),
        nms_iou=float(pp_args["nms_iou"]),
        inference_conf_thres=float(pp_args["inference_conf_thres"]),
        map_pred_box_format=str(pp_args["map_pred_box_format"]),
    ).to(args.device)

    metric_cfg = cfg["model"]["init_args"]["metrics"]["init_args"]
    metric = ObjectDetectMetric(
        box_format=str(metric_cfg["box_format"]),
        iou_type=str(metric_cfg["iou_type"]),
        nc=int(metric_cfg["nc"]),
    )

    loader = build_test_loader(cfg, args.num_workers)
    logger.info("test batches: %d", len(loader))

    with torch.inference_mode():
        for net_in, net_out in tqdm(loader, desc="eval"):
            imgs = model_float_images(stack_batch_images(net_in)).to(args.device)
            # Ultralytics Detect 在 eval 下返回 (y, x)，y 即像素 cxcywh + sigmoid 分类分。
            raw = model(imgs)[0]
            dets = post.raw_to_detections(raw)
            preds = post.detections_to_mean_ap_preds(dets)
            metric.update("test", preds, net_out)

    result = {k: float(v) for k, v in metric.compute("test").items()}
    result["weights"] = args.weights
    result["config"] = args.config
    logger.info("result: %s", result)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
