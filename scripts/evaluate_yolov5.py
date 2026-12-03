"""在训练工作站上复用与板端部署完全一致的前/后处理与 NMS 口径，独立复评 YOLOv5 PyTorch 权重。

用于 416 微调/蒸馏消融实验的逐轮内部开发集选模（2,000 张）与最终 val2017 统一复评（5,000 张），
避免上游 YOLOv5 自带多标签/矩形验证口径与板端实际部署口径不一致。
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from detect import COCO_IDS, detections, prepare
from evaluate_coco import evaluate


def predict(model, images, image_root, args, output):
    """多线程预读与方形 Letterbox 预处理，批量执行 FP32 前向推理并流式写出 COCO 预测 JSON。"""
    shape = (args.size, args.size)

    def load(item):
        path = image_root / item["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Could not read {path}")
        tensor, gain, pad = prepare(image, shape, np.float32)
        return tensor[0], item["id"], image.shape, gain, pad

    with ThreadPoolExecutor(max_workers=args.workers) as readers, torch.inference_mode():
        with output.open("w", encoding="utf-8") as writer:
            writer.write("[")
            separator = ""
            for start in range(0, len(images), args.batch_size):
                rows = list(readers.map(load, images[start:start + args.batch_size]))
                inputs = torch.from_numpy(np.stack([row[0] for row in rows])).to(args.device)
                raw = model(inputs)[0].cpu().numpy()
                for prediction, (_, image_id, original_shape, gain, pad) in zip(raw, rows):
                    found = detections(prediction[None], image_id, original_shape, gain, pad,
                                       args.conf, args.iou, COCO_IDS)
                    for detection in found:
                        writer.write(separator + json.dumps(detection, separators=(",", ":")))
                        separator = ","
            writer.write("]\n")


def main():
    """命令行入口：加载本地 YOLOv5 checkpoint、执行全集推理并调用 evaluate_coco 评分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yolov5", type=Path, help="Directory containing the YOLOv5 v7.0 source")
    parser.add_argument("weights", type=Path, help="Trusted local PyTorch checkpoint")
    parser.add_argument("images", type=Path)
    parser.add_argument("annotations", type=Path, help="COCO instances JSON for the evaluated split")
    parser.add_argument("output", type=Path, help="Directory for predictions.json and accuracy.json")
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.45, help="Class-wise NMS IoU threshold")
    args = parser.parse_args()

    sys.path.insert(0, str(args.yolov5.resolve()))
    from models.experimental import attempt_load

    # YOLOv5 v7.0 checkpoints store a serialized nn.Module.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    model = attempt_load(str(args.weights.resolve(strict=True)), device=torch.device(args.device)).float().eval()
    with args.annotations.open(encoding="utf-8") as reader:
        images = sorted(json.load(reader)["images"], key=lambda item: item["file_name"])
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = args.output / "predictions.json"
    # 限制 OpenCV 内部线程数，避免与外层 ThreadPoolExecutor 产生线程争用
    cv2.setNumThreads(1)
    predict(model, images, args.images, args, predictions)
    metrics = evaluate(args.annotations, predictions, confidence=0.25)
    metrics["settings"] = {"weights": str(args.weights), "annotations": str(args.annotations),
                           "size": args.size, "batch_size": args.batch_size, "device": args.device,
                           "dtype": "float32", "confidence": args.conf, "nms_iou": args.iou}
    content = json.dumps(metrics, indent=2) + "\n"
    (args.output / "accuracy.json").write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
