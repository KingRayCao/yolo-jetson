"""使用 pycocotools 对检测 JSON 进行统一评分，输出 COCO AP 以及固定工作点的 Precision、Recall 与匹配框 mIoU。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def fixed_threshold_metrics(evaluator, confidence):
    """在固定置信度阈值（默认 0.25）与匹配 IoU = 0.50 下统计 TP/FP/FN、微/宏平均 Precision、Recall 及匹配框 mIoU。"""
    iou_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    # 按类别累计 [TP, FP, 有效真值框总数]
    counts = defaultdict(lambda: [0, 0, 0])
    sum_iou = 0.0
    for image in evaluator.evalImgs:
        # 仅在全尺度区域（areaRng[0] = all）上统计，避免重复计入小/中/大子区间
        if image is None or image["aRng"] != evaluator.params.areaRng[0]:
            continue

        key = image["image_id"], image["category_id"]
        kept = (np.asarray(image["dtScores"]) >= confidence) & np.logical_not(image["dtIgnore"][iou_index])
        match_ids = image["dtMatches"][iou_index]
        matched = np.flatnonzero(kept & (match_ids > 0))
        counts[key[1]][0] += len(matched)
        counts[key[1]][1] += int(np.count_nonzero(kept & (match_ids == 0)))
        counts[key[1]][2] += int(np.count_nonzero(np.logical_not(image["gtIgnore"])))

        if len(matched):
            # COCOeval.ious 的列顺序对应原始真值框顺序，需按 gt box id 查回列索引以累加真实 IoU
            gt_columns = {box["id"]: index for index, box in enumerate(evaluator._gts[key])}
            sum_iou += float(sum(evaluator.ious[key][row, gt_columns[match_ids[row]]] for row in matched))

    tp, fp, targets = (sum(values[index] for values in counts.values()) for index in range(3))
    class_precision = [
        good / (good + wrong) if good + wrong else 0.0
        for good, wrong, labels in counts.values() if good + wrong + labels
    ]
    return {
        "confidence_threshold": confidence,
        "matching_iou": 0.50,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": targets - tp,
        "precision_micro": tp / (tp + fp) if tp + fp else 0.0,
        "precision_macro": float(np.mean(class_precision)) if class_precision else 0.0,
        "recall_micro": tp / targets if targets else 0.0,
        "matched_box_miou": sum_iou / tp if tp else None,
    }


def evaluate(annotations, predictions, confidence, image_ids=None):
    """运行标准 COCOeval 评测并汇总 AP50:95、AP50、小/中/大尺度 AP 及固定工作点指标。"""
    reference = COCO(str(annotations))
    detections = json.loads(predictions.read_text(encoding="utf-8"))
    if detections:
        observed = reference.loadRes(detections)
    else:
        # 预测为空时构造空 COCO 对象以保持评测流程不中断
        observed = COCO()
        observed.dataset = dict(reference.dataset, annotations=[])
        observed.createIndex()
    evaluator = COCOeval(reference, observed, "bbox")
    if image_ids is not None:
        evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "images": len(evaluator.params.imgIds),
        "predictions": len(detections),
        "coco_ap50": float(evaluator.stats[1]),
        "coco_ap50_95": float(evaluator.stats[0]),
        "coco_ap_small": float(evaluator.stats[3]),
        "coco_ap_medium": float(evaluator.stats[4]),
        "coco_ap_large": float(evaluator.stats[5]),
        "fixed_threshold_metrics": fixed_threshold_metrics(evaluator, confidence),
    }


def main():
    """命令行入口：读取标注与预测 JSON，输出并可选保存评测结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-ids", type=Path, help="JSON array of integer COCO image IDs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    image_ids = json.loads(args.image_ids.read_text(encoding="utf-8")) if args.image_ids else None
    result = evaluate(args.annotations, args.predictions, args.confidence, image_ids)
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
