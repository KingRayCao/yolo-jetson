"""YOLOv5s 640 -> 416 跨分辨率知识蒸馏模块。

训练时冻结原始 640 YOLOv5s 教师模型：教师在 640x640 增强图像上生成高置信度伪目标、
软类别分布与目标性热力图；学生接收同一视图抗锯齿缩至 416x416 的图像，
联合优化真值监督检测损失与教师引导的前景（CIoU + 软目标性 + 软分类）及背景抑制损失。
"""

import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms
from utils.general import xywh2xyxy


def select_teacher_candidates(detections):
    """从教师模型输出中每图取 Top-256（conf >= 0.25）并做同类 NMS（IoU 0.45），每图最多保留 32 个伪目标。"""
    class_scores, classes = detections[..., 5:].max(dim=-1)
    scores = detections[..., 4] * class_scores
    top_scores, top_detections = scores.topk(min(256, scores.shape[1]), dim=1)
    batch, selected = (top_scores >= 0.25).nonzero(as_tuple=True)
    selected = top_detections[batch, selected]
    candidates = detections[batch, selected].float()
    groups = batch * (detections.shape[-1] - 5) + classes[batch, selected]
    keep = batched_nms(xywh2xyxy(candidates[:, :4]), scores[batch, selected].float(), groups, 0.45)
    image_rows = torch.arange(detections.shape[0], device=detections.device)[:, None]
    retained = image_rows == batch[keep]
    keep = keep[(retained & (retained.cumsum(dim=1) <= 32)).any(dim=0)]
    return batch[keep], candidates[keep]


def teacher_targets(teacher, images, student_size):
    """前向运行教师模型，返回归一化伪目标框、软标签及池化至学生最细网格的教师目标性热力图。"""
    detections, layers = teacher(images)
    batch, candidates = select_teacher_candidates(detections)
    xywh = candidates[:, :4] / images.shape[-1]
    xywh[:, :2].clamp_(0, 1)
    # YOLOv5's target builder returns the class column with each matched anchor.
    # Here it carries the index into the teacher's soft targets.
    rows = torch.arange(len(batch), device=images.device)
    targets = torch.cat((batch[:, None], rows[:, None], xywh), dim=1)

    # 聚合三层检测头的教师 objectness 响应并做 3x3 膨胀，供背景抑制项识别低响应背景区
    grid = student_size // 8
    object_maps = [F.adaptive_max_pool2d(layer[..., 4].float().sigmoid().amax(dim=1, keepdim=True), grid)
                   for layer in layers]
    object_map = torch.stack(object_maps).amax(dim=0)
    object_map = F.max_pool2d(object_map, kernel_size=3, stride=1, padding=1)
    return targets, candidates[:, 4:], object_map


def enable_distillation(train, teacher_path, teacher_size, student_size, weight):
    """通过替换 Model.forward 与 ComputeLoss，在训练阶段注入 640->416 跨分辨率蒸馏监督。"""
    from utils.metrics import bbox_iou

    original_forward = train.Model.forward
    teacher = None
    signals = None
    training_ready = False
    reported_loss = False

    def distillation_forward(model, images, *args, **kwargs):
        """训练前向钩子：先由冻结教师看 640 视图提取监督信号，再将同视图双线性抗锯齿缩至 416 送入学生。"""
        nonlocal teacher, signals
        if training_ready and model.training:
            if teacher is None:
                checkpoint = torch.load(teacher_path, map_location='cpu', weights_only=False)
                teacher = (checkpoint.get('ema') or checkpoint['model']).to(images.device).float()
                teacher.eval().requires_grad_(False)
                print(f'Distillation views: teacher {teacher_size}×{teacher_size}, student {student_size}×{student_size}',
                      flush=True)
            with torch.no_grad():
                signals = teacher_targets(teacher, images, student_size)
            images = F.interpolate(images, size=(student_size, student_size), mode='bilinear',
                                   align_corners=False, antialias=True)
        return original_forward(model, images, *args, **kwargs)

    class DistillationLoss(train.ComputeLoss):
        """在标准 YOLOv5 真值损失基础上叠加教师前景匹配损失与低响应背景抑制损失。"""

        def __init__(self, model):
            nonlocal training_ready
            super().__init__(model)
            training_ready = True

        def build_targets(self, predictions, targets):
            result = super().build_targets(predictions, targets)
            self.supervised_indices = result[2]
            return result

        def __call__(self, predictions, targets):
            nonlocal signals, reported_loss
            supervised, metrics = super().__call__(predictions, targets)
            if signals is None:
                return supervised, metrics

            pseudo_targets, soft_labels, object_map = signals
            signals = None
            rows, boxes, indices, anchors = super().build_targets(predictions, pseudo_targets)
            foreground_loss = supervised.new_zeros(())
            background_loss = supervised.new_zeros(())
            for layer, prediction in enumerate(predictions):
                batch, anchor, y, x = indices[layer]
                if batch.numel():
                    # 前景蒸馏：对匹配到教师伪目标的锚框计算 CIoU 框损失与软目标性/软类别 BCE 损失
                    logits = prediction[batch, anchor, y, x].float()
                    xy = logits[:, :2].sigmoid() * 2 - 0.5
                    wh = (logits[:, 2:4].sigmoid() * 2).square() * anchors[layer]
                    student_boxes = torch.cat((xy, wh), dim=1)
                    box_loss = (1 - bbox_iou(student_boxes, boxes[layer], CIoU=True)).mean()
                    soft = soft_labels[rows[layer]]
                    object_loss = F.binary_cross_entropy_with_logits(logits[:, 4], soft[:, 0])
                    class_loss = F.binary_cross_entropy_with_logits(logits[:, 5:], soft[:, 1:])
                    foreground_loss += 0.05 * box_loss + 0.1 * object_loss + 0.5 * class_loss

                # 背景蒸馏：在教师低响应区（< 0.05）且非真值正样本格点上，以学生误报置信度平方加权抑制误报
                teacher_obj = F.adaptive_max_pool2d(object_map, prediction.shape[2:4])
                background = teacher_obj < 0.05
                gt_batch, _, gt_y, gt_x = self.supervised_indices[layer]
                background[gt_batch, :, gt_y, gt_x] = False
                student_obj = prediction[..., 4].float()
                focus = student_obj.detach().sigmoid().square() * background
                penalty = F.binary_cross_entropy_with_logits(student_obj, teacher_obj.expand_as(student_obj),
                                                              reduction='none')
                background_loss += (penalty * focus).sum() / focus.sum().clamp(min=1)

            if not reported_loss:
                print(f'Distillation first batch: {len(pseudo_targets)} teacher candidates, '
                      f'foreground {foreground_loss.item():.4f}, background {background_loss.item():.4f}', flush=True)
                reported_loss = True
            auxiliary = (foreground_loss + 0.25 * background_loss) / len(predictions)
            return supervised + weight * predictions[0].shape[0] * auxiliary, metrics

    train.Model.forward = distillation_forward
    train.ComputeLoss = DistillationLoss
