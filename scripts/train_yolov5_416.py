"""YOLOv5s v7.0 低分辨率（416x416）对照微调与知识蒸馏统一训练入口。

支持三种受控对照配方（--variant）：
1. neck_detect：冻结骨干网络 0..9 层参数及其 BatchNorm 运行统计量，仅训练 Neck 与 Detect 头；
2. full：全网微调，用于与冻结骨干对比更新范围影响；
3. distill：调用 scripts/yolov5_distillation.py 执行 640 教师 -> 416 学生跨分辨率知识蒸馏。
"""

import argparse
import os
import sys
from pathlib import Path


def keep_frozen_batchnorm_fixed(model_class, batchnorm_class, modules):
    """挂钩 Model.train()，确保冻结的骨干模块（0..modules-1）内的 BatchNorm 始终保持 eval 模式。

    防止在低分辨率 416 微调时骨干 BN 的 running_mean / running_var 被刷新导致特征分布漂移。
    """
    original_train = model_class.train

    def train_mode(model, mode=True):
        original_train(model, mode)
        if mode:
            for layer in model.model[:modules]:
                for module in layer.modules():
                    if isinstance(module, batchnorm_class):
                        module.eval()
        return model

    model_class.train = train_mode


def main():
    """命令行入口：配置统一超参数、注入方形加载器与冻结/蒸馏钩子并启动上游 YOLOv5 训练循环。"""
    parser = argparse.ArgumentParser(description='Fine-tune YOLOv5s v7.0 with square training and validation inputs.')
    parser.add_argument('--yolov5', type=Path, required=True, help='Path to the YOLOv5 v7.0 checkout')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--variant', choices=['neck_detect', 'full', 'distill'], required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--size', type=int, default=416)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--teacher', type=Path, help='YOLOv5 teacher weights for the distill variant')
    parser.add_argument('--teacher-size', type=int, default=640)
    parser.add_argument('--distill-weight', type=float, default=0.1)
    parser.add_argument('--resume', action='store_true', help='Resume the selected variant from last.pt')
    args = parser.parse_args()
    distill = args.variant == 'distill'
    if distill:
        if args.teacher is None or not args.teacher.is_file():
            parser.error('distill requires an existing --teacher checkpoint')
        if not 64 <= args.size < args.teacher_size or args.size % 32 or args.teacher_size % 32:
            parser.error('distill requires grid-aligned sizes with 64 <= --size < --teacher-size')

    upstream = args.yolov5.resolve()
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    # 兼容 PyTorch 2.6+ 权重加载并关闭外部在线日志
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    os.environ.setdefault('YOLOV5_CONFIG_DIR', str(project / 'config'))
    os.environ.setdefault('WANDB_MODE', 'disabled')
    os.environ.setdefault('TQDM_MININTERVAL', '15')
    sys.path.insert(0, str(upstream))

    import torch
    import train
    import yaml
    from utils import general
    from utils.callbacks import Callbacks

    # neck_detect 冻结 YOLOv5s 骨干网络（模块 0..9）参数与 BN 统计量
    frozen_modules = 10 if args.variant == 'neck_detect' else 0
    if frozen_modules:
        keep_frozen_batchnorm_fixed(train.Model, torch.nn.BatchNorm2d, frozen_modules)
    if distill:
        from yolov5_distillation import enable_distillation

        enable_distillation(train, args.teacher.resolve(), args.teacher_size, args.size, args.distill_weight)

    upstream_dataloader = train.create_dataloader

    def square_dataloader(*positional, **options):
        """强制关闭矩形批处理（rect=False）以对齐静态方形部署输入；蒸馏时训练数据先按教师尺寸 640 增强。"""
        options['rect'] = False
        if distill and options.get('augment'):
            positional = (positional[0], args.teacher_size, *positional[2:])
        return upstream_dataloader(*positional, **options)

    def log_first_batch(_model, index, images, *_):
        if index == 0 and not distill:
            print(f'Model training input: {tuple(images.shape)}', flush=True)

    train.create_dataloader = square_dataloader
    train.check_git_status = lambda: None
    train.check_requirements = lambda: general.check_requirements(install=False)
    # YOLOv5 checks for a plotting font even with --noplots.
    general.check_font = lambda *_args, **_kwargs: None

    # 统一三组正式实验超参数（SGD + 余弦退火 lrf=0.15 + 0.35 轮 warmup + Mosaic 0.5 + 保留原锚框）
    default_hyp = upstream / 'data/hyps/hyp.scratch-low.yaml'
    hyp = yaml.safe_load(default_hyp.read_text(encoding='utf-8'))
    hyp.update(lr0=args.lr, lrf=0.15, warmup_epochs=0.35, warmup_bias_lr=args.lr, mosaic=0.5)
    hyp_file = project / f'{args.variant}_hyp.yaml'
    hyp_file.write_text(yaml.safe_dump(hyp, sort_keys=False), encoding='utf-8')

    resume = str(project / args.variant / 'weights/last.pt') if args.resume else False
    opt = train.parse_opt(known=True)
    vars(opt).update(data=str(args.data.resolve()), hyp=str(hyp_file), weights=str(args.weights.resolve()),
                     project=str(project), name=args.variant, imgsz=args.size, batch_size=args.batch_size,
                     epochs=args.epochs, workers=args.workers, device=args.device, cos_lr=True,
                     noautoanchor=True, noplots=True, optimizer='SGD', seed=42, save_period=1,
                     freeze=[frozen_modules], resume=resume)
    if distill:
        vars(opt).update(teacher=str(args.teacher.resolve()), teacher_size=args.teacher_size,
                         distill_weight=args.distill_weight)
    callbacks = Callbacks()
    callbacks.register_action('on_train_batch_end', name='record_input_shape', callback=log_first_batch)
    train.main(opt, callbacks=callbacks)


if __name__ == '__main__':
    main()
