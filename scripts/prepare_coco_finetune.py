"""从 COCO 2017 train2017（118,287 张）构造严格无交集的训练集与内部开发集，并生成 YOLOv5 标签。

通过固定随机种子（默认 seed=42）划出 2,000 张内部 dev 验证集用于训练选模，
其余 116,287 张用于 416 微调与蒸馏训练，确保最终测试集 val2017（5,000 张）零泄露。
"""

import argparse
import json
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import yaml


def link_images(source, link):
    """通过目录联接（Windows Junction）或软链接（Linux symlink）复用原始图像目录，零磁盘拷贝。"""
    if link.exists() and link.resolve() == source:
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        subprocess.run(
            ['powershell', '-NoProfile', '-NonInteractive', '-Command',
             '$ErrorActionPreference = "Stop"; '
             'New-Item -ItemType Junction -Path $env:COCO_IMAGE_LINK -Target $env:COCO_IMAGE_SOURCE | Out-Null'],
            env={**os.environ, 'COCO_IMAGE_LINK': str(link), 'COCO_IMAGE_SOURCE': str(source)},
            check=True,
        )
    else:
        link.symlink_to(source, target_is_directory=True)


def write_labels(annotations, images, categories, label_dir):
    """将 COCO 实例标注转为 YOLOv5 归一化格式 `class cx cy w h`，跳过 iscrowd 标注并去重。"""
    label_dir.mkdir(parents=True, exist_ok=True)
    labels = defaultdict(list)
    for row in annotations:
        if row['iscrowd']:
            continue
        image = images[row['image_id']]
        width, height = image['width'], image['height']
        x, y, w, h = row['bbox']
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + w), min(height, y + h)
        if right <= left or bottom <= top:
            continue
        box = ((left + right) / (2 * width), (top + bottom) / (2 * height),
               (right - left) / width, (bottom - top) / height)
        category = categories[row['category_id']]
        labels[image['id']].append(f'{category} ' + ' '.join(f'{value:.8f}' for value in box))
    for image_id, rows in labels.items():
        filename = Path(images[image_id]['file_name']).with_suffix('.txt')
        (label_dir / filename).write_text('\n'.join(dict.fromkeys(rows)) + '\n', encoding='utf-8')


def write_manifest(path, image_dir, images):
    """按文件名排序生成 YOLOv5 训练/验证图片路径清单（train.txt / dev.txt）。"""
    filenames = sorted(row['file_name'] for row in images)
    path.write_text(''.join(f'{image_dir / name}\n' for name in filenames), encoding='utf-8')


def main():
    """命令行入口：划分训练/内部开发集并输出 YOLO 标签、train.yaml、instances_dev.json 与 split.json。"""
    parser = argparse.ArgumentParser(description='Prepare a YOLOv5 split from COCO train2017.')
    parser.add_argument('coco', type=Path, help='COCO directory containing train2017 and annotations')
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--dev-images', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    coco_dir, output = args.coco.resolve(), args.output.resolve()
    source = coco_dir / 'train2017'
    if not source.is_dir():
        parser.error(f'Image directory does not exist: {source}')
    with (coco_dir / 'annotations/instances_train2017.json').open(encoding='utf-8') as file:
        coco = json.load(file)
    images = sorted(coco['images'], key=lambda row: row['id'])
    if not 0 < args.dev_images < len(images):
        parser.error('--dev-images must leave at least one training and one dev image')
    # 使用固定随机种子切分 dev 与 train，保证各组微调/蒸馏实验划分完全一致
    random.Random(args.seed).shuffle(images)
    dev, train = images[:args.dev_images], images[args.dev_images:]
    dev_ids = {row['id'] for row in dev}
    categories = sorted(coco['categories'], key=lambda row: row['id'])
    category_indices = {row['id']: index for index, row in enumerate(categories)}

    if (output / 'split.json').exists():
        parser.error(f'A prepared split already exists: {output}')
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / 'images/train2017'
    link_images(source, image_dir)
    write_labels(coco['annotations'], {row['id']: row for row in images}, category_indices,
                 output / 'labels/train2017')
    write_manifest(output / 'train.txt', image_dir, train)
    write_manifest(output / 'dev.txt', image_dir, dev)
    dev_annotations = {
        **coco,
        'images': dev,
        'annotations': [row for row in coco['annotations'] if row['image_id'] in dev_ids],
    }
    with (output / 'instances_dev.json').open('w', encoding='utf-8') as file:
        json.dump(dev_annotations, file, separators=(',', ':'))
    config = {'path': output.as_posix(), 'train': 'train.txt', 'val': 'dev.txt',
              'names': [row['name'] for row in categories]}
    (output / 'train.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    split = {'seed': args.seed, 'train2017_training': len(train), 'train2017_internal_validation': len(dev)}
    (output / 'split.json').write_text(json.dumps(split, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(split, indent=2))


if __name__ == '__main__':
    main()
