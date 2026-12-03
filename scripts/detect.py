"""在 NVIDIA Jetson / Linux 上运行静态 YOLO TensorRT 引擎并输出标准 COCO 检测 JSON。

支持自由切换预处理与后处理计算设备（--preprocess cpu|gpu, --postprocess cpu|gpu），
精确记录逐图输入、TensorRT 推理、输出及端到端耗时（不含磁盘读图与 JPEG 解码），
供全量 5,000 张 val2017 性能/精度评估与 photo_demo.py 实时网页服务共同复用。
"""

import argparse
import ctypes as ct
import json
import os
import time
from contextlib import ExitStack, contextmanager
from ctypes.util import find_library
from pathlib import Path

import cv2
import numpy as np


# 80 类模型索引（0..79）到 COCO 官方非连续 category_id（1..90）的映射表
COCO_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
# CUDA cudaMemcpy 方向常量
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2


def letterbox_geometry(image_shape, shape):
    """计算等比例 Letterbox 缩放后的有效尺寸、缩放因子 gain 及居中灰边偏移 pad。"""
    height, width = image_shape[:2]
    target_h, target_w = shape
    gain = min(target_h / height, target_w / width)
    resized = int(round(width * gain)), int(round(height * gain))
    pad = (target_w - resized[0]) / 2, (target_h - resized[1]) / 2
    return resized, gain, pad


def prepare(image, shape, dtype):
    """CPU 端图像预处理：OpenCV Letterbox 缩放、114 灰边填充、BGR->RGB、NCHW 与 /255 归一化。"""
    resized, gain, (x, y) = letterbox_geometry(image.shape, shape)
    if resized != (image.shape[1], image.shape[0]):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        image, round(y - 0.1), round(y + 0.1), round(x - 0.1), round(x + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    batch = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=dtype)
    batch /= 255
    return batch, gain, (x, y)


def detections(predictions, image_id, image_shape, gain, pad, confidence, iou, category_ids):
    """CPU 端后处理：置信度筛选、每候选单最佳类别与同类贪心 NMS（最多保留 300 框）。"""
    # 先按 objectness 过滤背景候选框
    rows = predictions[0][predictions[0, :, 4] > confidence]
    # 综合得分 = objectness * 各类别条件概率，每候选框取最高得分对应类别
    class_scores = rows[:, 4:5] * rows[:, 5:]
    classes = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(rows)), classes]
    confident = scores > confidence
    rows, classes, scores = rows[confident], classes[confident], scores[confident]

    # 中心宽高 [cx, cy, w, h] -> 角点 [x1, y1, x2, y2] 并按得分降序执行同类 NMS
    xy, half_size = rows[:, :2], rows[:, 2:4] / 2
    boxes = np.concatenate((xy - half_size, xy + half_size), axis=1)
    areas = rows[:, 2] * rows[:, 3]
    pending = np.argsort(-scores)
    kept = []
    while pending.size and len(kept) < 300:
        best, others = pending[0], pending[1:]
        kept.append(best)
        overlap_wh = np.maximum(
            0, np.minimum(boxes[best, 2:], boxes[others, 2:])
            - np.maximum(boxes[best, :2], boxes[others, :2]),
        )
        intersection = overlap_wh[:, 0] * overlap_wh[:, 1]
        union = areas[best] + areas[others] - intersection
        overlap = intersection / np.maximum(union, 1e-7)
        pending = others[(classes[others] != classes[best]) | (overlap <= iou)]

    return coco_detections(boxes[kept], scores[kept], classes[kept], image_id, image_shape, gain, pad, category_ids)


def coco_detections(boxes, scores, classes, image_id, image_shape, gain, pad, category_ids):
    """将 Letterbox 坐标系下的角点框逆映射并裁剪回原图 COCO [x, y, width, height] 格式。"""
    original = (boxes - np.array(pad * 2, dtype=boxes.dtype)) / gain
    height, width = image_shape[:2]
    original[:, 0::2] = original[:, 0::2].clip(0, width)
    original[:, 1::2] = original[:, 1::2].clip(0, height)
    original[:, 2:] -= original[:, :2]
    return [
        {"image_id": image_id, "category_id": category_ids[int(category)],
         "bbox": box.tolist(), "score": float(score)}
        for box, score, category in zip(original, scores, classes)
    ]


def cuda_check(code):
    """检查 CUDA 运行时 API 返回值。"""
    if code:
        raise RuntimeError("CUDA runtime error {}".format(code))


@contextmanager
def open_engine(engine_path, category_ids=None, cuda_library=None, preprocess="cpu", postprocess="cpu"):
    """加载静态 TensorRT 引擎并自动管理显存生命周期，返回单图推理闭包 infer 与输入形状。

    同时兼容 TensorRT 8.x 旧绑定接口（num_bindings / execute_v2）与 TensorRT 10.x 张量接口。
    """
    import tensorrt as trt

    # 通过 ctypes 直接加载 libcudart，避免额外依赖 PyCUDA
    cuda = ct.CDLL(os.environ.get("CUDART_LIBRARY") or find_library("cudart") or "libcudart.so")
    cuda.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
    cuda.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
    cuda.cudaFree.argtypes = [ct.c_void_p]

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("Could not load the TensorRT engine")
    context = engine.create_execution_context()

    # 自适应解析 TensorRT 8.x 与 10.x 的输入输出张量形状与数据类型
    binding_api = hasattr(engine, "num_bindings")
    if binding_api:
        tensors = list(range(engine.num_bindings))
        inputs = [tensor for tensor in tensors if engine.binding_is_input(tensor)]
        shape_of, dtype_of = engine.get_binding_shape, engine.get_binding_dtype
    else:
        tensors = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
        inputs = [tensor for tensor in tensors if engine.get_tensor_mode(tensor) == trt.TensorIOMode.INPUT]
        shape_of, dtype_of = engine.get_tensor_shape, engine.get_tensor_dtype
    input_tensor, = inputs
    output_tensor, = [tensor for tensor in tensors if tensor != input_tensor]
    input_shape = tuple(shape_of(input_tensor))
    if input_shape[:2] != (1, 3) or any(dimension <= 0 for dimension in input_shape):
        raise ValueError("Expected a static 1x3xHxW input")
    input_dtype = trt.nptype(dtype_of(input_tensor))
    output_shape = tuple(shape_of(output_tensor))
    output_dtype = trt.nptype(dtype_of(output_tensor))
    classes = output_shape[-1] - 5
    if category_ids is None:
        category_ids = COCO_IDS if classes == len(COCO_IDS) else range(1, classes + 1)
    if len(category_ids) != classes:
        raise ValueError("Provide one category ID per model class")

    with ExitStack() as buffers:
        def allocate(size):
            address = ct.c_void_p()
            cuda_check(cuda.cudaMalloc(ct.byref(address), size))
            buffers.callback(cuda.cudaFree, address)
            return address.value

        # 分配 TensorRT 输入/输出设备端显存并在退出上下文时自动 cudaFree
        device_input = allocate(int(np.prod(input_shape)) * np.dtype(input_dtype).itemsize)
        device_output = allocate(int(np.prod(output_shape)) * np.dtype(output_dtype).itemsize)
        addresses = {input_tensor: device_input, output_tensor: device_output}
        if binding_api:
            bindings = [addresses[tensor] for tensor in tensors]
        else:
            for tensor, address in addresses.items():
                context.set_tensor_address(tensor, address)

        # 按参数按需加载自研 CUDA 预处理 / 后处理共享库
        gpu_preprocess = gpu_postprocess = None
        if preprocess == "gpu" or postprocess == "gpu":
            from cuda_ops import CudaPostprocess, CudaPreprocess

            library = ct.CDLL(str(Path(cuda_library).resolve()))
            if preprocess == "gpu":
                gpu_preprocess = CudaPreprocess(library, cuda, input_shape, input_dtype)
                buffers.callback(gpu_preprocess.close)
            if postprocess == "gpu":
                gpu_postprocess = CudaPostprocess(library, cuda, allocate, output_shape, output_dtype)
        if gpu_postprocess is None:
            output = np.empty(output_shape, dtype=output_dtype)

        def infer(image, image_id, confidence, iou):
            """执行单图完整推理并返回检测结果列表及分段耗时（input/inference/output/end_to_end）。"""
            start = time.perf_counter()
            if gpu_preprocess is None:
                batch, gain, pad = prepare(image, input_shape[-2:], input_dtype)
                cuda_check(cuda.cudaMemcpy(device_input, batch.ctypes.data, batch.nbytes, HOST_TO_DEVICE))
            else:
                resize, gain, pad = letterbox_geometry(image.shape, input_shape[-2:])
                gpu_preprocess(image, resize, pad, device_input)
                cuda_check(cuda.cudaDeviceSynchronize())
            prepared = time.perf_counter()
            executed = context.execute_v2(bindings) if binding_api else context.execute_async_v3(0)
            if not executed:
                raise RuntimeError("TensorRT inference failed")
            if not binding_api:
                cuda_check(cuda.cudaDeviceSynchronize())
            computed = time.perf_counter()
            if gpu_postprocess is None:
                cuda_check(cuda.cudaMemcpy(output.ctypes.data, device_output, output.nbytes, DEVICE_TO_HOST))
                found = detections(output, image_id, image.shape, gain, pad, confidence, iou, category_ids)
            else:
                rows = gpu_postprocess(device_output, confidence, iou)
                found = coco_detections(rows[:, :4], rows[:, 4], rows[:, 5], image_id, image.shape, gain, pad, category_ids)
            finished = time.perf_counter()
            return found, {
                "image_id": image_id, "input_ms": 1000 * (prepared - start),
                "inference_ms": 1000 * (computed - prepared), "output_ms": 1000 * (finished - computed),
                "end_to_end_ms": 1000 * (finished - start),
            }

        yield infer, input_shape


def run(engine_path, images, confidence, iou, category_ids, cuda_library=None,
        preprocess="cpu", postprocess="cpu", timings=None):
    """串行遍历图片集合执行推理，首图先做一次不计时预热，累计端到端总耗时。"""
    results = []
    elapsed = 0.0
    with open_engine(engine_path, category_ids, cuda_library, preprocess, postprocess) as (infer, _):
        for number, (path, image_id) in enumerate(images):
            # 读盘与 JPEG 解码发生在 infer 计时之外，符合课程系统 FPS 评估口径
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Could not read {}".format(path))
            if number == 0:
                infer(image, image_id, confidence, iou)
            found, timing = infer(image, image_id, confidence, iou)
            results.extend(found)
            elapsed += timing["end_to_end_ms"] / 1000
            if timings is not None:
                timings.append(timing)
    return results, elapsed


def main():
    """命令行入口：解析参数、匹配图像与 COCO ID、执行推理并写出结果与耗时统计。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("images", type=Path, help="Image or directory")
    parser.add_argument("--output", type=Path, default=Path("detections.json"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--annotations", type=Path, help="Use image IDs from COCO annotations")
    parser.add_argument("--category-ids", type=int, nargs="+", help="Category IDs in model class order")
    parser.add_argument("--cuda-library", type=Path, help="Shared library built by scripts/build_cuda_ops.sh")
    parser.add_argument("--preprocess", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--postprocess", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--timings", type=Path, help="Write per-image input, TensorRT and output timing as JSON")
    args = parser.parse_args()
    if not args.cuda_library and (args.preprocess == "gpu" or args.postprocess == "gpu"):
        parser.error("GPU preprocessing or postprocessing requires --cuda-library")

    images = [args.images]
    if args.images.is_dir():
        images = sorted(path for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        parser.error("No images found")
    # 按优先级确定每张图的 COCO image_id：标注文件 > 数字文件名 > 顺序编号
    if args.annotations:
        with args.annotations.open(encoding="utf-8") as file:
            ids = {image["file_name"]: image["id"] for image in json.load(file)["images"]}
        image_ids = [ids[path.name] for path in images]
    elif all(path.stem.isdecimal() for path in images):
        image_ids = [int(path.stem) for path in images]
    else:
        image_ids = range(1, len(images) + 1)
    timings = [] if args.timings else None
    results, elapsed = run(
        args.engine, list(zip(images, image_ids)), args.conf, args.iou, args.category_ids,
        args.cuda_library, args.preprocess, args.postprocess, timings,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(results, file)
    if args.timings:
        args.timings.parent.mkdir(parents=True, exist_ok=True)
        args.timings.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    print("{} images, {} detections".format(len(images), len(results)))
    print("End-to-end: {:.2f} ms/image, {:.2f} FPS".format(1000 * elapsed / len(images), len(images) / elapsed))
    print("COCO JSON: {}".format(args.output))


if __name__ == "__main__":
    main()
