"""Run a YOLOv5 TensorRT engine on images and write COCO-format detections."""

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


COCO_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2


def letterbox_geometry(image_shape, shape):
    height, width = image_shape[:2]
    target_h, target_w = shape
    gain = min(target_h / height, target_w / width)
    resized = int(round(width * gain)), int(round(height * gain))
    pad = (target_w - resized[0]) / 2, (target_h - resized[1]) / 2
    return resized, gain, pad


def prepare(image, shape, dtype):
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
    rows = predictions[0][predictions[0, :, 4] > confidence]
    class_scores = rows[:, 4:5] * rows[:, 5:]
    classes = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(rows)), classes]
    confident = scores > confidence
    rows, classes, scores = rows[confident], classes[confident], scores[confident]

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
    if code:
        raise RuntimeError("CUDA runtime error {}".format(code))


@contextmanager
def open_engine(engine_path, category_ids=None, cuda_library=None, preprocess="cpu", postprocess="cpu"):
    import tensorrt as trt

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

        device_input = allocate(int(np.prod(input_shape)) * np.dtype(input_dtype).itemsize)
        device_output = allocate(int(np.prod(output_shape)) * np.dtype(output_dtype).itemsize)
        addresses = {input_tensor: device_input, output_tensor: device_output}
        if binding_api:
            bindings = [addresses[tensor] for tensor in tensors]
        else:
            for tensor, address in addresses.items():
                context.set_tensor_address(tensor, address)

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
    results = []
    elapsed = 0.0
    with open_engine(engine_path, category_ids, cuda_library, preprocess, postprocess) as (infer, _):
        for number, (path, image_id) in enumerate(images):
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
