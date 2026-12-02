"""CUDA image preparation and NMS for YOLO TensorRT bindings."""

import ctypes as ct

import numpy as np


HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2


def cuda_check(code):
    if code:
        raise RuntimeError("CUDA runtime error {}".format(code))


class CudaPreprocess:
    def __init__(self, library, cuda, shape, dtype):
        if dtype != np.float32:
            raise ValueError("CUDA preprocessing requires an FP32 model input binding")
        self.cuda = cuda
        self.height, self.width = shape[-2:]
        self.preprocess = library.yolo_gpu_preprocess
        self.preprocess.argtypes = [ct.c_void_p] + [ct.c_int] * 8 + [ct.c_void_p]
        self.source = ct.c_void_p()
        self.capacity = 0

    def __call__(self, image, resize, pad, device_input):
        image = np.ascontiguousarray(image)
        if image.nbytes > self.capacity:
            self.close()
            cuda_check(self.cuda.cudaMalloc(ct.byref(self.source), image.nbytes))
            self.capacity = image.nbytes
        cuda_check(self.cuda.cudaMemcpy(self.source, image.ctypes.data, image.nbytes, HOST_TO_DEVICE))
        cuda_check(self.preprocess(
            self.source, image.shape[1], image.shape[0], resize[0], resize[1],
            round(pad[0] - 0.1), round(pad[1] - 0.1), self.width, self.height, device_input,
        ))

    def close(self):
        if self.source.value:
            cuda_check(self.cuda.cudaFree(self.source))
            self.source = ct.c_void_p()
            self.capacity = 0


class CudaPostprocess:
    def __init__(self, library, cuda, allocate, shape, dtype):
        if dtype != np.float32:
            raise ValueError("CUDA postprocessing requires an FP32 model output binding")
        self.cuda = cuda
        self.rows, self.columns = shape[1:]
        self.postprocess = library.yolo_gpu_postprocess
        self.postprocess.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_float,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int,
        ]
        library.yolo_candidate_bytes.argtypes = [ct.c_int]
        library.yolo_candidate_bytes.restype = ct.c_size_t
        self.workspace = allocate(library.yolo_candidate_bytes(self.rows))
        self.counters = allocate(2 * ct.sizeof(ct.c_int))
        self.output = np.empty((300, 6), dtype=np.float32)
        self.compact = allocate(self.output.nbytes)
        self.count = ct.c_int()

    def __call__(self, device_output, confidence, iou):
        cuda_check(self.postprocess(
            device_output, self.rows, self.columns, confidence, iou,
            self.workspace, self.counters, self.compact, len(self.output),
        ))
        cuda_check(self.cuda.cudaMemcpy(self.output.ctypes.data, self.compact, self.output.nbytes, DEVICE_TO_HOST))
        cuda_check(self.cuda.cudaMemcpy(ct.byref(self.count), self.counters + ct.sizeof(ct.c_int),
                                       ct.sizeof(ct.c_int), DEVICE_TO_HOST))
        return self.output[:self.count.value]
