"""CUDA 图像预处理与并行 NMS 的 Python ctypes 绑定模块。

通过加载 scripts/build_cuda_ops.sh 编译的 libyolo_cuda.so 共享库，
向 scripts/detect.py 提供 GPU 端 Letterbox 预处理与两阶段并行 NMS 能力。
"""

import ctypes as ct

import numpy as np


# CUDA cudaMemcpyKind 枚举常量：1 = Host->Device，2 = Device->Host
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2


def cuda_check(code):
    """检查 CUDA 运行时返回码，非 0 时立即抛出异常。"""
    if code:
        raise RuntimeError("CUDA runtime error {}".format(code))


class CudaPreprocess:
    """GPU 端图像预处理封装：上传原始 BGR 图像并调用 yolo_gpu_preprocess 核函数。"""

    def __init__(self, library, cuda, shape, dtype):
        if dtype != np.float32:
            raise ValueError("CUDA preprocessing requires an FP32 model input binding")
        self.cuda = cuda
        self.height, self.width = shape[-2:]
        self.preprocess = library.yolo_gpu_preprocess
        self.preprocess.argtypes = [ct.c_void_p] + [ct.c_int] * 8 + [ct.c_void_p]
        # 按需扩容复用的原图设备显存缓冲区
        self.source = ct.c_void_p()
        self.capacity = 0

    def __call__(self, image, resize, pad, device_input):
        """将原始 BGR 图像拷入显存并在设备端直接写入 TensorRT 输入张量。"""
        image = np.ascontiguousarray(image)
        if image.nbytes > self.capacity:
            self.close()
            cuda_check(self.cuda.cudaMalloc(ct.byref(self.source), image.nbytes))
            self.capacity = image.nbytes
        cuda_check(self.cuda.cudaMemcpy(self.source, image.ctypes.data, image.nbytes, HOST_TO_DEVICE))
        # round(pad - 0.1) 与 YOLOv5/OpenCV copyMakeBorder 顶部/左侧偏移取整规则保持一致
        cuda_check(self.preprocess(
            self.source, image.shape[1], image.shape[0], resize[0], resize[1],
            round(pad[0] - 0.1), round(pad[1] - 0.1), self.width, self.height, device_input,
        ))

    def close(self):
        """释放原图设备显存。"""
        if self.source.value:
            cuda_check(self.cuda.cudaFree(self.source))
            self.source = ct.c_void_p()
            self.capacity = 0


class CudaPostprocess:
    """GPU 端两阶段后处理封装：直接在显存内执行置信度筛框与同类贪心 NMS。"""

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
        # 预分配设备端候选工作区、2 元素计数器（筛后数 / NMS 保留数）与紧凑输出缓冲
        self.workspace = allocate(library.yolo_candidate_bytes(self.rows))
        self.counters = allocate(2 * ct.sizeof(ct.c_int))
        self.output = np.empty((300, 6), dtype=np.float32)
        self.compact = allocate(self.output.nbytes)
        self.count = ct.c_int()

    def __call__(self, device_output, confidence, iou):
        """执行 GPU 后处理并仅将最多 300 条保留检测框拷贝回主机内存。"""
        cuda_check(self.postprocess(
            device_output, self.rows, self.columns, confidence, iou,
            self.workspace, self.counters, self.compact, len(self.output),
        ))
        cuda_check(self.cuda.cudaMemcpy(self.output.ctypes.data, self.compact, self.output.nbytes, DEVICE_TO_HOST))
        # counters[1] 存储最终 NMS 保留框数量
        cuda_check(self.cuda.cudaMemcpy(ct.byref(self.count), self.counters + ct.sizeof(ct.c_int),
                                       ct.sizeof(ct.c_int), DEVICE_TO_HOST))
        return self.output[:self.count.value]
