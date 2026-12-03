/**
 * @file yolo_ops.h
 * @brief YOLO 目标检测 GPU 前处理（Letterbox/RGB/归一化）与两阶段并行 NMS 的 C 接口声明。
 *
 * 本头文件供原生 C++ 推理入口（native/detect.cpp）及 Python ctypes 绑定
 * （scripts/cuda_ops.py 加载 libyolo_cuda.so）共同调用。
 */
#pragma once

#include <cuda_runtime.h>
#include <cstddef>

/**
 * 计算设备端候选框工作区（Candidate 数组）所需的字节数。
 * @param rows TensorRT 原始输出张量的候选框总数（如 640 输入为 25200，416 输入为 10647）。
 */
extern "C" std::size_t yolo_candidate_bytes(int rows);

/**
 * 在 GPU 上执行两阶段目标检测后处理：候选框筛选 + 同类贪心 NMS。
 * @param predictions   设备端 TensorRT 输出指针，形状 [rows, columns]（FP32，columns = 5 + 类别数）。
 * @param rows          候选锚框总数。
 * @param columns       单个候选框特征维数（[cx, cy, w, h, obj, cls_0, ...]）。
 * @param confidence    置信度阈值（obj 与 obj * max_cls 均须大于该阈值）。
 * @param iou_threshold 同类 NMS 的 IoU 抑制阈值（默认 0.45）。
 * @param workspace     设备端 Candidate 临时缓冲区（容量至少 yolo_candidate_bytes(rows) 字节）。
 * @param counts        设备端 2 元素整型计数器：counts[0] 为筛后候选数，counts[1] 为 NMS 保留数。
 * @param output        设备端紧凑输出缓冲区，每行 6 个 float：[x1, y1, x2, y2, score, class_idx]。
 * @param max_detections 单图最多保留的检测框数量（默认 300）。
 */
extern "C" cudaError_t yolo_gpu_postprocess(
    const float* predictions, int rows, int columns, float confidence, float iou_threshold,
    void* workspace, int* counts, float* output, int max_detections);

/**
 * 在 GPU 上融合执行 Letterbox 等比例缩放、114 灰边填充、BGR->RGB 翻转、/255 归一化与 HWC->CHW 排布。
 * 缩放插值采用 8-bit 定点权重精确对齐 OpenCV CPU 端 INTER_LINEAR，确保跨端零误差。
 */
extern "C" cudaError_t yolo_gpu_preprocess(
    const unsigned char* image, int source_width, int source_height,
    int resized_width, int resized_height, int left, int top, int width, int height, float* tensor);
