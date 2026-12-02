#pragma once

#include <cuda_runtime.h>
#include <cstddef>

extern "C" std::size_t yolo_candidate_bytes(int rows);
extern "C" cudaError_t yolo_gpu_postprocess(
    const float* predictions, int rows, int columns, float confidence, float iou_threshold,
    void* workspace, int* counts, float* output, int max_detections);
extern "C" cudaError_t yolo_gpu_preprocess(
    const unsigned char* image, int source_width, int source_height,
    int resized_width, int resized_height, int left, int top, int width, int height, float* tensor);
