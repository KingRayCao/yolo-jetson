#include "yolo_ops.h"

namespace {
constexpr int threads = 256;

struct Candidate {
    float left, top, right, bottom, area, score;
    int category, anchor;
};

__global__ void select_candidates(const float* predictions, int rows, int columns,
                                  float threshold, Candidate* candidates, int* count) {
    const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
    if (anchor >= rows)
        return;

    const float* row = predictions + anchor * columns;
    const float objectness = row[4];
    if (objectness <= threshold)
        return;

    float score = row[5] * objectness;
    int category = 0;
    for (int c = 1; c < columns - 5; ++c) {
        const float candidate = row[5 + c] * objectness;
        if (candidate > score) {
            score = candidate;
            category = c;
        }
    }
    if (score <= threshold)
        return;

    const float half_width = row[2] * 0.5f, half_height = row[3] * 0.5f;
    candidates[atomicAdd(count, 1)] = {
        row[0] - half_width, row[1] - half_height, row[0] + half_width, row[1] + half_height,
        row[2] * row[3], score, category, anchor
    };
}

__device__ bool better(const Candidate* candidates, int candidate, int current) {
    if (candidate < 0)
        return false;
    if (current < 0)
        return true;
    const Candidate& a = candidates[candidate];
    const Candidate& b = candidates[current];
    return a.score > b.score || (a.score == b.score && a.anchor < b.anchor);
}

__device__ float intersection_over_union(const Candidate& first, const Candidate& second) {
    const float width = fmaxf(0.0f, fminf(first.right, second.right) - fmaxf(first.left, second.left));
    const float height = fmaxf(0.0f, fminf(first.bottom, second.bottom) - fmaxf(first.top, second.top));
    const float intersection = width * height;
    return intersection / fmaxf(first.area + second.area - intersection, 1e-7f);
}

__global__ void greedy_nms(Candidate* candidates, int* counts, float* output,
                           int max_detections, float iou_threshold) {
    __shared__ int best[threads];
    __shared__ Candidate selected;
    const int lane = threadIdx.x;
    const int count = counts[0];

    for (int result = 0; result < max_detections; ++result) {
        int candidate = -1;
        for (int index = lane; index < count; index += blockDim.x) {
            if (candidates[index].score > 0.0f && better(candidates, index, candidate))
                candidate = index;
        }
        best[lane] = candidate;
        __syncthreads();
        for (int width = threads / 2; width > 0; width /= 2) {
            if (lane < width && better(candidates, best[lane + width], best[lane]))
                best[lane] = best[lane + width];
            __syncthreads();
        }

        const int selected_index = best[0];
        if (selected_index < 0)
            break;

        if (lane == 0) {
            selected = candidates[selected_index];
            float* row = output + result * 6;
            row[0] = selected.left;
            row[1] = selected.top;
            row[2] = selected.right;
            row[3] = selected.bottom;
            row[4] = selected.score;
            row[5] = static_cast<float>(selected.category);
            counts[1] = result + 1;
        }
        __syncthreads();

        for (int index = lane; index < count; index += blockDim.x) {
            Candidate& other = candidates[index];
            if (index == selected_index ||
                (other.score > 0.0f && other.category == selected.category &&
                 intersection_over_union(selected, other) > iou_threshold))
                other.score = -1.0f;
        }
        __syncthreads();
    }
}
}

extern "C" std::size_t yolo_candidate_bytes(int rows) {
    return rows * sizeof(Candidate);
}

extern "C" cudaError_t yolo_gpu_postprocess(
    const float* predictions, int rows, int columns, float confidence, float iou_threshold,
    void* workspace, int* counts, float* output, int max_detections) {
    const cudaError_t cleared = cudaMemsetAsync(counts, 0, 2 * sizeof(int));
    if (cleared != cudaSuccess)
        return cleared;

    auto* candidates = static_cast<Candidate*>(workspace);
    select_candidates<<<(rows + threads - 1) / threads, threads>>>(
        predictions, rows, columns, confidence, candidates, counts);
    const cudaError_t selected = cudaGetLastError();
    if (selected != cudaSuccess)
        return selected;

    greedy_nms<<<1, threads>>>(candidates, counts, output, max_detections, iou_threshold);
    return cudaGetLastError();
}

namespace {
struct Interpolation {
    int low, high, first_weight, second_weight;
};

__device__ Interpolation linear_axis(int point, int length, double scale, bool horizontal) {
    constexpr int unit = 2048;
    const float coordinate = static_cast<float>((point + 0.5) * scale - 0.5);
    const int base = __float2int_rd(coordinate);
    const int low = max(0, min(base, length - 1));
    const int high = max(0, min(base + 1, length - 1));
    const float fraction = horizontal && low == high ? 0.0f : coordinate - base;
    if (horizontal && base < 0)
        return {0, 0, unit, 0};
    return {low, high, __float2int_rn((1.0f - fraction) * unit), __float2int_rn(fraction * unit)};
}

__global__ void letterbox(const unsigned char* image, int source_width, int source_height,
                          int resized_width, int resized_height, int left, int top,
                          int width, int height, double scale_x, double scale_y, float* tensor) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = width * height;
    if (index >= plane)
        return;

    const int x = index % width - left, y = index / width - top;
    int pixel[3] = {114, 114, 114};
    if (x >= 0 && x < resized_width && y >= 0 && y < resized_height) {
        if (source_width == resized_width && source_height == resized_height) {
            const auto* source = image + 3 * (y * source_width + x);
            for (int channel = 0; channel < 3; ++channel)
                pixel[channel] = source[channel];
        } else if (source_width == 2 * resized_width && source_height == 2 * resized_height) {
            const auto* row0 = image + 3 * (2 * y * source_width + 2 * x);
            const auto* row1 = row0 + 3 * source_width;
            for (int channel = 0; channel < 3; ++channel)
                pixel[channel] = (row0[channel] + row0[channel + 3] + row1[channel] + row1[channel + 3] + 2) / 4;
        } else {
            const Interpolation horizontal = linear_axis(x, source_width, scale_x, true);
            const Interpolation vertical = linear_axis(y, source_height, scale_y, false);
            const auto* row0 = image + 3 * vertical.low * source_width;
            const auto* row1 = image + 3 * vertical.high * source_width;
            for (int channel = 0; channel < 3; ++channel) {
                const int low_offset = 3 * horizontal.low + channel;
                const int high_offset = 3 * horizontal.high + channel;
                const int first = row0[low_offset] * horizontal.first_weight
                                + row0[high_offset] * horizontal.second_weight;
                const int second = row1[low_offset] * horizontal.first_weight
                                 + row1[high_offset] * horizontal.second_weight;
                // Match the fixed-point 8-bit interpolation used by OpenCV's INTER_LINEAR.
                const int first_weighted = (vertical.first_weight * (first >> 4)) >> 16;
                const int second_weighted = (vertical.second_weight * (second >> 4)) >> 16;
                pixel[channel] = (first_weighted + second_weighted + 2) >> 2;
            }
        }
    }
    for (int channel = 0; channel < 3; ++channel)
        tensor[channel * plane + index] = __fdiv_rn(static_cast<float>(pixel[2 - channel]), 255.0f);
}
}

extern "C" cudaError_t yolo_gpu_preprocess(
    const unsigned char* image, int source_width, int source_height,
    int resized_width, int resized_height, int left, int top, int width, int height, float* tensor) {
    const double scale_x = 1.0 / (static_cast<double>(resized_width) / source_width);
    const double scale_y = 1.0 / (static_cast<double>(resized_height) / source_height);
    letterbox<<<(width * height + threads - 1) / threads, threads>>>(
        image, source_width, source_height, resized_width, resized_height,
        left, top, width, height, scale_x, scale_y, tensor);
    return cudaGetLastError();
}
