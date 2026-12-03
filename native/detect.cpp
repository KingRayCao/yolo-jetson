/**
 * @file detect.cpp
 * @brief 原生 C++ TensorRT + CUDA 端到端目标检测入口。
 *
 * 功能：
 * 1. 加载静态序列化 TensorRT 引擎（支持 YOLOv5s / YOLOv7-tiny 等 80 类 COCO 解码输出）；
 * 2. 使用 cudaMemGetInfo 精确统计引擎与缓冲区创建的净显存占用；
 * 3. 调用 cuda/yolo_ops.cu 完成全流程 GPU 预处理、TensorRT 推理与 GPU 并行 NMS；
 * 4. 统计不含磁盘读图与 JPEG 解码的端到端延迟与 FPS，并导出 COCO JSON 检测结果。
 */
#include "yolo_ops.h"

#include <NvInfer.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// 模型 0..79 类索引到官方 COCO 非连续 category_id（1..90）的映射表
constexpr std::array<int, 80> category_ids = {{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
}};
// 单张图片最大保留检测框数量
constexpr int max_detections = 300;

// CUDA 运行时调用错误检查辅助函数
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// 精简 TensorRT 日志器，仅输出错误及以上级别信息
struct TrtLogger final : nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR)
            std::cerr << message << '\n';
    }
};

// TensorRT 8.x 对象 RAII 释放删除器
struct TrtDestroy {
    template <typename T>
    void operator()(T* object) const {
        if (object)
            object->destroy();
    }
};

template <typename T> using TrtPtr = std::unique_ptr<T, TrtDestroy>;

// 可按需扩容的 RAII 设备端显存缓冲区，避免逐图重复 cudaMalloc/cudaFree
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(address_); }

    void reserve(std::size_t bytes) {
        if (bytes <= capacity_)
            return;
        check(cudaFree(address_));
        address_ = nullptr;
        capacity_ = 0;
        check(cudaMalloc(&address_, bytes));
        capacity_ = bytes;
    }

    template <typename T> T* as() const { return static_cast<T*>(address_); }

private:
    void* address_ = nullptr;
    std::size_t capacity_ = 0;
};

// 映射到原图坐标系的单条 COCO 检测记录
struct Detection {
    int image, category;
    float left, top, width, height, score;
};

// 封装 TensorRT 引擎加载、全 GPU 推理与结果还原的核心检测器
class Detector {
public:
    explicit Detector(const char* filename) {
        // 读取反序列化静态 TensorRT 引擎文件
        std::ifstream file(filename, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open TensorRT engine");
        std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
        if (!engine_ || engine_->getNbBindings() != 2)
            throw std::runtime_error("Expected an engine with one input and one output");

        // 校验输入为 FP32 [1, 3, H, W]、输出为 FP32 [1, N, 85] 的静态绑定形状
        input_ = engine_->bindingIsInput(0) ? 0 : 1;
        output_ = 1 - input_;
        const auto in = engine_->getBindingDimensions(input_);
        const auto out = engine_->getBindingDimensions(output_);
        if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3 || in.d[2] <= 0 || in.d[3] <= 0 ||
            out.nbDims != 3 || out.d[0] != 1 || out.d[1] <= 0 || out.d[2] != 85 ||
            engine_->getBindingDataType(input_) != nvinfer1::DataType::kFLOAT ||
            engine_->getBindingDataType(output_) != nvinfer1::DataType::kFLOAT)
            throw std::runtime_error("Expected FP32 1x3xHxW input and a decoded COCO YOLO output");

        height_ = in.d[2];
        width_ = in.d[3];
        rows_ = out.d[1];
        columns_ = out.d[2];
        context_.reset(engine_->createExecutionContext());
        if (!context_)
            throw std::runtime_error("Could not create the TensorRT execution context");

        // 预先一次性分配全部设备端推理与前后处理工作缓冲区
        tensor_.reserve(sizeof(float) * 3 * height_ * width_);
        raw_.reserve(sizeof(float) * rows_ * columns_);
        workspace_.reserve(yolo_candidate_bytes(rows_));
        counters_.reserve(2 * sizeof(int));
        compact_.reserve(sizeof(float) * host_.size());
    }

    // 对单张已解码 BGR 图像执行全 GPU 推理，并将检测框逆映射回原图坐标
    void detect(const cv::Mat& image, int image_id, float confidence, float iou,
                std::vector<Detection>& results) {
        // 1. 计算与 YOLOv5 / OpenCV 对齐的 Letterbox 等比缩放及左右/上下灰边偏移
        const double gain = std::min(static_cast<double>(width_) / image.cols,
                                     static_cast<double>(height_) / image.rows);
        const int resized_width = static_cast<int>(std::nearbyint(image.cols * gain));
        const int resized_height = static_cast<int>(std::nearbyint(image.rows * gain));
        const float pad_x = (width_ - resized_width) / 2.0f;
        const float pad_y = (height_ - resized_height) / 2.0f;

        // 2. 上传原始 BGR 图像并在 GPU 上融合完成缩放、补边、转 RGB 与归一化
        const std::size_t bytes = image.total() * image.elemSize();
        source_.reserve(bytes);
        check(cudaMemcpy(source_.as<void>(), image.data, bytes, cudaMemcpyHostToDevice));
        check(yolo_gpu_preprocess(
            source_.as<unsigned char>(), image.cols, image.rows, resized_width, resized_height,
            static_cast<int>(std::nearbyint(pad_x - 0.1)),
            static_cast<int>(std::nearbyint(pad_y - 0.1)), width_, height_, tensor_.as<float>()));
        check(cudaDeviceSynchronize());

        // 3. 执行 TensorRT 静态引擎前向推理
        void* bindings[2];
        bindings[input_] = tensor_.as<void>();
        bindings[output_] = raw_.as<void>();
        if (!context_->executeV2(bindings))
            throw std::runtime_error("TensorRT execution failed");

        // 4. 在设备端直接执行筛框与同类 NMS，仅拷回最多 300 个保留结果
        check(yolo_gpu_postprocess(raw_.as<float>(), rows_, columns_, confidence, iou,
                                   workspace_.as<void>(), counters_.as<int>(), compact_.as<float>(), max_detections));
        check(cudaMemcpy(host_.data(), compact_.as<float>(), sizeof(float) * host_.size(), cudaMemcpyDeviceToHost));
        int count = 0;
        check(cudaMemcpy(&count, counters_.as<int>() + 1, sizeof(count), cudaMemcpyDeviceToHost));

        // 5. 将 Letterbox 坐标系下的角点框逆映射为原图 COCO [x, y, width, height]
        for (int index = 0; index < count; ++index) {
            const float* box = host_.data() + 6 * index;
            auto scale = [gain](float position, float padding, int maximum) {
                const float value = (position - padding) / static_cast<float>(gain);
                return std::max(0.0f, std::min(value, static_cast<float>(maximum)));
            };
            const float left = scale(box[0], pad_x, image.cols), top = scale(box[1], pad_y, image.rows);
            results.push_back({image_id, category_ids[static_cast<int>(box[5])], left, top,
                scale(box[2], pad_x, image.cols) - left, scale(box[3], pad_y, image.rows) - top, box[4]});
        }
    }

private:
    TrtLogger logger_;
    TrtPtr<nvinfer1::IRuntime> runtime_;
    TrtPtr<nvinfer1::ICudaEngine> engine_;
    TrtPtr<nvinfer1::IExecutionContext> context_;
    Buffer source_, tensor_, raw_, workspace_, counters_, compact_;
    std::array<float, max_detections * 6> host_{};
    int input_, output_, width_, height_, rows_, columns_;
};

// 将全部检测结果写出为标准 COCOeval JSON 数组
void save_results(const char* path, const std::vector<Detection>& detections) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("Cannot write detection JSON");
    out << std::setprecision(9) << "[\n";
    const char* separator = "";
    for (const auto& row : detections) {
        out << separator << "{\"image_id\":" << row.image << ",\"category_id\":" << row.category
            << ",\"bbox\":[" << row.left << ',' << row.top << ',' << row.width << ',' << row.height
            << "],\"score\":" << row.score << '}';
        separator = ",\n";
    }
    out << "\n]\n";
}
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "Usage: yolo_detect ENGINE 'IMAGE_GLOB' OUTPUT.json [CONFIDENCE] [NMS_IOU]\n";
        return 2;
    }
    try {
        const float confidence = argc >= 5 ? std::stof(argv[4]) : 0.25f;
        const float iou = argc == 6 ? std::stof(argv[5]) : 0.45f;
        std::vector<cv::String> files;
        cv::glob(argv[2], files);
        if (files.empty())
            throw std::runtime_error("No images matched the input path");

        // 记录引擎及缓冲区初始化前后的可用显存，用于精确汇报 Memory Use
        std::size_t free_before = 0, free_after = 0, total = 0;
        check(cudaMemGetInfo(&free_before, &total));
        Detector model(argv[1]);
        check(cudaMemGetInfo(&free_after, &total));
        std::cout << "CUDA free bytes before engine and buffers: " << free_before
                  << "\nCUDA free bytes after engine and buffers: " << free_after << '\n';

        std::vector<Detection> results;
        double seconds = 0;
        for (std::size_t index = 0; index < files.size(); ++index) {
            const auto& path = files[index];
            // 磁盘读取与 JPEG 解码在计时区间之外
            const cv::Mat image = cv::imread(path);
            if (image.empty())
                throw std::runtime_error("Cannot decode " + std::string(path));
            const std::size_t slash = path.find_last_of("/\\");
            const int image_id = std::stoi(std::string(path.substr(slash + 1)));
            // 首张图片先做一次不计时的 CUDA / TensorRT 预热
            if (index == 0) {
                model.detect(image, image_id, confidence, iou, results);
                results.clear();
            }
            const auto start = std::chrono::steady_clock::now();
            model.detect(image, image_id, confidence, iou, results);
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        save_results(argv[3], results);
        std::cout << files.size() << " images, " << results.size() << " detections\n"
                  << "End-to-end: " << 1000 * seconds / files.size() << " ms/image, "
                  << files.size() / seconds << " FPS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
