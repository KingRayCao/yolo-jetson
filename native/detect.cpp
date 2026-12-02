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
constexpr std::array<int, 80> category_ids = {{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
}};
constexpr int max_detections = 300;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct TrtLogger final : nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR)
            std::cerr << message << '\n';
    }
};

struct TrtDestroy {
    template <typename T>
    void operator()(T* object) const {
        if (object)
            object->destroy();
    }
};

template <typename T> using TrtPtr = std::unique_ptr<T, TrtDestroy>;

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

struct Detection {
    int image, category;
    float left, top, width, height, score;
};

class Detector {
public:
    explicit Detector(const char* filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open TensorRT engine");
        std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
        if (!engine_ || engine_->getNbBindings() != 2)
            throw std::runtime_error("Expected an engine with one input and one output");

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

        tensor_.reserve(sizeof(float) * 3 * height_ * width_);
        raw_.reserve(sizeof(float) * rows_ * columns_);
        workspace_.reserve(yolo_candidate_bytes(rows_));
        counters_.reserve(2 * sizeof(int));
        compact_.reserve(sizeof(float) * host_.size());
    }

    void detect(const cv::Mat& image, int image_id, float confidence, float iou,
                std::vector<Detection>& results) {
        const double gain = std::min(static_cast<double>(width_) / image.cols,
                                     static_cast<double>(height_) / image.rows);
        const int resized_width = static_cast<int>(std::nearbyint(image.cols * gain));
        const int resized_height = static_cast<int>(std::nearbyint(image.rows * gain));
        const float pad_x = (width_ - resized_width) / 2.0f;
        const float pad_y = (height_ - resized_height) / 2.0f;
        const std::size_t bytes = image.total() * image.elemSize();
        source_.reserve(bytes);
        check(cudaMemcpy(source_.as<void>(), image.data, bytes, cudaMemcpyHostToDevice));
        check(yolo_gpu_preprocess(
            source_.as<unsigned char>(), image.cols, image.rows, resized_width, resized_height,
            static_cast<int>(std::nearbyint(pad_x - 0.1)),
            static_cast<int>(std::nearbyint(pad_y - 0.1)), width_, height_, tensor_.as<float>()));
        check(cudaDeviceSynchronize());
        void* bindings[2];
        bindings[input_] = tensor_.as<void>();
        bindings[output_] = raw_.as<void>();
        if (!context_->executeV2(bindings))
            throw std::runtime_error("TensorRT execution failed");
        check(yolo_gpu_postprocess(raw_.as<float>(), rows_, columns_, confidence, iou,
                                   workspace_.as<void>(), counters_.as<int>(), compact_.as<float>(), max_detections));
        check(cudaMemcpy(host_.data(), compact_.as<float>(), sizeof(float) * host_.size(), cudaMemcpyDeviceToHost));
        int count = 0;
        check(cudaMemcpy(&count, counters_.as<int>() + 1, sizeof(count), cudaMemcpyDeviceToHost));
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
            const cv::Mat image = cv::imread(path);
            if (image.empty())
                throw std::runtime_error("Cannot decode " + std::string(path));
            const std::size_t slash = path.find_last_of("/\\");
            const int image_id = std::stoi(std::string(path.substr(slash + 1)));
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
