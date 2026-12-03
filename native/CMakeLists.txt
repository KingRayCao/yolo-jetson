# 原生 C++ TensorRT + CUDA 目标检测程序构建配置
# 在 Jetson Nano 上编译示例：cmake ../../native -DCUDA_ARCH=sm_53 -DCMAKE_BUILD_TYPE=Release
cmake_minimum_required(VERSION 3.10)
project(yolo_detect LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 11)
# 可选 CUDA 计算能力架构（Jetson Nano 为 sm_53）
set(CUDA_ARCH "" CACHE STRING "Optional nvcc architecture, for example sm_53")
# 仅依赖 OpenCV 图像解码与基础矩阵组件
find_package(OpenCV 4 REQUIRED COMPONENTS core imgcodecs)
# 查找 TensorRT 头文件与运行时库（libnvinfer）
find_path(TENSORRT_INCLUDE NvInfer.h)
find_library(TENSORRT_RUNTIME nvinfer)
if(NOT TENSORRT_INCLUDE OR NOT TENSORRT_RUNTIME)
    message(FATAL_ERROR "TensorRT development headers and libnvinfer are required")
endif()

add_executable(yolo_detect detect.cpp ../cuda/yolo_ops.cu)
target_include_directories(yolo_detect PRIVATE
    ../cuda "${TENSORRT_INCLUDE}" ${OpenCV_INCLUDE_DIRS} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(yolo_detect PRIVATE "${TENSORRT_RUNTIME}" ${OpenCV_LIBS})
# 禁用 CUDA 乘加融合（--fmad=false），保证与 CPU 端严格数值一致
target_compile_options(yolo_detect PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
if(CUDA_ARCH)
    target_compile_options(yolo_detect PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-arch=${CUDA_ARCH}>)
endif()
