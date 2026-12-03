#!/usr/bin/env bash
# 编译 cuda/yolo_ops.cu 为位置无关共享库（如 build/libyolo_cuda.so），
# 供 Python 推理脚本通过 ctypes 调用 GPU 前处理与并行 NMS。
# Jetson Nano 示例：bash scripts/build_cuda_ops.sh build/libyolo_cuda.so -arch=sm_53
set -euo pipefail

if [ "$#" -lt 1 ]; then
    printf 'Usage: bash %s OUTPUT.so [nvcc options...]\n' "$0" >&2
    exit 2
fi

output=$1
shift
source_dir=$(cd -- "$(dirname -- "$0")/../cuda" && pwd)
mkdir -p -- "$(dirname -- "$output")"
# 开启 O3 优化并关闭乘加融合（--fmad=false），确保与 CPU/OpenCV 数值对齐
"${NVCC:-nvcc}" -O3 --fmad=false --cudart shared --shared -Xcompiler -fPIC \
    "$@" "$source_dir/yolo_ops.cu" -o "$output"
