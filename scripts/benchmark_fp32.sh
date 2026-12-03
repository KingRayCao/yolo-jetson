#!/usr/bin/env bash
# 使用 TensorRT 官方 trtexec 工具从静态 ONNX 构建引擎并执行 200 次基准测速。
# 额外参数（如 --fp16 --workspace=512）会原样透传给 trtexec。
set -euo pipefail

if [ "$#" -lt 2 ]; then
    printf 'Usage: bash %s MODEL.onnx OUTPUT.engine [trtexec options...]\n' "$0" >&2
    exit 2
fi

model=$1
engine=$2
shift 2
# 优先读取 TRTEXEC 环境变量，否则从 PATH 或 Jetson 默认安装目录查找 trtexec
trtexec="${TRTEXEC:-$(command -v trtexec || true)}"
trtexec="${trtexec:-/usr/src/tensorrt/bin/trtexec}"
mkdir -p -- "$(dirname -- "$engine")"
# 禁用 TF32 以保证 FP32/FP16 口径一致；预热 500 ms 后连续执行 200 次（每 100 次报告均值）
"$trtexec" --onnx="$model" --saveEngine="$engine" --noTF32 \
    --iterations=200 --duration=0 --warmUp=500 --avgRuns=100 --useSpinWait "$@"
