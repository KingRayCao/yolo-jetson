#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    printf 'Usage: bash %s OUTPUT.so [nvcc options...]\n' "$0" >&2
    exit 2
fi

output=$1
shift
source_dir=$(cd -- "$(dirname -- "$0")/../cuda" && pwd)
mkdir -p -- "$(dirname -- "$output")"
"${NVCC:-nvcc}" -O3 --fmad=false --cudart shared --shared -Xcompiler -fPIC \
    "$@" "$source_dir/yolo_ops.cu" -o "$output"
