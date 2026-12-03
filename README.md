# Jetson Nano 上的 YOLO 目标检测部署与加速实验

[![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Jetson%20Nano-76B900)]()
[![TensorRT](https://img.shields.io/badge/TensorRT-8.2.1%20%7C%20CUDA%2010.2-blue)]()
[![Dataset](https://img.shields.io/badge/Dataset-COCO%202017%20val5k-orange)]()

本项目完成 **NVIDIA Jetson Nano（L4T 32.7.1 / CUDA 10.2 / TensorRT 8.2.1 / MAXN 模式）** 上基于 YOLO（YOLOv5s v7.0 与 YOLOv7-tiny v0.1）的目标检测端到端部署、软硬件协同加速、精度/吞吐全量评估、416 分辨率微调与知识蒸馏消融，以及支持批量上传与并排对比的实时照片推理网页演示。

---

## 一、核心实验结论总览

在同一块 Jetson Nano 开发板上（COCO 2017 `val2017` 全量 5,000 张实测，计时涵盖预处理、传输、TensorRT 推理与后处理，不含 SD 卡读图与 JPEG 解码）：

| 场景选型 | 推荐配置 | 端到端系统 FPS | 单图总时延 | COCO AP | 精确率 (Precision) | 匹配框 mIoU | 相对基线提速 |
|---|---|---:|---:|---:|---:|---:|---:|
| **初始基线** | YOLOv5s 640 · FP32 · CPU 前/后处理 | 5.94 FPS | 168.36 ms | 36.56 | 71.99% | 82.57% | 1.00× |
| **精度优先** | **YOLOv5s 640 · FP16 · 全 GPU (CUDA)** | **11.33 FPS** | **88.24 ms** | **36.57** | 71.96% | 82.56% | **1.91×（无损）** |
| **均衡折中** | **YOLOv7-tiny 640 · FP16 · 全 GPU (CUDA)** | **14.01 FPS** | **71.39 ms** | **36.32** | 72.67% | **83.30%** | **2.36×** |
| **极致速度** | **YOLOv5s 416 · FP16 · 全 GPU (CUDA)** | **22.93 FPS** | **43.61 ms** | **33.63** | 72.85% | 82.17% | **3.86×** |

- **前/后处理全 GPU 化**：自研 [cuda/yolo_ops.cu](cuda/yolo_ops.cu) 实现定点 8-bit 像素级对齐预处理（提速 **8.2×**，13.22 → 1.61 ms，与 OpenCV 零误差）与两阶段共享内存并行 NMS（提速 **6.7×**，33.35 → 4.95 ms，端到端 P95 延迟压降 **44.7%**）；416 全量流水线中 **90%** 时间用于纯 TensorRT 计算（39.19 / 43.61 ms）。
- **C++ 原生验证与内存开销**：原生 [native/detect.cpp](native/detect.cpp) 在 500 张抽样上与 Python CUDA 逐框一致（45,605 框最大坐标差约 5×10⁻⁷ px），吞吐达 **11.60 FPS**；整板运行峰值 RAM 约 **2.59–2.64 GB**，`cudaMemGetInfo` 测得引擎及缓冲区净显存占用 **658.45 MiB**。
- **416 微调与蒸馏实证**：在 116,287 张训练集上系统对比冻结骨干（33.31 AP）、全网微调（33.00 AP）与 640→416 知识蒸馏（32.24 AP），均略低于原始预训练权重（33.64 AP），证实 **416 部署应直接保留原始权重**。

![板端七组速度与检测精度帕累托图](results/figures/accuracy_fps.png)

---

## 二、核心实测指标汇总

### 1. TensorRT 纯引擎基准（`trtexec` 全套 8 项指标与体积）

> 200 次迭代统计（`--iterations=200 --warmUp=500 --avgRuns=100`），FP16 引擎允许 TensorRT 选用 FP16 计算核，I/O 绑定保留 FP32 以无缝直连 CUDA 前后处理；模型与引擎体积按 MiB（1,048,576 B）换算。

| 静态引擎 | 引擎体积 (MiB) | Throughput (qps) | Latency mean / P99 (ms) | GPU Compute (ms) | Enqueue (ms) | H2D (ms) | D2H (ms) | Total Host Walltime (s) | Total GPU Compute (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv5s 640 FP32 | 44.49 | 8.17 | 122.35 / 123.58 | 121.03 | 4.91 | 0.50 | 0.83 | 24.47 | 24.20 |
| YOLOv5s 640 FP16 | **19.71** | 12.01 | 83.27 / 84.49 | 81.95 | 5.39 | 0.49 | 0.83 | 16.66 | 16.39 |
| **YOLOv5s 416 FP16** | 22.61 | **25.44** | **39.29 / 40.51** | **38.73** | 5.41 | 0.21 | 0.36 | **7.86** | **7.75** |
| YOLOv7-tiny 640 FP16 | 21.34 | 14.93 | 66.98 / 68.18 | 65.66 | 5.20 | 0.49 | 0.83 | 13.40 | 13.13 |

- 原始权重与 ONNX 体积对照：`yolov5s.pt` 14.12 MiB → `yolov5s_fp32.onnx` 28.00 MiB / `yolov5s_416.onnx` 27.78 MiB；`yolov7-tiny.pt` 12.05 MiB → `yolov7_tiny_640.onnx` 23.84 MiB。

### 2. 板端 7 组全量主实验（COCO `val2017` · 5,000 张）

| 编号 | 模型 · 输入 · 精度 · 前/后处理 | 系统 FPS | ms/图 | AP | AP50 | AP 小 | AP 中 | AP 大 | 精确率 (微/宏 %) | 匹配框 mIoU % | 峰值 RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| J1 | v5s 640 · FP32 · CPU / CPU | 5.94 | 168.36 | 36.56 | 56.68 | 20.75 | 41.51 | 47.68 | 71.99 / 66.36 | 82.57 | 2628 |
| J2 | v5s 640 · FP16 · CPU / CPU | 7.75 | 128.96 | 36.57 | 56.71 | 20.74 | 41.64 | 47.72 | 71.96 / 66.30 | 82.56 | 2637 |
| J3 | v5s 640 · FP16 · CPU / GPU | 10.00 | 99.96 | 36.57 | 56.71 | 20.74 | 41.64 | 47.71 | 71.96 / 66.30 | 82.56 | 2638 |
| **J4** | **v5s 640 · FP16 · GPU / GPU** | **11.33** | **88.24** | **36.57** | **56.71** | **20.74** | **41.64** | 47.71 | 71.96 / 66.30 | 82.56 | 2633 |
| J5 | v5s 416 · FP16 · CPU / CPU | 14.00 | 71.43 | 33.63 | 52.48 | 13.20 | 36.54 | 52.40 | 72.85 / 67.58 | 82.17 | 2589 |
| **J6** | **v5s 416 · FP16 · GPU / GPU** | **22.93** | **43.61** | 33.63 | 52.48 | 13.20 | 36.54 | **52.40** | **72.85 / 67.58** | 82.17 | 2609 |
| **J7** | **v7-tiny 640 · FP16 · GPU / GPU** | **14.01** | **71.39** | **36.32** | 54.81 | 18.10 | 40.60 | 50.29 | 72.67 / 67.27 | **83.30** | 2630 |

### 3. 瓶颈拆解与 416 微调消融

| 416 评估方案（工作站同口径 FP32 · `val2017` 5,000 张） | AP | AP50 | AP 小 | AP 大 | ΔAP (点) | 配对 95% 置信区间 | 精确率 % | 召回率 % | mIoU % |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **原始预训练权重（推荐保留）** | **33.64** | **52.47** | 13.10 | **52.39** | +0.00 | 基准 | **72.86** | 50.31 | **82.18** |
| 首轮 24k 全网试训（LR 0.001） | 31.34 | 50.26 | 12.15 | 47.54 | -2.30 | — | 68.70 | 50.40 | 81.24 |
| 正式 A · 116k 冻结骨干 0–9 层与 BN（LR 0.0003） | 33.31 | 52.26 | **13.17** | 51.59 | -0.33 | -0.51 ～ -0.15 | 69.64 | **51.84** | 81.67 |
| 正式 B · 116k 全网微调（LR 0.0003） | 33.00 | 51.93 | 13.08 | 50.59 | -0.64 | -0.92 ～ -0.36 | 69.25 | 51.60 | 81.61 |
| 正式 C · 116k 640→416 知识蒸馏（w=0.1） | 32.24 | 50.88 | 12.58 | 48.96 | -1.40 | -1.76 ～ -1.04 | 71.07 | 49.55 | 81.66 |

| 端到端阶段耗时拆解 | 416 微调逐轮曲线与 COCO 评测 |
|---|---|
| ![端到端阶段耗时拆解](results/figures/pipeline_latency.png) | ![416 微调消融对比](results/figures/coco_416_ablation.png) |

| 板端图像 139 实测叠框 | Jetson Nano 实时照片推理网页 |
|---|---|
| ![图像 139 实测结果](results/figures/sample_detections_139.png) | ![Jetson 照片推理网页实机截图](results/figures/photo_inference_jetson.png) |

更多详细数据表与分析见 [完整实验报告](results/REPORT.md) 及 [results/tables/](results/tables/)。

---

## 三、仓库目录结构

```text
yolo-jetson/
├── cuda/                        # 自研 CUDA C++ 核函数（定点对齐预处理 + 两阶段并行 NMS）
│   ├── yolo_ops.h
│   └── yolo_ops.cu
├── native/                      # 原生 C++ TensorRT + CUDA 端到端推理程序
│   ├── CMakeLists.txt
│   └── detect.cpp
├── scripts/                     # 引擎构建、推理评测、导出适配、微调蒸馏与网页演示脚本
│   ├── benchmark_fp32.sh        # trtexec 构建引擎与 200 次基准测试封装
│   ├── build_cuda_ops.sh        # nvcc 编译 libyolo_cuda.so 共享库
│   ├── cuda_ops.py              # Python ctypes 调用 CUDA 前/后处理核
│   ├── detect.py                # TensorRT 推理主程序（支持 CPU/GPU 灵活切换与分段计时）
│   ├── evaluate_coco.py         # COCOeval AP + 固定工作点 Precision / Recall / mIoU 评测
│   ├── evaluate_yolov5.py       # 工作站同口径 PyTorch FP32 独立复评
│   ├── export_yolov7_onnx.py    # YOLOv7-tiny v0.1 静态解码 ONNX opset 12 导出
│   ├── prepare_coco_finetune.py # COCO train2017 无重叠训练/内部开发集划分
│   ├── train_yolov5_416.py      # 416 冻结骨干 / 全网微调 / 蒸馏统一训练入口
│   ├── yolov5_distillation.py   # 640→416 跨分辨率知识蒸馏前向与损失实现
│   ├── photo_demo.py            # 实时照片推理 HTTP 后端（支持 TensorRT 与 ONNX Runtime）
│   └── photo_demo.html          # 批量照片队列上传、阈值调节与并排对比前端界面
└── results/                     # 轻量实验成果归档（完整报告、核心图表与 CSV 数据表）
    ├── REPORT.md
    ├── figures/
    └── tables/
```

---

## 四、复现与使用说明

在装有 CUDA、TensorRT Python 绑定、OpenCV 和 NumPy 的 Linux 设备（如 Jetson Nano）上直接运行。输入模型为 batch 1 的静态 YOLOv5 或 YOLOv7-tiny 检测 ONNX，引擎输出为 NMS 前的解码检测张量，输入分辨率自动从引擎读取。

### 1. 上传照片进行实时检测（支持批量队列与并排对比）

在有引擎的设备上启动网页服务。浏览器打开 `http://127.0.0.1:8765/`，上传或拖入单张/多张 JPG、PNG 照片即可并排查看检测框、中文类别、置信度与单图耗时，拖动阈值滑块可实时重检。

```bash
python3 scripts/photo_demo.py model.engine --sample example.jpg
```

`--sample` 可省略。TensorRT 模式可加 `--cuda-library build/libyolo_cuda.so` 启用 CUDA 全流程前后处理。在另一台电脑访问时，可通过 `ssh -N -L 8765:127.0.0.1:8765 user@device` 转发端口。

无开发板时，亦可在普通电脑上使用 ONNX Runtime 运行同一静态 FP32 ONNX 网页演示：

```bash
python -m pip install onnxruntime numpy opencv-python-headless
python scripts/photo_demo.py model.onnx --name YOLOv5s
```

### 2. 构建 TensorRT 引擎与 `trtexec` 基准

```bash
bash scripts/benchmark_fp32.sh model.onnx model.engine
# 启用 FP16（JetPack 4.6 可附带 --workspace=512）
bash scripts/benchmark_fp32.sh model.onnx model_fp16.engine --fp16 --workspace=512
```

脚本自动从 `PATH` 查找 `trtexec`，也可通过环境变量 `TRTEXEC` 指定路径。

### 3. 导出 YOLOv7-tiny 静态解码 ONNX

在装有 YOLOv7 v0.1 依赖、PyTorch 2.8、ONNX 和 `onnxsim` 的机器上导出后，于目标板构建引擎：

```bash
python3 scripts/export_yolov7_onnx.py /path/to/yolov7 yolov7-tiny.pt yolov7-tiny.onnx --size 640
bash scripts/benchmark_fp32.sh yolov7-tiny.onnx yolov7-tiny.engine --fp16 --workspace=512
```

### 4. 编译 CUDA 前/后处理共享库并运行推理

针对 Jetson Nano 使用 `-arch=sm_53`（其他 GPU 请换为对应计算能力架构）：

```bash
bash scripts/build_cuda_ops.sh build/libyolo_cuda.so -arch=sm_53
python3 scripts/detect.py model.engine images/ \
  --cuda-library build/libyolo_cuda.so \
  --preprocess gpu --postprocess gpu \
  --conf 0.001 --iou 0.45 \
  --output runs/detections.json --timings runs/timings.json
```

也可省略 `--cuda-library` 直接以 CPU 模式运行；传入 `--annotations instances_val2017.json` 可严格对齐 COCO 图像 ID。

### 5. COCO 精度、Precision 与匹配框 mIoU 评分

```bash
python3 scripts/evaluate_coco.py instances_val2017.json runs/detections.json --output runs/accuracy.json
```

在训练工作站上直接以同口径 FP32 复评 YOLOv5 `.pt` 权重：

```bash
python scripts/evaluate_yolov5.py /path/to/yolov5 model.pt /path/to/coco/val2017 \
  /path/to/coco/annotations/instances_val2017.json runs/eval/val2017 --size 416
```

### 6. 在训练机上运行 416 微调与 640→416 知识蒸馏

```bash
# 1. 从 COCO train2017 划分固定 2,000 张内部开发集与 116,287 张训练集
python scripts/prepare_coco_finetune.py /path/to/coco runs/coco_split --dev-images 2000 --seed 42

# 2. 冻结骨干（neck_detect）与全网微调（full）
for variant in neck_detect full; do
  python scripts/train_yolov5_416.py --yolov5 /path/to/yolov5 --weights yolov5s.pt \
    --data runs/coco_split/train.yaml --project runs/train --variant "$variant" \
    --size 416 --lr 0.0003 --batch-size 24 --epochs 5
done

# 3. 640 教师 → 416 学生跨分辨率知识蒸馏
python scripts/train_yolov5_416.py --yolov5 /path/to/yolov5 --data runs/coco_split/train.yaml \
  --weights yolov5s.pt --project runs/train --variant distill --teacher yolov5s.pt \
  --teacher-size 640 --size 416 --distill-weight 0.1
```

### 7. 原生 C++ TensorRT + CUDA 推理

```bash
mkdir -p build/native && cd build/native
cmake ../../native -DCUDA_ARCH=sm_53 -DCMAKE_BUILD_TYPE=Release
cmake --build .
cd ../..
build/native/yolo_detect model.engine 'images/*.jpg' runs/native_detections.json 0.001 0.45
```
