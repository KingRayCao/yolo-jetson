# YOLO TensorRT inference

在装有 CUDA、TensorRT Python 绑定、OpenCV 和 NumPy 的 Linux 设备上直接运行。输入模型为 batch 1 的静态 YOLOv5 或 YOLOv7-tiny 检测 ONNX，引擎输出是 NMS 前的检测张量。输入分辨率取自引擎。

## 构建 FP32 引擎

```bash
bash scripts/benchmark_fp32.sh model.onnx model.engine
```

脚本从 PATH 查找 trtexec，可通过 `TRTEXEC` 指定程序路径。额外参数会传给 trtexec，JetPack 4.6 上可加 `--workspace=512`。已有本机可用的引擎时，可以直接运行推理。

## 导出 YOLOv7-tiny

在已安装 YOLOv7 v0.1 依赖、PyTorch 2.8、ONNX 和 onnxsim 的机器上，从官方 checkpoint 导出静态模型。随后在目标板上构建 TensorRT 引擎。

```bash
python3 scripts/export_yolov7_onnx.py /path/to/yolov7 yolov7-tiny.pt yolov7-tiny.onnx --size 640
bash scripts/benchmark_fp32.sh yolov7-tiny.onnx yolov7-tiny.engine --fp16 --workspace=512
```

## 推理并生成 COCO JSON

```bash
python3 scripts/detect.py model.engine images/ --output detections.json
```

图片参数接受单张文件或目录。数字文件名用作图像 ID，其他文件按顺序编号。传入 `--annotations` 可沿用 COCO 标注中的原始 ID。80 类模型默认采用 COCO 类别映射，其他模型可以按模型类别顺序传入 `--category-ids`。

输出使用 COCO 的原图像素坐标 `[x, y, width, height]`。用 `--conf` 和 `--iou` 调整默认的 0.25 置信度阈值及 0.45 NMS IoU 阈值。程序统计从已解码图片到检测结果的平均耗时和 FPS。系统找不到 CUDA 运行库时，可设置 `CUDART_LIBRARY` 指向实际库文件。

## CUDA 前处理和筛框

用本机 CUDA 工具链编译共享库，然后分别选择前处理和后处理位置。下面的 `sm_53` 适用于 Jetson Nano，其他设备使用对应的 CUDA 架构参数。

```bash
bash scripts/build_cuda_ops.sh build/libyolo_cuda.so -arch=sm_53
python3 scripts/detect.py model.engine images/ --cuda-library build/libyolo_cuda.so \
  --preprocess gpu --postprocess gpu --output runs/detections.json --timings runs/timings.json
```

前处理把 BGR 图像上传后，在 GPU 上完成 Letterbox、RGB 转换和归一化。后处理在设备端计算类别分数并做按类别 NMS，随后回传筛选出的框。CUDA 路径使用 FP32 输入和输出绑定，TensorRT 引擎可启用 FP16。

## COCO 评分

在装有 pycocotools 的 Python 环境中，用同一批图片的标注评分。

```bash
python3 scripts/evaluate_coco.py instances_val2017.json runs/detections.json --output runs/accuracy.json
```

评分输出 COCO AP，以及默认置信度 0.25、匹配 IoU 0.50 下的微平均 Precision/Recall、宏平均 Precision 和匹配框的平均 IoU。宏平均覆盖有有效标注或预测的类别。评估子集时用 `--image-ids` 提供整数图像 ID 的 JSON 数组。

## C++ 推理

安装 TensorRT 8 和 OpenCV 开发头文件后，可构建 CUDA 前后处理的原生入口。输入图片使用数字文件名作为 COCO ID。

```bash
mkdir -p build/native
cd build/native
cmake ../../native -DCUDA_ARCH=sm_53 -DCMAKE_BUILD_TYPE=Release
cmake --build .
cd ../..
build/native/yolo_detect model.engine 'images/*.jpg' runs/native_detections.json 0.001 0.45
```
