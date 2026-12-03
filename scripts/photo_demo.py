"""提供静态 COCO YOLO 模型的照片上传实时检测 HTTP 服务。

自动按模型后缀切换两种运行后端：
1. `.engine`：在 Jetson Nano 上调用 TensorRT 引擎（配合 --cuda-library 启用全 GPU 前后处理）；
2. `.onnx`：在无开发板的普通电脑上通过 ONNX Runtime CPU 运行，便于离线交接演示。
配套前端 scripts/photo_demo.html 支持单图/批量照片队列上传、动态阈值调节与并排结果展示。
"""

import argparse
import json
import mimetypes
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from detect import COCO_IDS, detections, open_engine, prepare


# COCO 80 个官方 category_id 对应的中文类别名称，供网页叠加显示
LABELS = dict(zip(COCO_IDS, (
    "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 "
    "鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪板 "
    "球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 餐刀 勺子 碗 香蕉 "
    "苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 "
    "电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 "
    "泰迪熊 吹风机 牙刷"
).split()))
# 单次上传照片体积上限（24 MB），防止异常请求占满嵌入式内存
MAX_BYTES = 24 * 1024 * 1024


@contextmanager
def open_model(path, cuda_library):
    """按文件类型打开 TensorRT 引擎或 ONNX Runtime 会话，返回统一的单图预测函数与输入形状。"""
    if path.suffix.lower() == ".engine":
        mode = "gpu" if cuda_library else "cpu"
        with open_engine(path, COCO_IDS, cuda_library, mode, mode) as (infer, shape):
            def predict(image, confidence):
                found, timing = infer(image, 0, confidence, 0.45)
                return found, timing["end_to_end_ms"]

            yield predict, shape, "TensorRT · GPU"
        return

    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_tensor, = session.get_inputs()
    shape = input_tensor.shape
    if shape[:2] != [1, 3] or not all(isinstance(n, int) for n in shape):
        raise ValueError("Expected a static 1x3xHxW model input")
    if session.get_outputs()[0].shape[-1] != len(COCO_IDS) + 5:
        raise ValueError("Expected raw YOLO predictions for the 80 COCO classes")

    def predict(image, confidence):
        """ONNX Runtime CPU 推理路径，复用与板端一致的 Letterbox 预处理与同类 NMS。"""
        start = time.perf_counter()
        batch, gain, pad = prepare(image, shape[-2:], np.float32)
        output, = session.run(None, {input_tensor.name: batch})
        found = detections(output, 0, image.shape, gain, pad, confidence, 0.45, COCO_IDS)
        return found, 1000 * (time.perf_counter() - start)

    yield predict, shape, "ONNX Runtime · CPU"


class PhotoServer(ThreadingMixIn, HTTPServer):
    """多线程 HTTP 服务器，允许并发响应静态页面请求并通过锁串行化 GPU 推理。"""
    daemon_threads = True


class PhotoHandler(BaseHTTPRequestHandler):
    """处理前端页面（/）、模型元数据（/api/model）、示例图（/sample）与推理接口（/api/detect）。"""

    def reply(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        self.reply(status, "application/json; charset=utf-8", json.dumps(value).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", self.server.page)
        elif path == "/api/model":
            self.json(200, self.server.info)
        elif path == "/sample" and self.server.sample:
            sample = self.server.sample
            self.reply(200, mimetypes.guess_type(sample.name)[0] or "image/jpeg", sample.read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/detect":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            confidence = float(parse_qs(url.query).get("conf", ["0.25"])[0])
            if not 0 <= confidence <= 1:
                raise ValueError
        except ValueError:
            self.json(400, {"error": "照片长度或置信度阈值无效。"})
            return
        if not 0 < size <= MAX_BYTES:
            self.json(413, {"error": "请选择一张小于 24 MB 的照片。"})
            return
        # 内存中直接解码上传的 JPG/PNG 字节流，不写临时磁盘文件
        encoded = np.frombuffer(self.rfile.read(size), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if image is None:
            self.json(400, {"error": "无法读取这张图片，请选择 JPG 或 PNG 照片。"})
            return
        # TensorRT 执行上下文非线程安全，使用互斥锁串行执行推理
        with self.server.model_lock:
            found, elapsed = self.server.predict(image, confidence)
        self.json(200, {
            "width": image.shape[1], "height": image.shape[0], "elapsed_ms": round(elapsed, 1),
            "detections": [{"label": LABELS[d["category_id"]], "category_id": d["category_id"],
                            "score": d["score"], "bbox": d["bbox"]} for d in found],
        })


def main():
    """命令行入口：加载模型并启动本地照片上传推理服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="TensorRT .engine or FP32 .onnx, raw COCO output")
    parser.add_argument("--name", help="Model name shown on the page")
    parser.add_argument("--sample", type=Path, help="Optional example photo")
    parser.add_argument("--cuda-library", type=Path, help="TensorRT CUDA preprocessing and NMS library")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with open_model(args.model, args.cuda_library) as (predict, shape, runtime):
        server = PhotoServer((args.host, args.port), PhotoHandler)
        server.page = Path(__file__).with_name("photo_demo.html").read_bytes()
        server.predict = predict
        server.model_lock = Lock()
        server.sample = args.sample
        server.info = {"name": args.name or args.model.stem, "runtime": runtime,
                       "input": list(shape[-2:]), "sample": bool(args.sample)}
        print("http://{}:{}/".format(args.host, server.server_port), flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
