"""将 YOLOv7-tiny v0.1 导出为融合锚框解码的静态 ONNX（opset 12）图，供 TensorRT 部署。

解决两个关键工程问题：
1. PyTorch 2.8 加载旧版 YOLOv7 权重时，nn.Upsample 缺少 recompute_scale_factor 属性；
2. 原生三尺度检测头输出分散且未完成网格/锚框解码，通过 DecodedYoloV7 包装器统一拼接为
   [1, 25200, 85]（640 输入），从而零改动复用同一套 TensorRT + CUDA 推理与 NMS 流水线。
"""

import argparse
import sys
from pathlib import Path

import onnx
import torch
from onnxsim import simplify


class DecodedYoloV7(torch.nn.Module):
    """在导出图内嵌入三尺度固定网格与锚框解码逻辑，使输出格式与 YOLOv5 静态图完全一致。"""

    def __init__(self, model, size):
        super().__init__()
        self.model = model
        head = model.model[-1]
        # 开启 export 模式使原 Detect 头直接返回三尺度原始特征图
        head.export = True
        self.strides = [int(stride) for stride in head.stride]
        for level, stride in enumerate(self.strides):
            side = size // stride
            y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
            grid = torch.stack((x, y), dim=-1).view(1, 1, side, side, 2).float()
            self.register_buffer("grid_{}".format(level), grid)
            self.register_buffer("anchors_{}".format(level), head.anchor_grid[level].detach().clone())

    def forward(self, images):
        """对三层检测特征执行 sigmoid、中心偏移还原与宽高缩放，拼接为 [B, N, 85]。"""
        decoded = []
        for level, (raw, stride) in enumerate(zip(self.model(images), self.strides)):
            probabilities = raw.sigmoid()
            grid = getattr(self, "grid_{}".format(level))
            anchors = getattr(self, "anchors_{}".format(level))
            xy = (probabilities[..., :2] * 2.0 - 0.5 + grid) * stride
            wh = (probabilities[..., 2:4] * 2.0).square() * anchors
            rows = torch.cat((xy, wh, probabilities[..., 4:]), dim=-1)
            decoded.append(rows.reshape(rows.shape[0], -1, rows.shape[-1]))
        return torch.cat(decoded, dim=1)


def main():
    """命令行入口：加载 YOLOv7-tiny 权重、修补 Upsample 属性、导出 opset 12 ONNX 并经 onnxsim 化简。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="YOLOv7 v0.1 source checkout")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().fuse()
    # 兼容 PyTorch 2.x：为旧版序列化 Upsample 模块补齐缺失的 recompute_scale_factor 属性
    for layer in model.modules():
        if isinstance(layer, torch.nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None

    decoded = DecodedYoloV7(model, args.size).eval()
    images = torch.zeros(1, 3, args.size, args.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(decoded, images, str(args.output), opset_version=12, input_names=["images"],
                      output_names=["output0"], dynamo=False)
    graph, valid = simplify(onnx.load(args.output))
    if not valid:
        raise RuntimeError("ONNX simplification failed")
    onnx.save(graph, args.output)


if __name__ == "__main__":
    main()
