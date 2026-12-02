"""Export YOLOv7-tiny as a static, decoded ONNX graph for TensorRT."""

import argparse
import sys
from pathlib import Path

import onnx
import torch
from onnxsim import simplify


class DecodedYoloV7(torch.nn.Module):
    def __init__(self, model, size):
        super().__init__()
        self.model = model
        head = model.model[-1]
        head.export = True
        self.strides = [int(stride) for stride in head.stride]
        for level, stride in enumerate(self.strides):
            side = size // stride
            y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
            grid = torch.stack((x, y), dim=-1).view(1, 1, side, side, 2).float()
            self.register_buffer("grid_{}".format(level), grid)
            self.register_buffer("anchors_{}".format(level), head.anchor_grid[level].detach().clone())

    def forward(self, images):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="YOLOv7 v0.1 source checkout")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().fuse()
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
