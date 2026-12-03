"""ONNX 动态量化示例（CPU int8）：导出 fp32 → quantize_dynamic → CPU 推理对比。

运行方式：python -m e2e.onnx.quant.cpu_int8
"""
import os

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.export import Dim
from onnxruntime.quantization import quantize_dynamic, QuantType


def main() -> None:
    os.makedirs("./cache", exist_ok=True)

    # define sequential model
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )
    model.eval()

    b = Dim("batch", min=1, max=8)
    h = Dim("height", min=4, max=32)
    w = Dim("width", min=4, max=32)

    x = torch.randn(8, 3, 32, 32)

    # using torch export api by setting dynamo to True
    # NOTE: dynamo 路线要求 opset >= 18（省略 opset_version 即默认 18）
    torch.onnx.export(
        model,
        (x,),
        "./cache/cpu_base_fp32.onnx",
        input_names=["x"],
        output_names=["o"],
        dynamo=True,
        dynamic_shapes={
            "input": {0: b, 2: h, 3: w},
        },
    )

    quantize_dynamic(
        "./cache/cpu_base_fp32.onnx",
        "./cache/cpu_base_int8.onnx",
        weight_type=QuantType.QInt8,
    )

    # onnx quantization, origin support int8 on cpu
    session_int8 = ort.InferenceSession("./cache/cpu_base_int8.onnx", providers=["CPUExecutionProvider"])
    session_fp32 = ort.InferenceSession("./cache/cpu_base_fp32.onnx", providers=["CPUExecutionProvider"])
    for bs in (1, 3):                                  # 不同 batch 都能跑 => 动态生效
        x_ = np.random.randn(bs, 3, 16, 16).astype(np.float32)
        np_out_int8 = session_int8.run(None, {"x": x_})[0]
        np_out_fp32 = session_fp32.run(None, {"x": x_})[0]
        print(bs, np_out_int8.shape, "max_abs_diff:", np.abs(np_out_int8 - np_out_fp32).max())


if __name__ == "__main__":
    main()
