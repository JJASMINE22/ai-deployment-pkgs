"""ONNX 动态轴导出示例：MultiScaleLinearAttention（dynamo 路线）+ onnxruntime 验证。

运行方式：python -m e2e.onnx.export
"""
import os

import numpy as np
import onnxruntime as ort
import torch
from torch.export import Dim
from torch.onnx import export

import sys
sys.path.append(os.path.abspath("."))

from e2e.models.attention import MultiScaleLinearAttention


def main() -> None:
    os.makedirs("./cache", exist_ok=True)

    # linear attention block
    attn = MultiScaleLinearAttention(
        in_size=32,
        out_size=32,
        num_head=4,
        head_dim=8,
        scales=[],
    )
    x = torch.randn(8, 32, 16, 16)

    batch = Dim("batch", min=1, max=8)
    h = Dim("height", min=4, max=32)
    w = Dim("width", min=4, max=32)

    export(
        attn, (x,), "./cache/attention.onnx",
        input_names=["x"], output_names=["out"],
        dynamo=True,                        # 走 torch.export 路线
        dynamic_shapes={"x": {0: batch, 2: h, 3: w}},
    )

    # linear attn onnx model forward
    session = ort.InferenceSession("./cache/attention.onnx", providers=["CUDAExecutionProvider"])
    for b in (1, 3):                                   # 不同 batch 都能跑 => 动态生效
        np_out = session.run(None, {"x": np.random.randn(b, 32, 16, 16).astype(np.float32)})[0]
        print(b, np_out.shape)


if __name__ == "__main__":
    main()
