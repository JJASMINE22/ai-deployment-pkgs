"""ONNX int8 示例（CUDA）：torch.ao FX 量化（校准）→ TorchScript 路线导出 → CUDA EP 推理对比。

运行方式：python -m e2e.onnx.quant.cuda_int8
"""
import os

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.ao.quantization import quantize_fx, get_default_qconfig_mapping


def main() -> None:
    os.makedirs("./cache", exist_ok=True)

    # onnx quantization, support int8 on cuda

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

    x = torch.randn(4, 3, 32, 32)

    # torch.ao prepare
    prepared = quantize_fx.prepare_fx(
        model, get_default_qconfig_mapping(), example_inputs=(x,)
    )
    # calibration
    for i in range(8):
        prepared(torch.randn(8, 3, 32, 32))

    qmodel = quantize_fx.convert(prepared)

    # quantized modules (TorchBind Conv2dPackedParamsBase) only export via legacy TorchScript path
    torch.onnx.export(
        qmodel,
        (x,),
        "./cache/cuda_base_int8.onnx",
        opset_version=13,
        dynamo=False,
        input_names=["x"],
        output_names=["o"],
        dynamic_axes={
            "x": {0: "batch", 2: "height", 3: "width"},
            "o": {0: "batch"},
        }
    )

    session_int8 = ort.InferenceSession("./cache/cuda_base_int8.onnx", providers=["CUDAExecutionProvider"])
    for bs in (1, 3):                                  # 不同 batch 都能跑 => 动态生效
        x_ = np.random.randn(bs, 3, 32, 32).astype(np.float32)
        np_out_int8 = session_int8.run(None, {"x": x_})[0]
        with torch.no_grad():
            np_out_fp32 = model(torch.from_numpy(x_)).numpy()
        print(bs, np_out_int8.shape, "max_abs_diff:", np.abs(np_out_int8 - np_out_fp32).max())


if __name__ == "__main__":
    torch.quantile()
    main()
