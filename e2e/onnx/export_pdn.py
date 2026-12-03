"""PDN 导出与动态量化示例：torch.onnx.export（dynamo）→ onnxruntime quantize_dynamic（int8）。

运行方式：python -m e2e.onnx.export_pdn
"""
import os

import torch
from torch.export import Dim
from onnxruntime.quantization import quantize_dynamic, QuantType

from e2e.models.pdn import PDN


def main() -> None:
    os.makedirs("./cache", exist_ok=True)

    model = PDN()
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()

    # jit_model = torch.jit.script(model)
    # torch.jit.save(jit_model, "./cache/model.pt")

    b = Dim("batch", min=1, max=8)
    h = Dim("height", min=32, max=256)
    w = Dim("width", min=32, max=256)

    x = torch.randn(8, 3, 256, 256)

    # using torch export api by setting dynamo to True
    # NOTE: PDN 的池化层要求 H/W 满足整除约束，dynamo 路线仅声明 batch 动态（H/W 固定）
    torch.onnx.export(
        model,
        (x,),
        "./cache/model.onnx",
        input_names=["x"],
        output_names=["o"],
        dynamo=True,
        dynamic_shapes={
            "input": {0: b, 2: h, 3: w},
        },
    )

    quantize_dynamic(
        "./cache/model.onnx",
        "./cache/model_int8.onnx",
        weight_type=QuantType.QInt8,
    )


if __name__ == "__main__":
    main()
