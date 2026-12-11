import torch
import torch.nn.functional as F
import onnxruntime as ort

from torch import nn
from torch.ao.quantization import quantize_fx, get_default_qconfig, QConfigMapping, QConfig

import os
import sys
sys.path.append(os.path.abspath("."))


from e2e.models.attention import EfficientViTBlock


class M(nn.Module):
    def __init__(
        self,
        dim: int,
        num_blocks: int
    ):
        super(M, self).__init__()
        self.dim = dim

        self.blocks = nn.ModuleList(
            [
                EfficientViTBlock(
                    in_size=dim,
                    num_head=4,
                    head_dim=32,
                    scales=[],
                )
                for _ in range(num_blocks)
            ]
        )

        self.out = nn.Linear(self.dim, 5)

    
    def forward(
        self,
        x: torch.Tensor
    ):
        for block in self.blocks:
            x = block(x)

        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, start_dim=1)

        return self.out(x)



def register(
    model: nn.Module,
    qconfig_mapping: QConfigMapping,
    qconfig: QConfig
):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if "out" in name: continue
            qconfig_mapping.set_module_name(name, qconfig)
        elif isinstance(module, nn.Conv2d):
            if module.groups > 1: continue
            qconfig_mapping.set_module_name(name, qconfig)

    qconfig_mapping.set_object_type(nn.Linear, qconfig)
    qconfig_mapping.set_object_type(nn.Conv2d, qconfig)
    qconfig_mapping.set_object_type(nn.BatchNorm2d, qconfig)
    qconfig_mapping.set_object_type(nn.ReLU, qconfig)
    # adjust the other ops
    qconfig_mapping.set_global(qconfig)

if __name__ == "__main__":
    BACKEND = "x86"
    qconfig = get_default_qconfig(BACKEND)
    qconfig_mapping = QConfigMapping()

    model = M(128, 16)
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    
    # for name, module in model.named_modules():
    #     print(name, module)

    register(model, qconfig_mapping, qconfig)
    
    x = torch.randn(4, 128, 128, 128)

    # torch.ao prepare
    prepared = quantize_fx.prepare_fx(
        model, qconfig_mapping, example_inputs=(x,)
    )
    # calibration
    for i in range(8):
        prepared(torch.randn(4, 128, 128, 128))

    qmodel = quantize_fx.convert(prepared)
    
    # quantized modules (TorchBind Conv2dPackedParamsBase) only export via legacy TorchScript path
    torch.onnx.export(
        qmodel,
        (x,),
        "./cache/cuda_custom_int8.onnx",
        opset_version=13,
        dynamo=False,
        input_names=["x"],
        output_names=["o"],
        dynamic_axes={
            "x": {0: "batch", 2: "height", 3: "width"},
            "o": {0: "batch"},
        }
    )

    torch.onnx.export(
        model,
        (x,),
        "./cache/cuda_custom_fp32.onnx",
        opset_version=13,
        dynamo=False,
        input_names=["x"],
        output_names=["o"],
        dynamic_axes={
            "x": {0: "batch", 2: "height", 3: "width"},
            "o": {0: "batch"},
        }
    )

    import numpy as np
    session_int8 = ort.InferenceSession("./cache/cuda_custom_int8.onnx", providers=["CUDAExecutionProvider"])
    for bs in (1, 3):                                  # 不同 batch 都能跑 => 动态生效
        x_ = np.random.randn(bs, 128, 128, 128).astype(np.float32)
        np_out_int8 = session_int8.run(None, {"x": x_})[0]
        with torch.no_grad():
            np_out_fp32 = model(torch.from_numpy(x_)).numpy()
        print(bs, np_out_int8.shape, "max_abs_diff:", np.abs(np_out_int8 - np_out_fp32).max())
