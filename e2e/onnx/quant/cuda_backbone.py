"""ONNX int8 示例（CUDA）：timm ResNet18 backbone 的 torch.ao FX 量化（校准）→ TorchScript 路线导出 → CUDA EP 多输出推理。

运行方式：python -m e2e.onnx.quant.cuda_backbone
"""
import os

import timm

import torch
from torch import nn
from torch.ao.quantization import (
    QConfigMapping, 
    QConfig, 
    get_default_qconfig, 
)
from torch.ao.quantization.quantize_fx import prepare_fx, convert

import operator
import numpy as np
import onnxruntime as ort
from typing import List

import torch.jit._trace as _trace_mod
import torch.jit as _jit

def _patched_unique_state_dict(
    module, 
    keep_vars: bool = False
):
    # keep variables makes .detach() callable
    state_dict = module.state_dict(keep_vars=True)
    filtered = type(state_dict)()
    seen = set()
    for k, v in state_dict.items():
        vid = id(v)
        if vid in seen:
            continue
        seen.add(vid)
        if isinstance(v, torch.Tensor):
            filtered[k] = v if keep_vars else v.detach()
        # skip non-tensors (qscheme / dtype enums etc.)
    return filtered


_trace_mod._unique_state_dict = _patched_unique_state_dict
_jit._unique_state_dict = _patched_unique_state_dict


from torch.onnx import register_custom_op_symbolic
from torch.onnx import symbolic_helper

_ONNX = torch.onnx.TensorProtoDataType
_JitScalarType = symbolic_helper._type_utils.JitScalarType


def _quantize_per_channel_sym(g, input, scales, zero_points, axis, dtype):
    dtype_v = symbolic_helper._get_const(dtype, "i", "dtype")
    zero_points = g.op("Cast", zero_points, to_i=_JitScalarType(dtype_v).onnx_type())
    scales = g.op("Cast", scales, to_i=_ONNX.FLOAT)
    return symbolic_helper.quantize_helper(g, input, scales, zero_points, axis)


register_custom_op_symbolic("aten::quantize_per_channel", _quantize_per_channel_sym, 13)


def register(
    model: nn.Module,
    qconfig_mapping: QConfigMapping,
    qconfig: QConfig
):
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            if module.groups > 1: 
                qconfig_mapping.set_module_name(name, None)
                continue

            qconfig_mapping.set_module_name(name, qconfig)
            
    # residual operation + batch norm cause illegal instruction
    # disable quantization to add operation
    qconfig_mapping.set_object_type(nn.Conv2d, qconfig)
    qconfig_mapping.set_object_type(nn.BatchNorm2d, qconfig)
    qconfig_mapping.set_object_type(nn.ReLU, qconfig)
    qconfig_mapping.set_object_type(operator.add, None)
    # adjust the other ops
    qconfig_mapping.set_global(qconfig)


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    os.makedirs("./cache", exist_ok=True)

    class toTuple(nn.Module):
        def __init__(
            self,
            backbone: str = "resnet18",
            features_only: bool = True,
            out_indices: List[int] = [2, 3, 4]
        ):
            super(toTuple, self).__init__()

            self.model = timm.create_model(
                backbone, 
                pretrained=False, 
                features_only=features_only, 
                out_indices=out_indices
            )

        def forward(self, x: torch.Tensor):
            
            outs = self.model(x)

            return *outs,

    model = toTuple()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # # cpu fp32 onnx
    # x = torch.randn(4, 3, 224, 224)
    # torch.onnx.export(
    #     model,
    #     (x,),
    #     "./cache/resnet18_fp32.onnx",
    #     opset_version=13,
    #     input_names=["input"],
    #     output_names=["P3", "P4", "P5"],
    #     dynamic_axes={
    #         "input": {0: "batch_size", 2: "height", 3: "width"},
    #         "P3": {0: "batch_size"},
    #         "P4": {0: "batch_size"},
    #         "P5": {0: "batch_size"},
    #     },
    # )

    # session_fp32 = ort.InferenceSession("./cache/resnet18_fp32.onnx", providers=["CUDAExecutionProvider"])
    # for bs in (1, 3):                                  # 不同 batch 都能跑 => 动态生效
    #     x_ = np.random.randn(bs, 3, 224, 224).astype(np.float32)
    #     onnx_outs_fp32 = session_fp32.run(None, {"input": x_})
    #     with torch.no_grad():
    #         base_outs_fp32 = model(torch.from_numpy(x_))
    #         base_outs_fp32 = [out.numpy() for out in base_outs_fp32]

    # torchao quantize + onnx export
    BACKEND = "x86"
    qconfig = get_default_qconfig(BACKEND)
    qconfig_mapping = QConfigMapping()

    register(model, qconfig_mapping, qconfig)
    
    x = torch.randn(4, 3, 224, 224)

    # torch.ao prepare
    prepared = prepare_fx(
        model, qconfig_mapping, example_inputs=(x,)
    )
    # calibration
    with torch.no_grad():
        for i in range(8):
                prepared(torch.randn(4, 3, 224, 224))

    qmodel = convert(prepared)

    # quantized modules (TorchBind Conv2dPackedParamsBase) only export via legacy TorchScript path
    torch.onnx.export(
        qmodel,
        (x,),
        "./cache/resnet18_int8.onnx",
        dynamo=False,
        opset_version=13,
        input_names=["x"],
        output_names=["P3", "P4", "P5"],
        dynamic_axes={
            "x": {0: "batch_size", 2: "height", 3: "width"},
            "P3": {0: "batch_size"},
            "P4": {0: "batch_size"},
            "P5": {0: "batch_size"},
        }
    )

    session_int8 = ort.InferenceSession("./cache/resnet18_int8.onnx", providers=["CUDAExecutionProvider"])
    for bs in (1, 3):                                  # 不同 batch 都能跑 => 动态生效
        x_ = np.random.randn(bs, 3, 224, 224).astype(np.float32)
        onnx_outs_int8 = session_int8.run(None, {"x": x_})
        with torch.no_grad():
            base_outs_fp32 = model(torch.from_numpy(x_))
            base_outs_fp32 = [out.numpy() for out in base_outs_fp32]

        max_abs_diff = max(
            np.abs(out - base_out).max() for out, base_out in zip(onnx_outs_int8, base_outs_fp32)
        )
        print(bs, [out.shape for out in onnx_outs_int8], "max_abs_diff:", max_abs_diff)
