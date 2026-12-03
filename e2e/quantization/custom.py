import torch
from torch import nn
from torch.nn import functional as F

from typing import List, Optional, Literal


class QuantizedModule(nn.Module):
    MAX_SIGNED_INT = 127

    def quantize(self, input: torch.Tensor):
        raise NotImplementedError("quantize method must be implemented")


class QuantizedLinear(QuantizedModule):
    """
    Customized quantized linear layer.
    NOTE: do not fold with BN, keep BN calculate in float precision.
    """
    def __init__(
        self, 
        quantized_dtype: torch.int8,
        linear: nn.Linear
    ):
        super().__init__()

        self.quantized_dtype = quantized_dtype
        weight = linear.weight.detach().float()

        weight_scale = weight.abs().amax(1, keepdim=True) / self.MAX_SIGNED_INT
        self.register_buffer("weight_scale", weight_scale)
        
        weight = weight / weight_scale
        quantized_weight = weight.clamp(-self.MAX_SIGNED_INT, self.MAX_SIGNED_INT).to(quantized_dtype)
        self.weight = nn.Parameter(
            quantized_weight,
            requires_grad=False
        )
        
        if linear.bias is not None:
            self.bias = nn.Parameter(
                linear.bias.detach().float(),
                requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

        # satisfy the lora injection
        self.in_features = linear.in_features
        self.out_features = linear.out_features
    
    def quantize(self, input):
        if not isinstance(input, torch.Tensor):
            raise ValueError("input must be a tensor")

        while input.ndim > 2:
            input = input.flatten(0, 1)

        input_scale = input.abs().amax(1, keepdim=True) / self.MAX_SIGNED_INT  # per batch
        quantized_input = (input / input_scale).clamp(-self.MAX_SIGNED_INT, self.MAX_SIGNED_INT).to(self.quantized_dtype)

        return quantized_input, input_scale

    def forward(
        self,
        input: torch.Tensor,
    ):
        '''
        Forward pass of quantized linear layer.

        Args:
            input (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Output tensor.
        '''
        with torch.autocast(enabled=False, device_type=input.device.type):
            quantized_input, input_scale = self.quantize(input)

            # avoid triggering PyTorch's thin Python wrapper
            N = quantized_input.shape[0]
            if N < 16:
                quantized_input = F.pad(quantized_input, (0, 0, 0, 32 - N))

            output = torch._int_mm(quantized_input, self.weight.T).float()[:N]
            output = output * self.weight_scale.T * input_scale
            if self.bias is not None:
                output = output + self.bias

        return output.reshape(*input.shape[:-1], -1)
     
   
class QuantizedConv2D(QuantizedModule):
    """
    Customized quantized 2D convolution layer.
    NOTE: do not fold with BN, keep BN calculate in float precision.
    """

    def __init__(
        self, 
        quantized_dtype: torch.int8,
        conv: nn.Conv2d
    ):
        super().__init__()
        self.quantized_dtype = quantized_dtype
        weight = conv.weight.detach().float()
        weight = weight.flatten(1, -1)

        weight_scale = weight.abs().amax(1, keepdim=True) / self.MAX_SIGNED_INT
        self.register_buffer("weight_scale", weight_scale)
        
        weight = weight / weight_scale
        quantized_weight = weight.clamp(-self.MAX_SIGNED_INT, self.MAX_SIGNED_INT).to(quantized_dtype)
        self.weight = nn.Parameter(
            quantized_weight,
            requires_grad=False
        )

        if conv.bias is not None:
            self.bias = nn.Parameter(
                conv.bias.detach().float(),
                requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding

    def quantize(self, input):
        if not isinstance(input, torch.Tensor):
            raise ValueError("input must be a tensor")

        input = F.unfold(
            input, 
            kernel_size=self.kernel_size, 
            stride=self.stride, 
            padding=self.padding
        )

        input = input.transpose(1, 2).flatten(0, 1)
        input_scale = input.abs().amax(1, keepdim=True) / self.MAX_SIGNED_INT  # per token
        quantized_input = (input / input_scale).clamp(-self.MAX_SIGNED_INT, self.MAX_SIGNED_INT).to(self.quantized_dtype)

        return quantized_input, input_scale

    def forward(
        self,
        input: torch.Tensor,
    ):
        '''
        Forward pass of quantized conv2d layer.

        Args:
            input (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Output tensor.
        '''

        with torch.autocast(enabled=False, device_type=input.device.type):
            quantized_input, input_scale = self.quantize(input)

            # avoid triggering PyTorch's thin Python wrapper
            N = quantized_input.shape[0]
            if N < 16:
                quantized_input = F.pad(quantized_input, (0, 0, 0, 32 - N))

            output = torch._int_mm(quantized_input, self.weight.T).float()[:N]
            output = output * self.weight_scale.T * input_scale
            if self.bias is not None:
                output = output + self.bias
            
            B, (H, W) = input.shape[0], input.shape[2:]
            out_H = (H + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
            out_W = (W + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
            output = output.reshape(B, out_H, out_W, -1).permute(0, 3, 1, 2).contiguous()

        return output


def register(
    model: nn.Module,
    quantized_dtype: torch.dtype = torch.int8,
    module_names: List[str] = [],

):
    '''
    register quantized linear & conv2d layers in a model.
    NOTE: filter out layers that output channels are not divisible by 8.
    '''

    if not module_names:
        return

    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if module.out_features % 8 == 0 and name in module_names:
                setattr(model, name, QuantizedLinear(quantized_dtype, module))
        elif isinstance(module, nn.Conv2d):
            if module.out_channels % 8 == 0 and name in module_names and module.groups == 1:
                setattr(model, name, QuantizedConv2D(quantized_dtype, module))

        register(module, quantized_dtype, module_names)
