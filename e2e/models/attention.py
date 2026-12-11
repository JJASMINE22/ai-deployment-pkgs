from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class ConvLayer(nn.Module):
    def __init__(
            self,
            in_size: int,
            out_size: int,
            ksize: int = 3,
            stride: int = 1,
            groups: int = 1,
            use_bias: bool = True,
            dropout: float = 0.0,
            norm: Optional[nn.Module] = None,
            act: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.dropout = dropout

        self.conv = nn.Conv2d(
            in_size,
            out_size,
            kernel_size=ksize,
            stride=stride,
            padding=ksize // 2,
            bias=use_bias,
            groups=groups,
        )

        self.norm = norm
        self.act = act

    def forward(
            self,
            x: torch.Tensor
    ):

        x = F.dropout(x, self.dropout, self.training)

        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)

        return x


class MultiScaleLinearAttention(nn.Module):
    def __init__(
            self,
            in_size: int,
            out_size: int,
            num_head: int,
            head_dim: int,
            scales: Tuple[int],
            norm: Optional[nn.Module] = None,
            residual_connection: bool = False,
            eps: float = 1e-15
    ):
        super().__init__()

        assert in_size == head_dim * num_head

        self.size = in_size
        self.residual_connection = residual_connection

        self.qkv = ConvLayer(
            in_size, 3 * in_size,
            ksize=1, norm=None, act=None,
        )

        self.qkv_multiscale = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        3 * in_size,
                        3 * in_size,
                        scale,
                        padding=scale // 2,
                        groups=3 * in_size,
                    ),
                    nn.Conv2d(
                        3 * in_size,
                        3 * in_size,
                        1,
                        groups=3 * num_head
                    )

                ) for scale in scales]
        )

        self.nonlinearity = nn.ReLU()

        self.o = ConvLayer(
            in_size, out_size,
            ksize=1, norm=norm, act=None,
        )

        self.eps = eps

    def relu_linear_attn(
            self,
            qkv: torch.Tensor
    ):
        B, _, H, W = qkv.shape

        qkv = qkv.reshape(
            B, -1, self.size * 3, H * W
        )
        q, k, v = qkv.chunk(3, dim=2)

        q = self.nonlinearity(q)
        k = self.nonlinearity(k)

        k = k.transpose(-1, -2)
        v = F.pad(v, (0, 0, 0, 1), value=1)

        vk = torch.matmul(v, k)
        out = torch.matmul(vk, q)
        # if out.dtype == torch.float16:
        #     # prevent overflow
        #     out = out.float()

        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)

        return out.reshape(B, -1, H, W)

    def relu_quadratic_attn(
            self,
            qkv: torch.Tensor
    ):
        B, _, H, W = qkv.shape

        qkv = qkv.reshape(
            B, -1, self.size * 3, H * W
        )
        q, k, v = qkv.chunk(3, dim=2)

        q = self.nonlinearity(q)
        k = self.nonlinearity(k)

        k = k.transpose(-1, -2)
        attn = torch.matmul(k, q)
        attn = attn / (attn.sum(dim=2, keepdim=True) + self.eps)

        out = torch.matmul(v, attn)

        return out.reshape(B, -1, H, W)

    def forward(
            self,
            x: torch.Tensor
    ):
        residual = x.clone()

        H, W = x.shape[-2:]
        qkv = self.qkv(x)

        multi_scale_qkv = [qkv]
        for qkv_multiscale in self.qkv_multiscale:
            multi_scale_qkv.append(qkv_multiscale(qkv))

        qkv = torch.cat(
            multi_scale_qkv,
            dim=1
        )

        # if H * W > self.size:
        #     out = self.relu_linear_attn(qkv)
        # else:
        #     out = self.relu_quadratic_attn(qkv)

        # out = torch.cond(
        #     H * W > self.size,
        #     self.relu_linear_attn,
        #     self.relu_quadratic_attn,
        #     (qkv,)
        # )

        out = self.relu_linear_attn(qkv)

        if self.residual_connection:
            return residual + self.o(out)

        return self.o(out)


class GLUMBConv(nn.Module):
    def __init__(
            self,
            in_size: int,
            out_size: int,
            expand_rate: int,
            norm: Optional[nn.Module] = None,
            residual_connection: bool = False
    ):
        super().__init__()
        intermidiate_size = in_size * expand_rate

        self.inverted_conv = ConvLayer(
            in_size,
            intermidiate_size * 2,
            ksize=1,
            norm=None,
            act=None
        )
        self.depth_conv = ConvLayer(
            intermidiate_size * 2,
            intermidiate_size * 2,
            ksize=3,
            stride=1,
            groups=intermidiate_size * 2,
            norm=None,
            act=None
        )

        self.point_conv = ConvLayer(
            intermidiate_size,
            out_size,
            ksize=1,
            norm=norm,
            act=None
        )

        self.nonlinearity = nn.SiLU()
        self.residual_connection = residual_connection

    def forward(
            self,
            x: torch.Tensor
    ):
        residual = x.clone()

        x = self.inverted_conv(x)
        x = self.nonlinearity(x)

        x = self.depth_conv(x)
        x, gate = x.chunk(2, dim=1)
        x = x * self.nonlinearity(gate)

        x = self.point_conv(x)

        if self.residual_connection:
            return residual + x

        return x


class EfficientViTBlock(nn.Module):
    def __init__(
            self,
            in_size: int,
            num_head: int,
            head_dim: int,
            scales: Tuple[int],
            norm: Optional[nn.Module] = None
    ):
        super().__init__()

        self.attn = MultiScaleLinearAttention(
            in_size,
            in_size,
            num_head,
            head_dim,
            scales,
            norm,
            residual_connection=True
        )

        self.ffn = GLUMBConv(
            in_size,
            in_size,
            expand_rate=4,
            norm=norm,
            residual_connection=True
        )

    def forward(
            self,
            x: torch.Tensor
    ):
        x = self.attn(x)
        x = self.ffn(x)

        return x
