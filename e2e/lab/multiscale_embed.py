"""多尺度特征嵌入工具（实验脚本）：unfold → 插值对齐 → 池化聚合。

运行方式：python -m e2e.lab.multiscale_embed
"""
import torch
from torch.nn import functional as F

from typing import Iterable, Tuple


def unfolder(
    feature: torch.Tensor,
    kernel_size: int = 3,
    padding: int = 1,
    stride: int = 1,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    *_, h, w = feature.shape
    patch_shape = (
        (h + 2 * padding - kernel_size) // stride + 1,
        (w + 2 * padding - kernel_size) // stride + 1,
    )

    feature_unfold = F.unfold(
        feature,
        kernel_size=kernel_size,
        padding=padding,
        stride=stride,
    )

    return feature_unfold.view(-1, *patch_shape), patch_shape


@torch.no_grad()
def embed(
    features: Iterable[torch.Tensor],
    ref_shape: Tuple[int, int] = (56, 56),
    patch_size: int = 3,
    padding: int = 1,
    stride: int = 1,
):
    outs = []
    for feature in features:
        unfold_feature, patch_shape = unfolder(
            feature, patch_size, padding, stride
        )
        unfold_feature = F.interpolate(
            unfold_feature.unsqueeze(1),
            size=ref_shape,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        unfold_feature = unfold_feature.view(feature.shape[0], -1, patch_size, patch_size, *ref_shape)
        unfold_feature = unfold_feature.permute(0, -2, -1, 1, 2, 3)
        outs.append(unfold_feature)

    out = mapper(
        outs, ref_shape
    )
    out = aggregate(out)
    out = out.reshape(-1, *ref_shape, out.shape[-1])

    return out.permute(0, 3, 1, 2)


def mapper(
    features: Iterable[torch.Tensor],
    ref_shape: Tuple[int, int],
    preprocess_dim: int = 32,
):
    outs = []
    for feature in features:
        feature = feature.reshape(feature.shape[0] * ref_shape[0] * ref_shape[1], 1, -1)
        feature = F.adaptive_avg_pool1d(feature, preprocess_dim).squeeze(1)
        outs.append(feature)
    outs = torch.stack(outs, dim=1)

    return outs


def aggregate(
    feature: torch.Tensor,
    target_dim: int = 32,
):
    feature = feature.reshape(feature.shape[0], 1, -1)
    feature = F.adaptive_avg_pool1d(feature, target_dim).squeeze(1)
    return feature


if __name__ == "__main__":

    features = [
        torch.randn(4, 32, 28, 28),
        torch.randn(4, 32, 14, 14),
    ]

    out = embed(features)
    print(out.shape)

    x = torch.randn(4, 32)
    y = x.square().sum(1).sqrt()
    y_ = x.norm(dim=1)
    print("norm diff:", (y - y_).abs().max().item())
