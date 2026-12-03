"""torchao 官方量化示例：Conv weight-only int8（per-axis）+ Linear W8A8，配 torch.compile 生效。

运行方式：python -m e2e.quantization.torchao
"""
import os
# Windows MAX_PATH=260：inductor 默认缓存路径(%TEMP%\torchinductor_*)加上长内核名会超限，
# 导致 triton 写缓存报 FileNotFoundError，改用仓库内短缓存目录
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "./cache/inductor")

import torch
import torch.nn as nn
from torchao.quantization import (
    quantize_,
    Int8DynamicActivationInt8WeightConfig,   # W8A8，CPU/CUDA 双端
    IntxWeightOnlyConfig,                     # conv 4D 权重，weight-only
    PerAxis, MappingType,
)


def main() -> None:
    os.makedirs("./cache/inductor", exist_ok=True)

    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(64, 128), nn.ReLU(),
        nn.Linear(128, 10),
    )
    model.eval()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    # ── 唯一动作：按类型圈定，BN/ReLU/Pool 从未被触及 ──────────
    quantize_(model, IntxWeightOnlyConfig(
        # 支持 conv 4D 权重, weight-only
        weight_dtype=torch.int8,
        granularity=PerAxis(0),                   # conv: per-out-channel
        mapping_type=MappingType.SYMMETRIC,
    ), filter_fn=lambda m, fqn: isinstance(m, nn.Conv2d))

    quantize_(model, Int8DynamicActivationInt8WeightConfig(
        # torch 2.7 的 _int_mm (cuBLASLt) 要求 M > 16 且 N % 8==0
        # _int_mm 仅支持 2D 权重
    ), filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and m.out_features % 8 == 0)

    # ── 验证：谁被换了、谁没动 ────────────────────────────────
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            w = getattr(m, "weight", None)
            print(f"{name:24s} {type(m).__name__:14s} weight→{type(w).__name__}")

    # ── compile（性能生效的关键）+ 对照 ────────────────────────
    model_c = torch.compile(model)
    # torch 2.7 的 _int_mm (cuBLASLt int8) 要求 M>16，batch 需 ≥ 17
    x = torch.randn(32, 3, 64, 64, device=dev)
    with torch.no_grad():
        y = model_c(x)
    print(y.shape)


if __name__ == "__main__":
    main()
