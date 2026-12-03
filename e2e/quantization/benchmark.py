"""自定义 int8 量化 vs fp32 延迟对比（EfficientViTBlock，CUDA）。

运行方式：python -m e2e.quantization.benchmark
"""
import torch

from e2e.models.attention import EfficientViTBlock
from e2e.quantization.custom import register


def main() -> None:
    # 量化 + LoRA 组合示例（小模型，详见 e2e.quantization.lora）：
    # import torch.nn as nn
    # from e2e.quantization.lora import LoraConfig, inject_adapter, add_adapter, set_adapter
    #
    # x = torch.randn(4, 32).cuda()
    # m = nn.Sequential(
    #     nn.Linear(32, 32),
    #     nn.ReLU(),
    #     nn.Linear(32, 5),
    # )
    # # quantize
    # register(m, torch.int8, module_names=["0", "2"])
    # # lora
    # config = LoraConfig()
    # inject_adapter(m, config)
    # config = LoraConfig(adapter_name='abc')
    # add_adapter(m, config)
    # set_adapter(m, config.adapter_name, config.inference_mode)
    # m.eval().cuda()
    # qy = m(x)

    x = torch.randn(8, 256, 128, 128).cuda()
    m = EfficientViTBlock(
        in_size=256,
        num_head=4,
        head_dim=64,
        scales=(),
    )
    m.cuda().eval()

    # warmup
    for _ in range(10):
        _ = m(x)
    torch.cuda.synchronize()

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = torch.zeros(10)
    with torch.inference_mode():
        for i in range(10):
            starter.record()
            y = m(x)
            ender.record()

            torch.cuda.synchronize()
            times[i] = starter.elapsed_time(ender)
    print("original time:", times.mean())

    register(m, torch.int8, module_names=["conv"])

    for _ in range(10):
        _ = m(x)
    torch.cuda.synchronize()

    with torch.inference_mode():
        for i in range(10):
            starter.record()
            qy = m(x)
            ender.record()

            torch.cuda.synchronize()
            times[i] = starter.elapsed_time(ender)
    print("quantized time:", times.mean())


if __name__ == "__main__":
    main()
