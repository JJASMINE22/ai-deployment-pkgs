# ai-deployment-pkgs

端到端模型部署工具集：**量化（torchao / 自定义 int8 / LoRA）→ ONNX 导出（动态轴 / CPU·CUDA int8）→ 推理服务（Ray Serve + FastAPI 动态批处理）**。

## 目录结构

```text
.
├── e2e/
│   ├── models/                     # 共享模型定义
│   │   ├── attention.py            #   ConvLayer / MultiScaleLinearAttention / GLUMBConv / EfficientViTBlock
│   │   └── pdn.py                  #   PDN（Patch Description Network）
│   ├── onnx/                       # ONNX 导出与量化
│   │   ├── export.py               #   动态轴导出（dynamo 路线）+ onnxruntime 验证
│   │   ├── export_pdn.py           #   PDN 导出 + 动态量化（int8）
│   │   └── quant/
│   │       ├── cpu_int8.py         #     onnxruntime 动态量化，CPU int8/fp32 推理对比
│   │       └── cuda_int8.py        #     torch.ao FX 量化 → TorchScript 路线导出 → CUDA EP 推理
│   ├── quantization/               # torch 侧量化
│   │   ├── custom.py               #   自定义 int8 层（Linear/Conv2d，直调 torch._int_mm）
│   │   ├── torchao.py              #   torchao W8A8（Linear）+ weight-only int8（Conv）+ torch.compile
│   │   ├── lora.py                 #   LoRA 注入 / 多适配器管理（可与量化组合）
│   │   └── benchmark.py            #   量化前后延迟对比（EfficientViTBlock，CUDA）
│   ├── serving/                    # 推理服务
│   │   ├── serve.py                #   Ray Serve + FastAPI，动态批处理 + 异步预处理
│   │   └── ops.py                  #   模型加载与图像预处理
│   └── lab/                        # 实验脚本
│       └── multiscale_embed.py     #   多尺度特征嵌入工具
└── cache/                          # 运行产物（已 gitignore，不入库）
```

## 快速开始

```bash
pip install -r requirements.txt

# 所有脚本在仓库根目录下以模块方式运行
python -m e2e.onnx.export             # 动态轴导出 + ORT 验证（CUDA EP）
python -m e2e.onnx.export_pdn         # PDN 导出 + 动态量化
python -m e2e.onnx.quant.cpu_int8     # CPU int8 动态量化对比
python -m e2e.onnx.quant.cuda_int8    # FX 量化 → ONNX → CUDA EP 推理
python -m e2e.quantization.torchao    # torchao W8A8 / weight-only + compile
python -m e2e.quantization.lora       # LoRA 注入自测（CPU 可跑）
python -m e2e.quantization.benchmark  # 量化前后延迟对比（需 CUDA）
python -m e2e.serving.serve           # 启动推理服务
python -m e2e.lab.multiscale_embed    # 多尺度特征嵌入实验
```

## 实现说明

- **动态轴**：导出时通过 `Dim`（dynamo 路线）或 `dynamic_axes`（TorchScript 路线）声明 batch/height/width，验证环节用不同 batch 推理确认动态生效（命名约定见下节）
- **CPU int8**：`onnxruntime.quantization.quantize_dynamic`，QInt8 权重
- **CUDA int8**：`torch.ao` FX 量化（校准）后导出——量化模块（TorchBind `Conv2dPackedParamsBase`）只能走 legacy TorchScript 导出（`dynamo=False`）
- **自定义 int8**：直接调用 `torch._int_mm` 绕过细粒度 Python wrapper，M < 16 时补齐 padding
- **LoRA × 量化**：`LoRALinear` 可包裹 `QuantizedLinear`，在量化权重上做低秩适配，支持多适配器热切换
- torch 2.7 的 `_int_mm`（cuBLASLt int8）要求 `M > 16` 且 `N % 8 == 0`，相关脚本已处理
- Windows 下 inductor 默认缓存路径超长会导致 triton 报错，`torchao.py` 将缓存重定向到 `./cache/inductor`
- Windows GBK 控制台下建议 `set PYTHONUTF8=1` 后运行（torch.onnx 日志含 emoji，GBK 无法编码）

### 动态形状的命名约定

`dynamic_shapes` 与 `dynamic_axes` 两条路线的字典 key 约定**正好相反**，且 `input_names`/`output_names` 只是写入 .onnx 的图级张量名（可任意命名，推理时 `session.run(None, {"你起的名字": ...})` 使用它）：

| | `dynamic_shapes`（`dynamo=True`） | `dynamic_axes`（`dynamo=False`，legacy） |
|---|---|---|
| 字典 key | **必须**是 `forward` 的形参名 | 必须是 `input_names`/`output_names` 里起的名字 |
| 能否声明输出 | 不能，输出动态性由图推导 | 能（如 `"o": {0: "batch"}`） |
| 等价写法 | 可传 list，按位置对应输入 | — |

```python
# dynamo=True：key 必须是 forward 形参名
# nn.Sequential.forward(self, input)      → key 为 "input"（export_pdn.py / cpu_int8.py）
# MultiScaleLinearAttention.forward(x)    → key 为 "x"     （export.py）
torch.onnx.export(model, (x,), ..., input_names=["x"],      # 图级名字，随便起
    dynamic_shapes={"input": {0: b, 2: h, 3: w}})

# dynamo=False：key 对应 input_names/output_names（自己起的名字）
torch.onnx.export(qmodel, (x,), ..., input_names=["x"], output_names=["o"],
    dynamic_axes={"x": {0: "batch"}, "o": {0: "batch"}})    # cuda_int8.py
```

key 写错时 dynamo 路线会直接报错，提示形如 `top-level keys must be the arg names ['input'] of 'inputs'`；另注意含池化层的模型（如 PDN）在 dynamo 路线下声明大范围动态 H/W 会触发 `Constraints violated`，只声明 batch 动态即可规避。
