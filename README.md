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
│   │       ├── cpu_default.py      #     onnxruntime 动态量化，CPU int8/fp32 推理对比
│   │       ├── cuda_default.py     #     torch.ao FX 量化 → TorchScript 路线导出 → CUDA EP 推理
│   │       ├── cuda_custom.py      #     同上，EfficientViTBlock + 自定义 QConfigMapping
│   │       └── cuda_backbone.py    #     同上，timm ResNet18 backbone（残差 add 不量化、多输出 tuple）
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
python -m e2e.onnx.export               # 动态轴导出 + ORT 验证（CUDA EP）
python -m e2e.onnx.export_pdn           # PDN 导出 + 动态量化
python -m e2e.onnx.quant.cpu_default    # CPU int8 动态量化对比
python -m e2e.onnx.quant.cuda_default   # FX 量化 → ONNX → CUDA EP 推理
python -m e2e.onnx.quant.cuda_custom    # FX 量化（EfficientViTBlock + 自定义 QConfigMapping）→ CUDA EP 推理
python -m e2e.onnx.quant.cuda_backbone  # FX 量化（timm ResNet18 backbone，多输出）→ CUDA EP 推理
python -m e2e.quantization.torchao      # torchao W8A8 / weight-only + compile
python -m e2e.quantization.lora         # LoRA 注入自测（CPU 可跑）
python -m e2e.quantization.benchmark    # 量化前后延迟对比（需 CUDA）
python -m e2e.serving.serve             # 启动推理服务
python -m e2e.lab.multiscale_embed      # 多尺度特征嵌入实验
```

## 测试环境

| 项目 | 配置 |
|---|---|
| 硬件架构 | x86_64 |
| Python | 3.13 |
| torch / torchvision | 2.7.0+cu128 / 0.22.0+cu128 |
| torchao | 0.17.0 |
| onnx / onnxscript | 1.23.2 / 0.7.2 |
| onnxruntime-gpu | 1.32.0 |
| timm | 1.0.26 |
| numpy / pillow / pydantic | 2.2.6 / 11.3.0 / 2.12.3 |
| fastapi / ray | 0.165.0 / 3.0.0.dev0 |

以上环境下实测通过：`cuda_backbone`、`export`、`cpu_default`、`torchao`、`lora`、`benchmark`、`multiscale_embed`。

## 实现说明

- **动态轴**：导出时通过 `Dim`（dynamo 路线）或 `dynamic_axes`（TorchScript 路线）声明 batch/height/width，验证环节用不同 batch 推理确认动态生效（命名约定见下节）
- **CPU int8**：`onnxruntime.quantization.quantize_dynamic`，QInt8 权重
- **CUDA int8**：`torch.ao` FX 量化（校准）后导出——量化模块（TorchBind `Conv2dPackedParamsBase`）只能走 legacy TorchScript 导出（`dynamo=False`）
- **CNN backbone 量化（`cuda_backbone.py`）**：timm ResNet18（`features_only`，P3/P4/P5 多输出）FX 静态量化 → TorchScript 路线导出；残差 add 显式不量化、输出解包成 tuple，详见「CNN 模型量化导出的常见问题与解决办法」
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
# nn.Sequential.forward(self, input)      → key 为 "input"（export_pdn.py / cpu_default.py）
# MultiScaleLinearAttention.forward(x)    → key 为 "x"     （export.py）
torch.onnx.export(model, (x,), ..., input_names=["x"],      # 图级名字，随便起
    dynamic_shapes={"input": {0: b, 2: h, 3: w}})

# dynamo=False：key 对应 input_names/output_names（自己起的名字）
torch.onnx.export(qmodel, (x,), ..., input_names=["x"], output_names=["o"],
    dynamic_axes={"x": {0: "batch"}, "o": {0: "batch"}})    # cuda_default.py / cuda_custom.py
```

key 写错时 dynamo 路线会直接报错，提示形如 `top-level keys must be the arg names ['input'] of 'inputs'`；另注意含池化层的模型（如 PDN）在 dynamo 路线下声明大范围动态 H/W 会触发 `Constraints violated`，只声明 batch 动态即可规避。

### CNN 模型量化导出的常见问题与解决办法

CNN 模型（残差结构 + 多尺度输出，如 `cuda_backbone.py` 的 timm ResNet18 backbone）做 FX 静态量化并导出 ONNX 时，通常会遇到：

| # | 现象 | 原因 | 解决办法 |
|---|---|---|---|
| 1 | 导出时进程直接崩溃（`STATUS_ILLEGAL_INSTRUCTION`，退出码 `0xC000001D`），无 Python 堆栈 | `set_global(qconfig)` 把残差 `x += shortcut`（FX 图中的 `operator.add`）也量化了，convert 后的 `quantized::add` / `quantized::add_relu` 前向时触发非法指令 | 显式不量化 add：`qconfig_mapping.set_object_type(operator.add, None)` |
| 2 | 本想保持 fp32 的层仍被量化 | `set_object_type(nn.Conv2d, qconfig)` 命中所有 `Conv2d`，循环里只 `continue` 不写配置时仍会回落到 object type / global | 显式声明不量化：`qconfig_mapping.set_module_name(name, None)` |
| 3 | `RuntimeError: number of output names provided (3) exceeded number of outputs (1)` | TorchScript 导出把 `forward` 返回的 `list` 当作一个输出，而 ONNX 图输出必须是张量 | 解包成 tuple 返回：`return *outs,` |

- **问题 1**：prepare / 校准 / convert 均正常，崩溃点是 `torch.onnx.export(..., dynamo=False)` 在追踪前对量化模型的一次前向（`_pre_trace_quant_model`）。不量化 add 后，两侧反量化为 fp32 再相加，导出的 ONNX 中对应 fp32 的 `Add`。
- **问题 2**：`QConfigMapping` 匹配优先级为 `module_name` > `module_name_regex` > `object_type` > `global`，`set_module_name(name, None)` 的 `None` 会被优先采用。`cuda_backbone.py` 用它排除分组卷积（`groups > 1`）；ResNet18 没有分组卷积，本例不触发。
- **问题 3**：timm 的 `features_only=True` 默认返回 list，包一层解包成 tuple，`output_names` / `dynamic_axes` 按 tuple 元素逐个声明（`P3` / `P4` / `P5`）。
