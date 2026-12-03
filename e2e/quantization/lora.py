import math

import torch
from torch import nn

from e2e.quantization.custom import QuantizedLinear

from pydantic import BaseModel, Field

# lora config
class LoraConfig(BaseModel):
    adapter_name: str = Field(default="default", description="lora adapter name")
    r: int = Field(default=8, description="lora rank")
    alpha: int = Field(default=16, description="lora alpha")
    modules: list = Field(default_factory=lambda: ['linear'], min_length=1, description="modules to apply lora")
    inference_mode: bool = Field(default=False, description="whether to apply lora in inference mode")


# lora linear
class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        r: int = 8,
        alpha: int = 16,
        adapter: str = "default"
    ):
        super(LoRALinear, self).__init__()

        self.base = base
        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()

        self.r = {}
        self.alpha = {}
        self.scaling = {}
        self.active = adapter

        self.add_adapter(adapter, r, alpha)


    def add_adapter(
        self,
        name: str,
        r: int = 8,
        alpha: int = 16
    ):
        self.r[name] = r
        self.alpha[name] = alpha
        self.scaling[name] = alpha / r

        A = nn.Linear(self.base.in_features, r, bias=False)
        B = nn.Linear(r, self.base.out_features, bias=False)
        nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
        nn.init.zeros_(B.weight)

        self.lora_A[name] = A
        self.lora_B[name] = B

    def delta(self, name: str):
        return (self.lora_B[name].weight @ self.lora_A[name].weight) * self.scaling[name]


    def forward(self, x):
        o = self.base(x)
        return o + self.lora_B[self.active](self.lora_A[self.active](x)) * self.scaling[self.active]

    def set_adapter(
        self, 
        name: str,
        inference_mode: bool = False
    ):
        if inference_mode:
            params = (
                *self.lora_A[name].parameters(),
                *self.lora_B[name].parameters(),
            )
            for param in params:
                param.requires_grad_(False)
        self.active = name


@torch.no_grad()
def inject_adapter(
    model: nn.Module,
    config: LoraConfig,
):
    '''
    inject lora adapter to model, default on CPU device
    '''
    for name, module in model.named_children():
        if isinstance(module, nn.Linear | QuantizedLinear):
            lora_module = LoRALinear(
                module,
                config.r,
                config.alpha,
                config.adapter_name,
            )
            setattr(model, name, lora_module)
            continue
        
        inject_adapter(module, config)

@torch.no_grad()
def add_adapter(
    model: nn.Module,
    config: LoraConfig,
):
    '''
    add lora adapter to model, default on CPU device
    NOTE: execute after inject_adapter
    '''
    for module in model.children():
        if isinstance(module, LoRALinear):
            module.add_adapter(
                name=config.adapter_name,
                r=config.r,
                alpha=config.alpha
            )
        
        add_adapter(module, config)

@torch.no_grad()
def set_adapter(
    model: nn.Module,
    adapter_name: str = 'default',
    inference_mode: bool = False,
):
    '''
    set lora adapter, default on CPU device
    NOTE: execute after inject_adapter
    '''
    for module in model.children():
        if isinstance(module, LoRALinear):
            try:
                module.set_adapter(
                    adapter_name,
                    inference_mode,
                )
            except:
                raise ValueError(f"adapter {adapter_name} is not exist")
        
        set_adapter(module, adapter_name, inference_mode)


if __name__ == '__main__':
    
    m = nn.Sequential(
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
    )

    config = LoraConfig()
    inject_adapter(m, config)
    config = LoraConfig(adapter_name='abc')
    add_adapter(m, config)
    set_adapter(m, config.adapter_name, config.inference_mode)