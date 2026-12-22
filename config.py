from dataclasses import dataclass, asdict
import torch

@dataclass
class ModelConfig:
    dim: int = 128
    heads: int = 4
    layers: int = 4
    context: int = 128
    vocab: int = 256
    def validate(self):
        if min(self.dim,self.heads,self.layers,self.context)<1 or self.dim%self.heads:
            raise ValueError("Dimensiones incompatibles")
        return self
    def build(self):
        from model import Transformer
        self.validate()
        return Transformer(**asdict(self))

def hardware():
    if not torch.cuda.is_available():
        return dict(device="cpu", precision="fp32", free_bytes=None)
    free,total=torch.cuda.mem_get_info()
    return dict(device="cuda",precision="bf16" if torch.cuda.is_bf16_supported() else "fp16",free_bytes=free,total_bytes=total)

def estimate(config,batch=1):
    model=config.build()
    n=sum(p.numel() for p in model.parameters())
    return dict(parameters=n, parameter_optimizer_bytes=n*16, batch=batch)