"""Low-rank updates for the two SO-101 action experts. No PEFT dependency."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus (alpha / rank) * B @ A. Store A and B in FP32."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = alpha / rank
        # Initialize on CPU so adapter creation does not advance the CUDA noise RNG.
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    @property
    def weight(self):
        # LeRobot inspects the projection dtype before calling forward.
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return y + delta.to(y.dtype) * self.scale


def attach_lora(policy, rank, alpha):
    """Adapt Q,V and the small state, time and action projections, never the VLM."""
    if not isinstance(rank, int) or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected a positive rank and alpha.")
    if policy.config.type == "smolvla":
        prefix = "model.vlm_with_expert.lm_expert.layers"
        projections = ["state_proj", "action_time_mlp_in", "action_time_mlp_out"]
    elif policy.config.type == "pi05":
        prefix = "model.paligemma_with_expert.gemma_expert.model.layers"
        projections = ["time_mlp_in", "time_mlp_out"]
    else:
        raise ValueError(f"Unknown model {policy.config.type}")
    targets = [f"model.{k}" for k in ["action_in_proj", "action_out_proj", *projections]]
    layers = policy.get_submodule(prefix)
    if not len(layers):
        raise ValueError("Missing action expert layers")
    for i in range(len(layers)):
        targets.extend(f"{prefix}.{i}.self_attn.{k}_proj" for k in ("q", "v"))
    modules = [(name, policy.get_submodule(name)) for name in targets]
    if not all(isinstance(m, nn.Linear) and m.weight.requires_grad for _, m in modules):
        raise ValueError("Expected unwrapped trainable action projections")
    policy.requires_grad_(False)
    for name, module in modules:
        parent, attr = name.rsplit(".", 1)
        setattr(policy.get_submodule(parent), attr, LoRALinear(module, rank, alpha))
    return dict(rank=rank, alpha=alpha, targets=targets)


def restore_layout(policy, meta):
    """Rebuild the adapter layout before copying a saved checkpoint."""
    cfg = meta.get("lora")
    if cfg is not None and attach_lora(policy, cfg["rank"], cfg["alpha"]) != cfg:
        raise ValueError("LoRA target list does not match this model.")
