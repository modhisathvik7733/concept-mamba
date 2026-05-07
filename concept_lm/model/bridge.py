"""Bridge: maps Mamba pooled hidden state to operator space.

Plan §Architecture: single Linear(d_model, operator_dim) — no MLP, no GELU,
no LayerNorm. Lower capacity = pressure flows back into the Mamba backbone,
which is what we want to change.

Fallback (kind='mlp') is a 2-layer MLP, used only if the linear bridge fails
to converge (Risk 6 in the plan).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LinearBridge(nn.Module):
    """Single linear projection. ~393K params at 512→768."""

    def __init__(self, d_model: int, operator_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, operator_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MLPBridge(nn.Module):
    """Fallback MLP bridge — only enable if LinearBridge under-fits training pairs."""

    def __init__(self, d_model: int, operator_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, operator_dim),
            nn.LayerNorm(operator_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_bridge(kind: str, d_model: int, operator_dim: int) -> nn.Module:
    if kind == "linear":
        return LinearBridge(d_model, operator_dim)
    if kind == "mlp":
        return MLPBridge(d_model, operator_dim)
    raise ValueError(f"unknown bridge kind: {kind}")
