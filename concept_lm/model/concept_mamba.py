"""ConceptMamba: wraps MambaLMHeadModel with a Bridge head.

Public API:
  - forward_lm(input_ids) -> (logits, last_hidden_states)
  - forward_concept_word(input_ids, attn_mask, span) -> (B, operator_dim)

The wrapper does NOT modify mamba_ssm code. It calls
  MambaLMHeadModel.backbone(input_ids)
directly to obtain the post-final-norm hidden states (B, L, d_model), then
either applies lm_head (for LM loss) or pools+bridges (for concept aux loss).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from .bridge import make_bridge
from .span_pool import span_mean_pool


class ConceptMamba(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        vocab_size: int,
        ssm_layer: str,
        operator_dim: int,
        bridge_kind: str,
        tie_embeddings: bool = True,
        rms_norm: bool = True,
        residual_in_fp32: bool = True,
        fused_add_norm: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.cfg = MambaConfig(
            d_model=d_model,
            n_layer=n_layer,
            vocab_size=vocab_size,
            ssm_cfg={"layer": ssm_layer},
            tie_embeddings=tie_embeddings,
            rms_norm=rms_norm,
            residual_in_fp32=residual_in_fp32,
            fused_add_norm=fused_add_norm,
        )
        self.mamba = MambaLMHeadModel(self.cfg, device=device, dtype=dtype)
        self.bridge = make_bridge(bridge_kind, d_model, operator_dim)
        self.operator_dim = operator_dim

    # -------------------------------------------------------------------
    # LM path: returns logits + last hidden states for downstream use.
    # We replicate MambaLMHeadModel.forward but keep the hidden states.
    # -------------------------------------------------------------------
    def forward_lm(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.mamba.backbone(input_ids)            # (B, L, d_model)
        logits = self.mamba.lm_head(h)                # (B, L, vocab)
        return logits, h

    # -------------------------------------------------------------------
    # Concept path: pool hidden states over the word span and bridge.
    # -------------------------------------------------------------------
    def forward_concept_word(
        self,
        input_ids: torch.Tensor,   # (B, L)
        span: torch.Tensor,        # (B, 2)
    ) -> torch.Tensor:
        h = self.mamba.backbone(input_ids)            # (B, L, d_model)
        pooled = span_mean_pool(h, span)              # (B, d_model)
        z = self.bridge(pooled)                       # (B, operator_dim)
        return z

    # Alias for symmetry.
    def encode_word(self, input_ids: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        return self.forward_concept_word(input_ids, span)
