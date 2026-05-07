"""Concept auxiliary loss using FROZEN ConceptOperators.

Plan §Auxiliary loss:
  z_src = bridge(span_pool(backbone(src)))     # gradients flow back
  z_tgt = bridge(span_pool(backbone(tgt)))     # gradients flow back
  ẑ_tgt = op_c(z_src)                          # op_c FROZEN
  L_c   = MSE(ẑ_tgt, z_tgt) + (1 - cos(ẑ_tgt, z_tgt)).mean()

The function below takes a dict of {concept_id: ConceptOperator} (already loaded
and frozen) and a dict of {concept_id: TokenizedPairBatch}, plus the
ConceptMamba wrapper, and returns the total auxiliary loss + per-concept
diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConceptAuxStats:
    total_loss: torch.Tensor                  # scalar
    per_concept_loss: Dict[str, float]
    per_concept_cos: Dict[str, float]
    n_pairs_per_concept: Dict[str, int]


def concept_aux_loss(
    *,
    model,                                    # ConceptMamba
    operators: Mapping[str, nn.Module],       # frozen ConceptOperator per concept_id
    pair_batches: Mapping[str, "TokenizedPairBatch"],  # {cid: TokenizedPairBatch}
    device: torch.device,
    sample_per_concept: int | None = None,
) -> ConceptAuxStats:
    """Compute the concept aux loss across all concepts and average.

    sample_per_concept: if not None, randomly sample this many pairs per concept
    each step (so each step sees a subset; cheaper).
    """
    losses = []
    per_loss: Dict[str, float] = {}
    per_cos: Dict[str, float] = {}
    per_n: Dict[str, int] = {}

    for cid, batch in pair_batches.items():
        if cid not in operators:
            continue
        op = operators[cid]
        # Optional subsample.
        N = batch.src_input_ids.size(0)
        if sample_per_concept is not None and sample_per_concept < N:
            idx = torch.randperm(N, device="cpu")[:sample_per_concept]
            src_ids = batch.src_input_ids[idx].to(device)
            src_span = batch.src_span[idx].to(device)
            tgt_ids = batch.tgt_input_ids[idx].to(device)
            tgt_span = batch.tgt_span[idx].to(device)
        else:
            src_ids = batch.src_input_ids.to(device)
            src_span = batch.src_span.to(device)
            tgt_ids = batch.tgt_input_ids.to(device)
            tgt_span = batch.tgt_span.to(device)

        z_src = model.forward_concept_word(src_ids, src_span)   # (N, op_dim)
        z_tgt = model.forward_concept_word(tgt_ids, tgt_span)   # (N, op_dim)

        # op is frozen — no_grad on its params is set at load time, but we still
        # let gradients flow through z_src into the model.
        z_pred = op(z_src)                                       # (N, op_dim)

        mse = F.mse_loss(z_pred, z_tgt)
        cos = F.cosine_similarity(z_pred, z_tgt, dim=-1).mean()
        L_c = mse + (1.0 - cos)

        losses.append(L_c)
        per_loss[cid] = float(L_c.detach())
        per_cos[cid] = float(cos.detach())
        per_n[cid] = int(z_src.size(0))

    if not losses:
        zero = torch.zeros((), device=device)
        return ConceptAuxStats(zero, per_loss, per_cos, per_n)

    total = torch.stack(losses).mean()
    return ConceptAuxStats(total, per_loss, per_cos, per_n)


def lambda_schedule(step: int, warmup_steps: int, ramp_steps: int, lambda_max: float) -> float:
    """λ(t): 0 for first warmup_steps, then linear ramp to lambda_max over ramp_steps."""
    if step < warmup_steps:
        return 0.0
    t = step - warmup_steps
    if t >= ramp_steps:
        return lambda_max
    return lambda_max * (t / ramp_steps)
