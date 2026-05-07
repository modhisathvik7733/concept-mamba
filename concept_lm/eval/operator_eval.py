"""Held-out operator fidelity:

For each concept c with frozen operator op_c and held-out pairs (src, tgt):
  cos( op_c( bridge( pool( backbone(src) ) ) ),
       bridge( pool( backbone(tgt) ) ) )

Higher = the model's representations respect the concept algebra on UNSEEN words.
Random baseline is near 0 (random unit vectors in 768-dim).
"""
from __future__ import annotations

from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def operator_fidelity_per_concept(
    *,
    model,                                      # ConceptMamba
    operators: Mapping[str, nn.Module],         # frozen
    held_out_batches: Mapping[str, "TokenizedPairBatch"],
    device: torch.device,
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    model.eval()
    for cid, batch in held_out_batches.items():
        if cid not in operators:
            continue
        op = operators[cid]
        src_ids = batch.src_input_ids.to(device)
        tgt_ids = batch.tgt_input_ids.to(device)
        src_span = batch.src_span.to(device)
        tgt_span = batch.tgt_span.to(device)
        z_src = model.forward_concept_word(src_ids, src_span)
        z_tgt = model.forward_concept_word(tgt_ids, tgt_span)
        z_pred = op(z_src)
        cos = F.cosine_similarity(z_pred, z_tgt, dim=-1)
        mse = F.mse_loss(z_pred, z_tgt)
        out[cid] = {
            "cos_mean": float(cos.mean()),
            "cos_std": float(cos.std()),
            "mse": float(mse),
            "n": int(z_src.size(0)),
        }
    model.train()
    return out
