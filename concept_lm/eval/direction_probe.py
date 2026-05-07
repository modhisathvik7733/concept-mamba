"""Linear probe: does a concept's source-vs-target distinction live as a
linear direction in the model's hidden states?

For each concept, collect bridge(pool(backbone(*))) for all (src, tgt) words,
label src=0, tgt=1, fit a logistic regression with held-out split, report AUC.

Higher AUC = the model has encoded the concept axis as a linear direction.
Random baseline = 0.5.
"""
from __future__ import annotations

from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logistic_regression(X: torch.Tensor, y: torch.Tensor, epochs: int = 300, lr: float = 0.1):
    """Tiny LR on CPU. X: (N, D), y: (N,) in {0, 1}."""
    D = X.size(1)
    w = torch.zeros(D, requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        logits = X @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y.float())
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


def _auc(scores: torch.Tensor, y: torch.Tensor) -> float:
    """Mann-Whitney U AUC. scores: (N,), y: (N,) in {0,1}."""
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    pairs = pos.unsqueeze(1) > neg.unsqueeze(0)
    ties = pos.unsqueeze(1) == neg.unsqueeze(0)
    return float((pairs.float().sum() + 0.5 * ties.float().sum()) / (pos.numel() * neg.numel()))


@torch.no_grad()
def _embed_words(model, ids: torch.Tensor, spans: torch.Tensor, device) -> torch.Tensor:
    return model.forward_concept_word(ids.to(device), spans.to(device)).detach().cpu()


@torch.no_grad()
def direction_probe_auc(
    *,
    model,
    train_batches: Mapping[str, "TokenizedPairBatch"],
    held_out_batches: Mapping[str, "TokenizedPairBatch"],
    device: torch.device,
) -> Dict[str, dict]:
    """Fit a probe per concept on `train_batches`, report AUC on `held_out_batches`."""
    model.eval()
    out: Dict[str, dict] = {}
    for cid in train_batches:
        tr = train_batches[cid]
        ho = held_out_batches.get(cid)
        if ho is None or tr.src_input_ids.size(0) < 2:
            continue
        z_tr_src = _embed_words(model, tr.src_input_ids, tr.src_span, device)
        z_tr_tgt = _embed_words(model, tr.tgt_input_ids, tr.tgt_span, device)
        X_tr = torch.cat([z_tr_src, z_tr_tgt], dim=0)
        y_tr = torch.cat(
            [torch.zeros(z_tr_src.size(0)), torch.ones(z_tr_tgt.size(0))]
        )
        # Re-enable autograd just for the probe fit.
        with torch.enable_grad():
            w, b = _logistic_regression(X_tr, y_tr)
        z_ho_src = _embed_words(model, ho.src_input_ids, ho.src_span, device)
        z_ho_tgt = _embed_words(model, ho.tgt_input_ids, ho.tgt_span, device)
        X_ho = torch.cat([z_ho_src, z_ho_tgt], dim=0)
        y_ho = torch.cat(
            [torch.zeros(z_ho_src.size(0)), torch.ones(z_ho_tgt.size(0))]
        )
        scores = X_ho @ w + b
        auc = _auc(scores, y_ho)
        out[cid] = {"auc": auc, "n_train": int(X_tr.size(0)), "n_held_out": int(X_ho.size(0))}
    model.train()
    return out
