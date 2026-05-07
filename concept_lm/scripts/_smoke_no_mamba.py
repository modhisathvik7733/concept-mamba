"""Smoke test that exercises everything EXCEPT Mamba's CUDA kernels.

We mock the Mamba forward pass with a tiny linear "fake backbone" so we can
verify shapes, gradient flow, and the aux-loss math on a CPU/MPS Mac.

This complements the Mamba-dependent smoke test that must run on a CUDA box.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SELFLEARNAI_ROOT = os.environ.get("SELFLEARNAI_ROOT", os.path.expanduser("~/SelfLearnAI"))
sys.path.insert(0, SELFLEARNAI_ROOT)

from selflearnai.concepts.operator import ConceptOperator

from concept_lm.model.bridge import LinearBridge
from concept_lm.model.span_pool import span_mean_pool
from concept_lm.losses.operator_loss import concept_aux_loss, lambda_schedule
from concept_lm.eval.cka import linear_cka
from concept_lm.eval.direction_probe import _auc, _logistic_regression
from concept_lm.train.operator_loader import shuffle_operator_binding


class FakeBackboneModel(nn.Module):
    """Stands in for ConceptMamba on Mac. forward_lm/forward_concept_word
    have the SAME interface as the real wrapper."""
    def __init__(self, vocab_size=128, d_model=64, operator_dim=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.bridge = LinearBridge(d_model, operator_dim)

    def forward_lm(self, x):
        h = self.proj(self.embed(x))
        return self.lm_head(h), h

    def forward_concept_word(self, x, span):
        h = self.proj(self.embed(x))
        pooled = span_mean_pool(h, span)
        return self.bridge(pooled)


def smoke_bridge():
    print("[smoke] LinearBridge: ", end="")
    b = LinearBridge(512, 768)
    z = torch.randn(4, 512, requires_grad=True)
    out = b(z)
    out.sum().backward()
    assert out.shape == (4, 768)
    assert z.grad is not None and z.grad.abs().sum() > 0
    print("OK")


def smoke_span_pool():
    print("[smoke] span_mean_pool: ", end="")
    h = torch.randn(3, 5, 8)
    spans = torch.tensor([[0, 2], [1, 4], [0, 5]])
    out = span_mean_pool(h, spans)
    assert out.shape == (3, 8)
    # Row 0: mean of positions 0..2 -> matches manual calc.
    assert torch.allclose(out[0], h[0, 0:2].mean(dim=0))
    print("OK")


def smoke_aux_loss_math():
    print("[smoke] concept_aux_loss math + grad flow: ", end="")
    # Tiny fake model + 3 fake concepts, dim=64.
    torch.manual_seed(0)
    model = FakeBackboneModel(operator_dim=64)
    operators = {
        cid: ConceptOperator(dim=64) for cid in ["plurality", "past_tense", "comparative"]
    }
    # Freeze operators.
    for op in operators.values():
        op.eval()
        for p in op.parameters():
            p.requires_grad_(False)

    # Build fake pair batches.
    from concept_lm.data.concept_pairs import TokenizedPairBatch
    def make_batch(cid, n=4):
        L = 3
        return TokenizedPairBatch(
            concept_id=cid,
            src_input_ids=torch.randint(0, 128, (n, L)),
            src_attn_mask=torch.ones((n, L), dtype=torch.bool),
            src_span=torch.tensor([[0, 2]] * n, dtype=torch.long),
            tgt_input_ids=torch.randint(0, 128, (n, L)),
            tgt_attn_mask=torch.ones((n, L), dtype=torch.bool),
            tgt_span=torch.tensor([[0, 2]] * n, dtype=torch.long),
        )
    batches = {cid: make_batch(cid) for cid in operators}

    stats = concept_aux_loss(
        model=model, operators=operators, pair_batches=batches,
        device=torch.device("cpu"), sample_per_concept=None,
    )
    assert stats.total_loss.requires_grad
    assert all(cid in stats.per_concept_cos for cid in operators)
    stats.total_loss.backward()
    # Bridge weights AND backbone embed should have non-zero grads.
    g_bridge = model.bridge.proj.weight.grad
    g_embed = model.embed.weight.grad
    assert g_bridge is not None and g_bridge.abs().sum() > 0
    assert g_embed is not None and g_embed.abs().sum() > 0
    # Operator params should have NO grad (frozen).
    for op in operators.values():
        for p in op.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0
    print(f"OK (loss={float(stats.total_loss):.4f}, per_concept_cos={ {k: round(v,3) for k,v in stats.per_concept_cos.items()} })")


def smoke_lambda_schedule():
    print("[smoke] lambda_schedule: ", end="")
    assert lambda_schedule(0, 500, 1000, 0.1) == 0.0
    assert lambda_schedule(499, 500, 1000, 0.1) == 0.0
    assert lambda_schedule(500, 500, 1000, 0.1) == 0.0
    assert abs(lambda_schedule(1000, 500, 1000, 0.1) - 0.05) < 1e-9
    assert lambda_schedule(1500, 500, 1000, 0.1) == 0.1
    assert lambda_schedule(9999, 500, 1000, 0.1) == 0.1
    print("OK")


def smoke_cka():
    print("[smoke] linear_cka: ", end="")
    X = torch.randn(20, 16)
    cka_self = linear_cka(X, X)
    cka_zero = linear_cka(X, torch.randn(20, 16) * 0)  # Y is constant -> NaN protection
    assert abs(cka_self - 1.0) < 1e-4, f"self CKA = {cka_self}"
    Y = X @ torch.randn(16, 16)  # linear remix should still give high CKA
    cka_remix = linear_cka(X, Y)
    assert cka_remix > 0.5
    print(f"OK (self={cka_self:.3f}, remix={cka_remix:.3f})")


def smoke_direction_probe():
    print("[smoke] direction_probe utilities: ", end="")
    # Build a separable problem.
    torch.manual_seed(0)
    pos = torch.randn(20, 16) + 1.0
    neg = torch.randn(20, 16) - 1.0
    X = torch.cat([pos, neg], dim=0)
    y = torch.cat([torch.ones(20), torch.zeros(20)])
    w, b = _logistic_regression(X, y, epochs=500)
    scores = X @ w + b
    auc = _auc(scores, y)
    assert auc > 0.95, f"AUC too low: {auc}"
    print(f"OK (auc={auc:.3f})")


def smoke_shuffle():
    print("[smoke] shuffle_operator_binding (derangement): ", end="")
    ops = {f"c{i}": object() for i in range(5)}
    shuffled = shuffle_operator_binding(ops, seed=0)
    # Identity check: no key maps to its original object.
    n_fixed = sum(1 for k in ops if shuffled[k] is ops[k])
    assert n_fixed == 0, f"derangement violated: {n_fixed} fixed points"
    # All 5 originals should still be present, just rebound.
    assert set(id(v) for v in shuffled.values()) == set(id(v) for v in ops.values())
    print("OK")


def smoke_data_loading():
    print(f"[smoke] concept pair loading from {SELFLEARNAI_ROOT}: ", end="")
    from concept_lm.data.concept_pairs import load_concept_pairs
    cp = load_concept_pairs("plurality", SELFLEARNAI_ROOT)
    assert len(cp.train) > 0, "no training pairs loaded"
    print(f"OK ({len(cp.train)} train, {len(cp.held_out)} held-out for plurality)")


if __name__ == "__main__":
    print("=" * 60)
    print("CONCEPT_LM partial smoke test (no Mamba kernels)")
    print("=" * 60)
    smoke_bridge()
    smoke_span_pool()
    smoke_lambda_schedule()
    smoke_cka()
    smoke_direction_probe()
    smoke_shuffle()
    smoke_data_loading()
    smoke_aux_loss_math()
    print("=" * 60)
    print("ALL PARTIAL SMOKE TESTS PASSED")
    print("Mamba-dependent smoke tests must run on a CUDA machine.")
    print("=" * 60)
