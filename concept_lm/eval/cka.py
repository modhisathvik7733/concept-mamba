"""Centered Kernel Alignment (CKA) — measures representational similarity
between two models on the same input batch.

Plan §Evaluation: track CKA(Arm B vs Arm A) and CKA(Arm C vs Arm A) at each
checkpoint. If Arm B drifts from baseline more than Arm C, the geometry is
operator-specific (not just generic regularization).

Linear CKA, debiased version (Kornblith et al., 2019).
"""
from __future__ import annotations

import torch


def _gram_centered(X: torch.Tensor) -> torch.Tensor:
    """X: (N, D). Returns the centered (Gram) matrix XX^T with row+col means subtracted."""
    K = X @ X.t()                                  # (N, N)
    n = K.size(0)
    unit = torch.ones(n, n, device=K.device) / n
    return K - unit @ K - K @ unit + unit @ K @ unit


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """X, Y: (N, D_x), (N, D_y). Returns scalar CKA in [0, 1]."""
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    # HSIC numerator = ||X^T Y||_F^2
    XtY = X.t() @ Y
    num = (XtY ** 2).sum()
    den_x = (X.t() @ X).pow(2).sum().sqrt()
    den_y = (Y.t() @ Y).pow(2).sum().sqrt()
    return float(num / (den_x * den_y + 1e-12))


@torch.no_grad()
def cka_two_models(
    *,
    model_a,                    # baseline ConceptMamba
    model_b,                    # variant ConceptMamba
    input_ids: torch.Tensor,    # (B, L) — same input goes to both
    device: torch.device,
) -> dict:
    """Compute CKA on the post-final-norm hidden states of each model.

    Both models must be the same architecture (same d_model, n_layer); we only
    compare the FINAL hidden state. (Per-layer CKA would require modifying
    MixerModel.forward to capture intermediates — out of scope for MVP.)
    """
    model_a.eval(); model_b.eval()
    x = input_ids.to(device)
    _, h_a = model_a.forward_lm(x)              # (B, L, D)
    _, h_b = model_b.forward_lm(x)              # (B, L, D)
    # Flatten over the time dimension so CKA sees (B*L, D) representations.
    Xa = h_a.reshape(-1, h_a.size(-1)).float()
    Xb = h_b.reshape(-1, h_b.size(-1)).float()
    return {
        "cka_final": linear_cka(Xa, Xb),
        "n_tokens": int(Xa.size(0)),
    }
