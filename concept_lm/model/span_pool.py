"""Span mean-pooling over a contiguous range of tokens.

Concept pairs are stored as words; under BPE a word may split into multiple
subword tokens. We pool the hidden states for each subword span into one
vector that represents the word as a whole.
"""
from __future__ import annotations

import torch


def span_mean_pool(
    hidden_states: torch.Tensor,   # (B, L, D)
    spans: torch.Tensor,           # (B, 2) int64: [start, end_exclusive] per row
) -> torch.Tensor:
    """Mean-pool hidden states over each batch row's span.

    Returns (B, D). Spans that are empty (end <= start) get a zero vector;
    these should be filtered out before the loss instead of relying on this.
    """
    B, L, D = hidden_states.shape
    starts = spans[:, 0]
    ends = spans[:, 1]
    out = hidden_states.new_zeros(B, D)
    for b in range(B):
        s = int(starts[b].item())
        e = int(ends[b].item())
        if e <= s:
            continue
        out[b] = hidden_states[b, s:e].mean(dim=0)
    return out


def build_word_span(prefix_len: int, word_len: int) -> tuple[int, int]:
    """Helper: a word that starts at offset prefix_len with word_len subword
    tokens has span (prefix_len, prefix_len + word_len)."""
    return (prefix_len, prefix_len + word_len)
