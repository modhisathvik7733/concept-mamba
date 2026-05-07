"""Streams the LM training corpus and produces (input_ids, labels) batches.

We don't ship the corpus — the user provides a path to a plain text file
(one document per line is fine; we just concatenate). For BabyLM-Strict-Small,
download from https://github.com/babylm/babylm_data and concatenate the .train
files into one .txt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, List

import torch
from tokenizers import Tokenizer


def stream_text(path: str) -> Iterator[str]:
    p = Path(path)
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                yield line


def encode_corpus(path: str, tok: Tokenizer, eos_id: int) -> torch.Tensor:
    """Encode the full corpus to a 1-D LongTensor of token ids.

    For an MVP-scale corpus (10M words ~= 14M BPE tokens at 8k vocab) this fits
    comfortably in RAM as int32 / int64. We append eos_id between lines.
    """
    ids: List[int] = []
    for line in stream_text(path):
        enc = tok.encode(line).ids
        ids.extend(enc)
        ids.append(eos_id)
    return torch.tensor(ids, dtype=torch.long)


def lm_batches(
    token_stream: torch.Tensor,
    seq_len: int,
    batch_size: int,
    rng: torch.Generator,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite iterator of (input_ids, labels). Random offsets per batch.

    labels = input_ids shifted by 1; the trainer applies cross-entropy with the
    last position dropped.
    """
    N = token_stream.size(0)
    if N < seq_len + 2:
        raise ValueError(
            f"corpus has only {N} tokens, need at least seq_len+2={seq_len + 2}"
        )
    while True:
        # Sample batch_size random start offsets.
        offsets = torch.randint(
            low=0, high=N - seq_len - 1, size=(batch_size,), generator=rng
        )
        x = torch.stack([token_stream[o : o + seq_len] for o in offsets], dim=0)
        y = torch.stack([token_stream[o + 1 : o + seq_len + 1] for o in offsets], dim=0)
        yield x, y


def lm_validation_batch(
    token_stream: torch.Tensor,
    seq_len: int,
    batch_size: int,
    seed: int = 12345,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic validation batch — same seed every call so val loss is comparable across runs."""
    g = torch.Generator()
    g.manual_seed(seed)
    return next(lm_batches(token_stream, seq_len, batch_size, g))
