"""Loads SelfLearnAI's TSV concept pairs and prepares them for the aux loss.

For each concept c, we read both `text_pairs_train.tsv` and `text_pairs_held_out.tsv`
(when present). Pairs are filtered: the source AND target must each tokenize to
<= max_subwords subword pieces under our BPE — otherwise span-pooling would let
the bridge cheat by attending to a stable suffix.

Output: ConceptPairBatch(concept_id, src_token_ids, tgt_token_ids, src_span, tgt_span).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tokenizers import Tokenizer

from .tokenizer import encode_word


def _strip_comment(s: str) -> str:
    idx = s.find("#")
    return (s[:idx] if idx >= 0 else s).strip()


def read_tsv_pairs(path: Path) -> List[Tuple[str, str]]:
    """SelfLearnAI's TSV format: 'source\\ttarget' per line, '#' starts comment."""
    out: List[Tuple[str, str]] = []
    if not path.exists():
        return out
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                src = _strip_comment(parts[0])
                tgt = _strip_comment(parts[1])
                if src and tgt:
                    out.append((src, tgt))
    return out


# Concept-name → directory mapping under SelfLearnAI/data/.
# Few-shot concepts live under data/few_shot/; the rest at the top level.
CONCEPT_DIR_MAP = {
    "plurality":   "data/plurality",
    "past_tense":  "data/past_tense",
    "comparative": "data/comparative",
    "opposite":    "data/opposite_v2",   # v2 is the curated, stronger variant
    "agentive":    "data/few_shot/agentive",
    "superlative": "data/few_shot/superlative",
}


@dataclass
class ConceptPairs:
    concept_id: str
    train: List[Tuple[str, str]]
    held_out: List[Tuple[str, str]]


def load_concept_pairs(concept_id: str, selflearnai_root: str) -> ConceptPairs:
    sub = CONCEPT_DIR_MAP.get(concept_id)
    if sub is None:
        raise KeyError(f"unknown concept_id: {concept_id}")
    base = Path(os.path.expanduser(selflearnai_root)) / sub
    train = read_tsv_pairs(base / "text_pairs_train.tsv")
    held = read_tsv_pairs(base / "text_pairs_held_out.tsv")
    return ConceptPairs(concept_id=concept_id, train=train, held_out=held)


def filter_by_subword_budget(
    pairs: List[Tuple[str, str]],
    tok: Tokenizer,
    max_subwords: int,
) -> List[Tuple[str, str]]:
    kept = []
    for src, tgt in pairs:
        src_ids = encode_word(tok, src)
        tgt_ids = encode_word(tok, tgt)
        if 1 <= len(src_ids) <= max_subwords and 1 <= len(tgt_ids) <= max_subwords:
            kept.append((src, tgt))
    return kept


@dataclass
class TokenizedPairBatch:
    """Tokenized batch for a SINGLE concept.

    All four tensors are padded to the longest sequence in the batch.
    Spans give the (start, end_exclusive) range over which to pool to get the
    word vector — for byte-level BPE we prefix a space, so the space token is
    included in the span (acceptable: it's the same for src and tgt).
    """
    concept_id: str
    src_input_ids: torch.Tensor   # (N, L_src)
    src_attn_mask: torch.Tensor   # (N, L_src) bool
    src_span: torch.Tensor        # (N, 2)
    tgt_input_ids: torch.Tensor   # (N, L_tgt)
    tgt_attn_mask: torch.Tensor   # (N, L_tgt) bool
    tgt_span: torch.Tensor        # (N, 2)


def tokenize_pairs(
    pairs: List[Tuple[str, str]],
    tok: Tokenizer,
    pad_id: int,
) -> TokenizedPairBatch | None:
    """Tokenize and pad a list of (src, tgt) word pairs into one batch.

    Each row is encoded as just the (space-prefixed) word — short sequences,
    typically 1-2 BPE pieces. Span = full sequence length, since the entire
    encoded sequence is the word.
    """
    if not pairs:
        return None
    src_id_lists = [encode_word(tok, s) for s, _ in pairs]
    tgt_id_lists = [encode_word(tok, t) for _, t in pairs]
    L_src = max(len(x) for x in src_id_lists)
    L_tgt = max(len(x) for x in tgt_id_lists)
    N = len(pairs)

    src_ids = torch.full((N, L_src), pad_id, dtype=torch.long)
    tgt_ids = torch.full((N, L_tgt), pad_id, dtype=torch.long)
    src_mask = torch.zeros((N, L_src), dtype=torch.bool)
    tgt_mask = torch.zeros((N, L_tgt), dtype=torch.bool)
    src_spans = torch.zeros((N, 2), dtype=torch.long)
    tgt_spans = torch.zeros((N, 2), dtype=torch.long)

    for i, (s_ids, t_ids) in enumerate(zip(src_id_lists, tgt_id_lists)):
        src_ids[i, : len(s_ids)] = torch.tensor(s_ids, dtype=torch.long)
        tgt_ids[i, : len(t_ids)] = torch.tensor(t_ids, dtype=torch.long)
        src_mask[i, : len(s_ids)] = True
        tgt_mask[i, : len(t_ids)] = True
        src_spans[i, 0] = 0
        src_spans[i, 1] = len(s_ids)
        tgt_spans[i, 0] = 0
        tgt_spans[i, 1] = len(t_ids)

    return TokenizedPairBatch(
        concept_id="",  # caller fills
        src_input_ids=src_ids,
        src_attn_mask=src_mask,
        src_span=src_spans,
        tgt_input_ids=tgt_ids,
        tgt_attn_mask=tgt_mask,
        tgt_span=tgt_spans,
    )


def load_all_concepts_for_training(
    concept_ids: List[str],
    selflearnai_root: str,
    tok: Tokenizer,
    max_subwords: int,
    pad_id: int,
) -> Dict[str, TokenizedPairBatch]:
    """Returns concept_id → TokenizedPairBatch over the FILTERED training pairs."""
    out: Dict[str, TokenizedPairBatch] = {}
    for cid in concept_ids:
        cp = load_concept_pairs(cid, selflearnai_root)
        kept = filter_by_subword_budget(cp.train, tok, max_subwords)
        batch = tokenize_pairs(kept, tok, pad_id)
        if batch is None:
            continue
        batch.concept_id = cid
        out[cid] = batch
    return out


def load_all_concepts_for_eval(
    concept_ids: List[str],
    selflearnai_root: str,
    tok: Tokenizer,
    max_subwords: int,
    pad_id: int,
) -> Dict[str, TokenizedPairBatch]:
    """Held-out pairs only, for eval/operator_eval.py."""
    out: Dict[str, TokenizedPairBatch] = {}
    for cid in concept_ids:
        cp = load_concept_pairs(cid, selflearnai_root)
        kept = filter_by_subword_budget(cp.held_out, tok, max_subwords)
        if not kept:
            # If no held_out file exists, take a small slice of train as a placeholder.
            kept_alt = filter_by_subword_budget(cp.train[-min(8, len(cp.train)) :], tok, max_subwords)
            kept = kept_alt
        batch = tokenize_pairs(kept, tok, pad_id)
        if batch is None:
            continue
        batch.concept_id = cid
        out[cid] = batch
    return out
