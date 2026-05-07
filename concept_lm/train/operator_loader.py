"""Load frozen ConceptOperator checkpoints from disk for use as aux supervision."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

# Make selflearnai importable from $SELFLEARNAI_ROOT (defaults to ~/SelfLearnAI).
sys.path.insert(0, os.environ.get("SELFLEARNAI_ROOT", os.path.expanduser("~/SelfLearnAI")))
from selflearnai.concepts.operator import ConceptOperator


def load_frozen_operators(
    operators_dir: str,
    concept_ids: List[str],
    operator_dim: int,
    device: torch.device,
) -> Dict[str, nn.Module]:
    """Returns {concept_id: frozen ConceptOperator}.

    Operators are loaded onto `device`, set to eval(), and have requires_grad=False
    on every parameter.
    """
    out: Dict[str, nn.Module] = {}
    base = Path(operators_dir)
    for cid in concept_ids:
        path = base / f"{cid}.pt"
        if not path.exists():
            print(f"  [load_frozen_operators] WARN: {path} missing, skipping {cid}")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=False)
        op = ConceptOperator(dim=operator_dim).to(device)
        op.load_state_dict(ckpt["fwd_state_dict"])
        op.eval()
        for p in op.parameters():
            p.requires_grad_(False)
        out[cid] = op
    return out


def shuffle_operator_binding(
    operators: Dict[str, nn.Module],
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Arm-C control: deterministically shuffle the operator↔concept binding.

    Returns a new dict where the operator originally trained for concept A is
    now keyed under concept B (etc.), per a fixed permutation.

    Guarantees:
      - Permutation is deterministic given `seed`.
      - No concept_id is mapped to its own operator (derangement).
    """
    keys = sorted(operators.keys())
    if len(keys) < 2:
        return dict(operators)
    g = torch.Generator()
    g.manual_seed(seed)
    # Generate a derangement: keep sampling permutations until no fixed points.
    for _ in range(100):
        perm = torch.randperm(len(keys), generator=g).tolist()
        if all(perm[i] != i for i in range(len(keys))):
            break
    else:
        # Fallback: cyclic shift by 1 (always a derangement for len >= 2).
        perm = [(i + 1) % len(keys) for i in range(len(keys))]
    shuffled = {}
    for i, cid in enumerate(keys):
        shuffled[cid] = operators[keys[perm[i]]]
    return shuffled
