"""Minimal compositional-generalization probe.

This is intentionally lightweight for the MVP — not the full COGS benchmark.
We test whether the model's representation respects 2-step concept composition:

  z_word                            (e.g., embed("dog"))
  -> apply op_plurality              ≈ embed("dogs")
  -> apply op_comparative                ≈ embed("bigger dogs")    [ill-defined for nouns,
                                          but the cosine to the manual reference
                                          serves as a structural signal]

Concretely, for any pair (concept_a, concept_b) we evaluate held-out base words
under op_b ∘ op_a and compare to a hand-curated 2-step reference set if available;
otherwise we just report the cosine of the chained representation against
baseline embeddings of plausible compositional words listed in
data/composition_pairs/{a}+{b}.tsv (file optional).

This file is a SKELETON for end-of-run analysis; expand the reference data later.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def chain_two_operators(
    *,
    model,                                      # ConceptMamba
    operators: Mapping[str, nn.Module],         # frozen
    base_input_ids: torch.Tensor,               # (N, L)
    base_span: torch.Tensor,                    # (N, 2)
    concept_a: str,
    concept_b: str,
    device: torch.device,
) -> torch.Tensor:
    """Returns (N, op_dim) = op_b(op_a(bridge(pool(backbone(base)))))."""
    if concept_a not in operators or concept_b not in operators:
        raise KeyError("operator missing for one of the concepts")
    z = model.forward_concept_word(base_input_ids.to(device), base_span.to(device))
    z = operators[concept_a](z)
    z = operators[concept_b](z)
    return z


@torch.no_grad()
def composition_self_consistency(
    *,
    model,
    operators: Mapping[str, nn.Module],
    a_b: list[tuple[str, str]],                 # ordered concept pairs
    base_batches: Mapping[str, "TokenizedPairBatch"],  # provides base words per concept
    device: torch.device,
) -> Dict[str, float]:
    """For each (a, b), compute the composed representation and the inverse-composed
    representation; report cosine similarity (should be high if operators are
    invertible AND composable).

    NOTE: requires inverse operators. For MVP we only have forward; this function
    returns a placeholder dict and is meant to be filled in once inverse operators
    are loaded too (the operator checkpoint already saves both fwd and inv state dicts).
    """
    return {f"{a}->{b}": float("nan") for a, b in a_b}
