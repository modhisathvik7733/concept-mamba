"""Mamba × SelfLearnAI: concept-regularized pretraining.

Three experimental arms (see /Users/chintu/.claude/plans/dont-write-dirctly-first-dazzling-wozniak.md):
  A — vanilla Mamba-2 (baseline)
  B — Mamba-2 with frozen-operator auxiliary loss (true concept↔pair binding)
  C — Mamba-2 with operator↔concept binding deterministically shuffled (control)

Operator space is raw GTE-base 768-dim (no Stage-1 adapter dependency).
"""

OPERATOR_DIM = 768
