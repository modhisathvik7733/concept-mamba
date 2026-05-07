"""Arm B: Mamba-2 + frozen-operator auxiliary loss with TRUE concept↔pair binding.

Loads operator checkpoints from concept_lm/artifacts/operators/ (produced by
01_reproduce_operators.py) and uses each operator on its OWN concept's pairs.

Usage:
  python -m concept_lm.scripts.03_train_concept --corpus path/to/babylm.txt
Smoke:
  python -m concept_lm.scripts.03_train_concept --smoke --corpus path/to/babylm.txt
"""
from __future__ import annotations

import argparse

import torch

from concept_lm.scripts._common import (
    ROOT,
    add_common_args,
    apply_cli_overrides,
    build_model,
    load_config,
    load_pair_batches,
    make_lm_iterator,
    pick_device,
    setup_tokenizer_and_corpus,
)
from concept_lm.train.operator_loader import load_frozen_operators
from concept_lm.train.trainer import train


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.arm = "concept"
    cfg = apply_cli_overrides(cfg, args)
    if cfg.run_dir == "concept_lm/artifacts/runs/default":
        cfg.run_dir = "concept_lm/artifacts/runs/arm_b_concept"

    device = pick_device(args.device)
    print(f"[03_train_concept] arm=concept device={device}")

    tok, token_stream, _eos, pad_id = setup_tokenizer_and_corpus(cfg)
    model = build_model(cfg, device)

    operators = load_frozen_operators(
        operators_dir=str(ROOT / cfg.operators_dir),
        concept_ids=cfg.concepts,
        operator_dim=cfg.operator_dim,
        device=device,
    )
    print(f"[03_train_concept] loaded {len(operators)} operators: {sorted(operators.keys())}")

    pair_batches = load_pair_batches(cfg, tok, pad_id)
    print(
        f"[03_train_concept] tokenized concept pair batches: "
        + ", ".join(f"{k}={v.src_input_ids.size(0)}" for k, v in pair_batches.items())
    )

    # Sanity: every concept that has an operator should also have pair batches.
    common = sorted(set(operators.keys()) & set(pair_batches.keys()))
    if not common:
        raise RuntimeError(
            "No concepts have BOTH a trained operator and tokenized pairs. "
            "Did you run 01_reproduce_operators.py? Did the BPE filter drop all pairs?"
        )
    operators = {c: operators[c] for c in common}
    pair_batches = {c: pair_batches[c] for c in common}

    lm_iter = make_lm_iterator(token_stream, cfg, seed=cfg.seed)

    train(
        model=model,
        cfg=cfg,
        lm_iter=lm_iter,
        val_token_stream=token_stream,
        pad_id=pad_id,
        operators=operators,
        pair_batches=pair_batches,
        device=device,
        run_dir=ROOT / cfg.run_dir,
    )


if __name__ == "__main__":
    main()
