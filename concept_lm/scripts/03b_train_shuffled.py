"""Arm C: shuffled-operator control.

Identical to 03_train_concept.py except the operator↔concept binding is
deterministically shuffled — the operator originally trained for `plurality`
is applied on `past_tense` pairs, etc. (See train.operator_loader.shuffle_operator_binding.)

Critical for attribution: if Arm B (true binding) and Arm C (shuffled) reach
similar metrics, the gain comes from auxiliary regularization in general,
NOT from operator semantics specifically.

Usage:
  python -m concept_lm.scripts.03b_train_shuffled --corpus path/to/babylm.txt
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
from concept_lm.train.operator_loader import (
    load_frozen_operators,
    shuffle_operator_binding,
)
from concept_lm.train.trainer import train


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--shuffle-seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.arm = "shuffled"
    cfg = apply_cli_overrides(cfg, args)
    if cfg.run_dir == "concept_lm/artifacts/runs/default":
        cfg.run_dir = "concept_lm/artifacts/runs/arm_c_shuffled"

    device = pick_device(args.device)
    print(f"[03b_train_shuffled] arm=shuffled device={device} shuffle_seed={args.shuffle_seed}")

    tok, token_stream, _eos, pad_id = setup_tokenizer_and_corpus(cfg)
    model = build_model(cfg, device)

    operators_true = load_frozen_operators(
        operators_dir=str(ROOT / cfg.operators_dir),
        concept_ids=cfg.concepts,
        operator_dim=cfg.operator_dim,
        device=device,
    )
    pair_batches = load_pair_batches(cfg, tok, pad_id)

    common = sorted(set(operators_true.keys()) & set(pair_batches.keys()))
    if len(common) < 2:
        raise RuntimeError(
            f"Need at least 2 concepts to shuffle; found {len(common)}: {common}"
        )

    operators_true = {c: operators_true[c] for c in common}
    pair_batches = {c: pair_batches[c] for c in common}

    operators = shuffle_operator_binding(operators_true, seed=args.shuffle_seed)

    # Print the shuffled binding so it's recoverable from logs.
    print("[03b_train_shuffled] operator binding (cid -> originally trained for):")
    keys = list(operators_true.keys())
    for cid in keys:
        # Identify which original operator landed under this cid.
        for orig in keys:
            if operators[cid] is operators_true[orig]:
                print(f"    {cid} <- {orig}")
                break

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
