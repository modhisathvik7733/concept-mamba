"""Arm A: vanilla Mamba-2 baseline. LM loss only, no aux supervision.

Usage:
  python -m concept_lm.scripts.02_train_baseline --corpus path/to/babylm.txt
Smoke:
  python -m concept_lm.scripts.02_train_baseline --smoke --corpus path/to/babylm.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from concept_lm.scripts._common import (
    ROOT,
    add_common_args,
    apply_cli_overrides,
    build_model,
    load_config,
    make_lm_iterator,
    pick_device,
    setup_tokenizer_and_corpus,
)
from concept_lm.train.trainer import train


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.arm = "baseline"
    cfg = apply_cli_overrides(cfg, args)
    if cfg.run_dir == "concept_lm/artifacts/runs/default":
        cfg.run_dir = "concept_lm/artifacts/runs/arm_a_baseline"

    device = pick_device(args.device)
    print(f"[02_train_baseline] arm=baseline device={device}")

    tok, token_stream, _eos, pad_id = setup_tokenizer_and_corpus(cfg)
    model = build_model(cfg, device)

    lm_iter = make_lm_iterator(token_stream, cfg, seed=cfg.seed)

    train(
        model=model,
        cfg=cfg,
        lm_iter=lm_iter,
        val_token_stream=token_stream,
        pad_id=pad_id,
        operators=None,
        pair_batches=None,
        device=device,
        run_dir=ROOT / cfg.run_dir,
    )


if __name__ == "__main__":
    main()
