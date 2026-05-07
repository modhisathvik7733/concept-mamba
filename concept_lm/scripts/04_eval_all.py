"""Evaluate one or more checkpoints across the full battery.

Metrics:
  - Validation perplexity
  - Per-concept operator fidelity (held-out cosine)
  - Per-concept linear probe AUC
  - Pairwise CKA between checkpoints (if --baseline-ckpt given)

Usage:
  python -m concept_lm.scripts.04_eval_all \\
      --ckpt concept_lm/artifacts/runs/arm_a_baseline/ckpt_step003000.pt \\
      --ckpt concept_lm/artifacts/runs/arm_b_concept/ckpt_step003000.pt \\
      --ckpt concept_lm/artifacts/runs/arm_c_shuffled/ckpt_step003000.pt \\
      --baseline-ckpt concept_lm/artifacts/runs/arm_a_baseline/ckpt_step003000.pt \\
      --corpus path/to/babylm.txt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.environ.get("SELFLEARNAI_ROOT", os.path.expanduser("~/SelfLearnAI")))

from concept_lm.config import ConceptMambaConfig
from concept_lm.data.concept_pairs import (
    load_all_concepts_for_eval,
    load_all_concepts_for_training,
)
from concept_lm.data.text_corpus import lm_validation_batch
from concept_lm.data.tokenizer import load_bpe
from concept_lm.eval.cka import cka_two_models
from concept_lm.eval.direction_probe import direction_probe_auc
from concept_lm.eval.operator_eval import operator_fidelity_per_concept
from concept_lm.model.concept_mamba import ConceptMamba
from concept_lm.scripts._common import pick_device, setup_tokenizer_and_corpus
from concept_lm.train.operator_loader import load_frozen_operators
from concept_lm.train.trainer import cross_entropy_lm


def load_model_from_ckpt(path: str, device: torch.device) -> tuple[ConceptMamba, ConceptMambaConfig]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg_dict = ckpt["cfg"]
    cfg = ConceptMambaConfig(**cfg_dict)
    model = ConceptMamba(
        d_model=cfg.d_model,
        n_layer=cfg.n_layer,
        vocab_size=cfg.vocab_size,
        ssm_layer=cfg.ssm_layer,
        operator_dim=cfg.operator_dim,
        bridge_kind=cfg.bridge_kind,
        tie_embeddings=cfg.tie_embeddings,
        rms_norm=cfg.rms_norm,
        residual_in_fp32=cfg.residual_in_fp32,
        fused_add_norm=cfg.fused_add_norm,
        device=device,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="repeat for multiple checkpoints")
    ap.add_argument("--baseline-ckpt", type=str, default=None, help="anchor for CKA")
    ap.add_argument("--corpus", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="concept_lm/artifacts/runs/eval_summary.json")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"[04_eval_all] device={device}  ckpts={args.ckpt}")

    # Use the FIRST ckpt to read shared config (cfg.tokenizer_path, corpus, etc.).
    _model_first, cfg = load_model_from_ckpt(args.ckpt[0], device)
    if args.corpus is not None:
        cfg.corpus_path = args.corpus

    tok, token_stream, _eos, pad_id = setup_tokenizer_and_corpus(cfg)
    train_batches = load_all_concepts_for_training(
        cfg.concepts, cfg.selflearnai_root, tok, cfg.max_subwords_per_word, pad_id
    )
    held_out_batches = load_all_concepts_for_eval(
        cfg.concepts, cfg.selflearnai_root, tok, cfg.max_subwords_per_word, pad_id
    )
    operators = load_frozen_operators(
        operators_dir=str(ROOT / cfg.operators_dir),
        concept_ids=cfg.concepts,
        operator_dim=cfg.operator_dim,
        device=device,
    )

    baseline_model = None
    if args.baseline_ckpt is not None:
        baseline_model, _ = load_model_from_ckpt(args.baseline_ckpt, device)
        baseline_model.eval()

    # Held-out validation batch — fixed seed, same across all checkpoints for comparability.
    val_x, val_y = lm_validation_batch(token_stream, cfg.seq_len, batch_size=8, seed=12345)
    val_x = val_x.to(device); val_y = val_y.to(device)

    summary: dict = {"checkpoints": []}
    for ckpt_path in args.ckpt:
        print(f"\n[04_eval_all] === {ckpt_path} ===")
        model, _ = load_model_from_ckpt(ckpt_path, device)
        model.eval()

        # Val perplexity.
        with torch.no_grad():
            logits, _ = model.forward_lm(val_x)
            val_loss = cross_entropy_lm(logits, val_y, pad_id=pad_id)
            val_loss = float(val_loss.detach())
        val_ppl = math.exp(val_loss)

        # Operator fidelity (uses TRUE concept↔operator binding even on Arm C —
        # we want to know whether the ARM-C-trained model has the right structure
        # for the TRUE concepts, regardless of how it was trained).
        fidelity = operator_fidelity_per_concept(
            model=model, operators=operators, held_out_batches=held_out_batches, device=device,
        )
        # Direction probe AUC.
        probe = direction_probe_auc(
            model=model, train_batches=train_batches, held_out_batches=held_out_batches, device=device,
        )

        # CKA vs baseline.
        cka_info = None
        if baseline_model is not None:
            cka_info = cka_two_models(
                model_a=baseline_model, model_b=model, input_ids=val_x, device=device,
            )

        entry = {
            "ckpt": ckpt_path,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "operator_fidelity": fidelity,
            "direction_probe_auc": probe,
            "cka_vs_baseline": cka_info,
        }
        summary["checkpoints"].append(entry)
        print(json.dumps(entry, indent=2))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[04_eval_all] wrote {out_path}")


if __name__ == "__main__":
    main()
