"""Reproduce 6 frozen ConceptOperator checkpoints in raw GTE-768 space.

This script does NOT use SelfLearnAI's Stage2Trainer (which depends on a
Stage-1 adapter checkpoint we don't have). Instead it replicates the same
loss recipe directly:

  L = MSE(forward(z_src), z_tgt) + MSE(inverse(z_tgt), z_src)

where z_src/z_tgt are frozen GTE-base 768-dim embeddings of the source and
target words (same encode path as scripts/few_shot_demo.py minus the adapter).

Inputs:  pairs from $SELFLEARNAI_ROOT/data/{concept}/text_pairs_train.tsv
Outputs: concept_lm/artifacts/operators/{concept}.pt
         (state_dict of forward operator only — inverse is not used downstream)

Usage:
  python -m concept_lm.scripts.01_reproduce_operators \\
      --concepts plurality past_tense comparative opposite agentive superlative \\
      --epochs 1500 --device cpu

Smoke:
  python -m concept_lm.scripts.01_reproduce_operators --concepts plurality --epochs 50 --smoke
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Allow running as a module from the Mamba-experimental root.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SELFLEARNAI_ROOT = os.environ.get("SELFLEARNAI_ROOT", os.path.expanduser("~/SelfLearnAI"))
sys.path.insert(0, SELFLEARNAI_ROOT)

from selflearnai.concepts.operator import ConceptOperator, InverseConceptOperator
from selflearnai.foundations.gte import FrozenGTE

from concept_lm.data.concept_pairs import CONCEPT_DIR_MAP, read_tsv_pairs


def encode_words(gte: FrozenGTE, words, device):
    z = gte.encode(words)            # (N, 768)
    return z.to(device)


def train_one_concept(
    concept_id: str,
    train_pairs,
    held_out_pairs,
    gte: FrozenGTE,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    if not train_pairs:
        raise RuntimeError(f"No training pairs for concept '{concept_id}'.")

    # Pre-encode embeddings ONCE (frozen GTE).
    with torch.no_grad():
        z_src = encode_words(gte, [s for s, _ in train_pairs], device)
        z_tgt = encode_words(gte, [t for _, t in train_pairs], device)

    fwd = ConceptOperator(dim=768).to(device)
    inv = InverseConceptOperator(dim=768).to(device)
    opt = torch.optim.AdamW(list(fwd.parameters()) + list(inv.parameters()), lr=lr)

    fwd.train(); inv.train()
    last_loss = None
    for epoch in range(epochs):
        opt.zero_grad()
        l_fwd = F.mse_loss(fwd(z_src), z_tgt)
        l_inv = F.mse_loss(inv(z_tgt), z_src)
        loss = l_fwd + l_inv
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())

    # Eval on held-out pairs (cosine fidelity).
    fwd.eval(); inv.eval()
    eval_metrics = {}
    if held_out_pairs:
        with torch.no_grad():
            z_h_src = encode_words(gte, [s for s, _ in held_out_pairs], device)
            z_h_tgt = encode_words(gte, [t for _, t in held_out_pairs], device)
            z_pred = fwd(z_h_src)
            cos = F.cosine_similarity(z_pred, z_h_tgt, dim=-1).mean()
            mse = F.mse_loss(z_pred, z_h_tgt)
            eval_metrics = {
                "held_out_cos": float(cos),
                "held_out_mse": float(mse),
                "n_held_out": len(held_out_pairs),
            }
    return {
        "fwd_state_dict": fwd.state_dict(),
        "inv_state_dict": inv.state_dict(),
        "train_loss_final": last_loss,
        "n_train": len(train_pairs),
        **eval_metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", nargs="+", default=list(CONCEPT_DIR_MAP.keys()))
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--device", type=str,
        default="mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu"),
    )
    ap.add_argument("--out-dir", type=str, default="concept_lm/artifacts/operators")
    ap.add_argument("--selflearnai-root", type=str, default=SELFLEARNAI_ROOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = min(args.epochs, 50)

    device = torch.device(args.device)
    print(f"[01_reproduce_operators] device={device} epochs={args.epochs}")

    print("[01_reproduce_operators] loading FrozenGTE thenlper/gte-base ...")
    gte = FrozenGTE("thenlper/gte-base", device=str(device))

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for cid in args.concepts:
        sub = CONCEPT_DIR_MAP.get(cid)
        if sub is None:
            print(f"  [WARN] unknown concept '{cid}', skipping")
            continue
        base = Path(args.selflearnai_root) / sub
        train = read_tsv_pairs(base / "text_pairs_train.tsv")
        held = read_tsv_pairs(base / "text_pairs_held_out.tsv")
        print(f"  [{cid}] train={len(train)} held_out={len(held)} (from {base})")
        if not train:
            print(f"    skipping: no training pairs found")
            continue

        result = train_one_concept(
            concept_id=cid,
            train_pairs=train,
            held_out_pairs=held,
            gte=gte,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
        out_path = out_dir / f"{cid}.pt"
        torch.save(
            {
                "concept_id": cid,
                "operator_dim": 768,
                "fwd_state_dict": result["fwd_state_dict"],
                "inv_state_dict": result["inv_state_dict"],
                "train_loss_final": result["train_loss_final"],
                "held_out_cos": result.get("held_out_cos"),
                "held_out_mse": result.get("held_out_mse"),
                "n_train": result["n_train"],
                "n_held_out": result.get("n_held_out", 0),
            },
            out_path,
        )
        summary[cid] = {
            "path": str(out_path),
            "train_loss": result["train_loss_final"],
            "held_out_cos": result.get("held_out_cos"),
            "n_train": result["n_train"],
            "n_held_out": result.get("n_held_out", 0),
        }
        cos_str = f"{result.get('held_out_cos'):.3f}" if result.get('held_out_cos') is not None else "n/a"
        print(
            f"    saved {out_path.name}  "
            f"train_loss={result['train_loss_final']:.4f}  "
            f"held_out_cos={cos_str}"
        )

    print("\n[01_reproduce_operators] DONE")
    for cid, s in summary.items():
        cos_str = f"{s['held_out_cos']:.3f}" if s['held_out_cos'] is not None else "n/a"
        print(f"  {cid:<14}  cos={cos_str}  N_train={s['n_train']}  N_held={s['n_held_out']}")


if __name__ == "__main__":
    main()
