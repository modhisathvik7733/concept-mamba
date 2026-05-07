"""Download a public Hugging Face dataset and write it as plain text.

Default = TinyStories (~470 M tokens, simple vocabulary, ideal for a 12 M
Mamba learning morphological concepts). Microsoft Research validated this
dataset for small-LM experiments at our exact scale.

Usage:
  python -m concept_lm.scripts.00_prepare_corpus
  python -m concept_lm.scripts.00_prepare_corpus --dataset tiny_textbooks
  python -m concept_lm.scripts.00_prepare_corpus --dataset cosmopedia --max-tokens 50_000_000
  python -m concept_lm.scripts.00_prepare_corpus --dataset tinystories --max-tokens 100_000_000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATASETS = {
    "tinystories": {
        "hf_name": "roneneldan/TinyStories",
        "config": None,
        "split": "train",
        "text_field": "text",
        "trust_remote_code": False,
    },
    "tiny_textbooks": {
        "hf_name": "nampdn-ai/tiny-textbooks",
        "config": None,
        "split": "train",
        "text_field": "textbook",
        "trust_remote_code": False,
    },
    "cosmopedia": {
        # 25B-token synthetic-textbook corpus. Use --max-tokens to subset.
        "hf_name": "HuggingFaceTB/cosmopedia",
        "config": "auto_math_text",
        "split": "train",
        "text_field": "text",
        "trust_remote_code": False,
    },
    "simple_wiki": {
        "hf_name": "wikipedia",
        "config": "20220301.simple",
        "split": "train",
        "text_field": "text",
        "trust_remote_code": True,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tinystories", choices=list(DATASETS.keys()))
    ap.add_argument("--out", default="concept_lm/artifacts/corpus.txt")
    ap.add_argument("--max-tokens", type=int, default=200_000_000,
                    help="Stop writing once this many whitespace-tokens have been collected. "
                         "Default 200M is comfortable for a 12M Mamba @ 3000 steps.")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[corpus] dataset={args.dataset}  hf={spec['hf_name']}  -> {out_path}")
    print(f"[corpus] streaming (no full download to disk) until ~{args.max_tokens:,} tokens")

    from datasets import load_dataset
    ds = load_dataset(
        spec["hf_name"],
        spec["config"],
        split=spec["split"],
        streaming=True,
        trust_remote_code=spec["trust_remote_code"],
    )

    field = spec["text_field"]
    n_tokens = 0
    n_lines = 0
    with open(out_path, "w") as f:
        for row in ds:
            text = row.get(field, "").strip()
            if not text:
                continue
            text = text.replace("\n\n", "\n")
            f.write(text + "\n")
            n_tokens += text.count(" ") + 1
            n_lines += 1
            if n_lines % 50_000 == 0:
                print(f"[corpus]   {n_lines:,} lines  ~{n_tokens/1e6:.1f}M tokens")
            if n_tokens >= args.max_tokens:
                break

    size_mb = out_path.stat().st_size / 1e6
    print(f"[corpus] DONE: {n_lines:,} lines  ~{n_tokens/1e6:.1f}M tokens  {size_mb:.1f} MB")
    print(f"[corpus] wrote {out_path}")


if __name__ == "__main__":
    main()
