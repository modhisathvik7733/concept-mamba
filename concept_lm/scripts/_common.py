"""Shared setup for the three training scripts."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SELFLEARNAI_ROOT = os.environ.get("SELFLEARNAI_ROOT", os.path.expanduser("~/SelfLearnAI"))
sys.path.insert(0, SELFLEARNAI_ROOT)

from concept_lm.config import ConceptMambaConfig
from concept_lm.data.text_corpus import encode_corpus, lm_batches
from concept_lm.data.tokenizer import load_bpe, train_bpe, vocab_size
from concept_lm.data.concept_pairs import load_all_concepts_for_training
from concept_lm.model.concept_mamba import ConceptMamba


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", type=str, default="concept_lm/configs/mvp.yaml")
    ap.add_argument("--corpus", type=str, default=None, help="Override corpus path.")
    ap.add_argument("--steps", type=int, default=None, help="Override total_steps.")
    ap.add_argument("--batch", type=int, default=None, help="Override batch_size.")
    ap.add_argument("--seq", type=int, default=None, help="Override seq_len.")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--smoke", action="store_true")


def load_config(path: str) -> ConceptMambaConfig:
    cfg = ConceptMambaConfig()
    p = Path(path)
    if p.exists():
        with open(p) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg


def apply_cli_overrides(cfg: ConceptMambaConfig, args) -> ConceptMambaConfig:
    if args.steps is not None:
        cfg.total_steps = args.steps
    if args.batch is not None:
        cfg.batch_size = args.batch
    if args.seq is not None:
        cfg.seq_len = args.seq
    if args.run_dir is not None:
        cfg.run_dir = args.run_dir
    if args.corpus is not None:
        cfg.corpus_path = args.corpus
    if args.smoke:
        cfg.smoke = True
        cfg.total_steps = min(cfg.total_steps, 20)
        cfg.batch_size = min(cfg.batch_size, 4)
        cfg.seq_len = min(cfg.seq_len, 64)
        cfg.eval_every = max(10, cfg.total_steps // 2)
        cfg.log_every = 5
        cfg.aux_warmup_steps = min(cfg.aux_warmup_steps, 5)
        cfg.aux_ramp_steps = min(cfg.aux_ramp_steps, 5)
    return cfg


def pick_device(arg_device: str | None) -> torch.device:
    if arg_device:
        return torch.device(arg_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_tokenizer_and_corpus(cfg: ConceptMambaConfig):
    """Load or train BPE; encode the corpus to a single LongTensor."""
    tok_path = ROOT / cfg.tokenizer_path
    corpus_path = ROOT / cfg.corpus_path

    if not tok_path.exists():
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"No corpus at {corpus_path}. Provide --corpus pointing at a plain-text file."
            )
        print(f"[setup] training BPE on {corpus_path} ...")
        train_bpe([str(corpus_path)], cfg.vocab_size, str(tok_path))
    tok = load_bpe(str(tok_path))
    actual_vocab = vocab_size(tok)
    if actual_vocab != cfg.vocab_size:
        print(f"[setup] tokenizer vocab={actual_vocab} (cfg.vocab_size={cfg.vocab_size}); using actual")
        cfg.vocab_size = actual_vocab

    print(f"[setup] encoding corpus -> tokens (this may take a moment)")
    eos_id = tok.token_to_id("<eos>") or 0
    pad_id = tok.token_to_id("<pad>") or 0
    token_stream = encode_corpus(str(corpus_path), tok, eos_id=eos_id)
    print(f"[setup] corpus encoded: {token_stream.numel():,} tokens, vocab={actual_vocab}")
    return tok, token_stream, eos_id, pad_id


def build_model(cfg: ConceptMambaConfig, device: torch.device) -> ConceptMamba:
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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[setup] ConceptMamba: {n_params/1e6:.1f}M params  d_model={cfg.d_model}  n_layer={cfg.n_layer}")
    return model


def make_lm_iterator(token_stream, cfg: ConceptMambaConfig, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return lm_batches(token_stream, cfg.seq_len, cfg.batch_size, g)


def load_pair_batches(cfg: ConceptMambaConfig, tok, pad_id: int):
    return load_all_concepts_for_training(
        concept_ids=cfg.concepts,
        selflearnai_root=cfg.selflearnai_root,
        tok=tok,
        max_subwords=cfg.max_subwords_per_word,
        pad_id=pad_id,
    )
