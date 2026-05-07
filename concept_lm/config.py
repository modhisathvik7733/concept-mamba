"""Centralized hyperparameters for the MVP.

A single dataclass that the training scripts and YAML loader both consume.
Defaults match the MVP plan; the YAML at configs/mvp.yaml can override any field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ConceptMambaConfig:
    # ---- Model ----
    d_model: int = 512
    n_layer: int = 8
    vocab_size: int = 8192
    ssm_layer: str = "Mamba2"
    tie_embeddings: bool = True
    rms_norm: bool = True
    residual_in_fp32: bool = True
    fused_add_norm: bool = True

    # ---- Operator space (raw GTE-768; no Stage-1 adapter dependency) ----
    operator_dim: int = 768
    gte_model_name: str = "thenlper/gte-base"

    # ---- Bridge ----
    bridge_kind: str = "linear"  # "linear" (single Linear) or "mlp" (fallback)

    # ---- Concepts ----
    concepts: List[str] = field(
        default_factory=lambda: [
            "plurality",
            "past_tense",
            "comparative",
            "opposite",
            "agentive",
            "superlative",
        ]
    )
    operators_dir: str = "concept_lm/artifacts/operators"

    # ---- Data ----
    corpus_path: str = "concept_lm/artifacts/corpus.txt"
    tokenizer_path: str = "concept_lm/artifacts/tokenizer.json"
    seq_len: int = 1024
    selflearnai_root: str = "~/SelfLearnAI"

    # ---- Concept pair filtering ----
    max_subwords_per_word: int = 2  # drop pairs whose src or tgt tokenizes to >2 BPE pieces

    # ---- Training ----
    arm: str = "baseline"           # "baseline" | "concept" | "shuffled"
    seed: int = 0
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 200
    total_steps: int = 3000
    grad_clip: float = 1.0
    aux_concept_batch: int = 64     # pairs per concept per aux step
    aux_lambda_max: float = 0.1
    aux_warmup_steps: int = 500     # λ stays 0 until this step
    aux_ramp_steps: int = 1000      # then linear ramp to aux_lambda_max
    eval_every: int = 500
    log_every: int = 50
    ckpt_every: int = 500

    # ---- Operator training (for 01_reproduce_operators.py) ----
    op_train_epochs: int = 1500
    op_train_lr: float = 1e-3

    # ---- Output ----
    run_dir: str = "concept_lm/artifacts/runs/default"

    # ---- Smoke-test overrides (set by --smoke flag) ----
    smoke: bool = False
