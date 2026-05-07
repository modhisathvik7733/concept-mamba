# concept-mamba

**Hypothesis:** A small Mamba-2 trained with frozen-operator auxiliary loss
will learn compositional concept structure from far fewer examples than vanilla
next-token training requires.

This is a 1-week, ~15 GPU-hour MVP that tests whether the frozen concept-operator
algebra from [SelfLearnAI](https://github.com/modhisathvik7733/SelfLearnAI) can
be induced inside an autoregressive Mamba-2's hidden states.

## Three experimental arms

| Arm | What it does | Tests |
|---|---|---|
| **A — Baseline** | Vanilla Mamba-2, LM loss only | Anchor for everything |
| **B — Concept-regularized** | Same model + frozen operators, TRUE concept↔pair binding | The hypothesis |
| **C — Shuffled control** | Identical to B, but operator↔concept binding is deterministically shuffled | Isolates whether *correct* operator structure matters vs. whether *any* aux loss helps |

Arm B must beat **both** Arm A and Arm C for the operator-semantics claim to hold.

## Architecture

- Mamba-2: `d_model=512, n_layer=8, vocab_size=8192` (~12M params)
- Bridge: single `nn.Linear(512, 768)` projecting pooled hidden states into raw GTE-768 operator space
- Aux loss per concept `c`:
  ```
  L_c = MSE(op_c(z_src), z_tgt) + (1 - cos(op_c(z_src), z_tgt))
  ```
- λ schedule: 0 for first 500 steps, linear ramp to 0.1 by step 1500
- Operators are **frozen**; gradients flow into Mamba backbone + bridge + lm_head

## Requirements

- One CUDA GPU with ≥ 12 GB VRAM (RTX 4090 24 GB recommended)
- Ubuntu 22.04, CUDA 12.1+, Python 3.10+
- A plain-text English corpus at `concept_lm/artifacts/corpus.txt` — auto-downloaded from Hugging Face (TinyStories) if not present

## End-to-end on a fresh GPU box

```bash
git clone https://github.com/modhisathvik7733/concept-mamba
cd concept-mamba
bash setup_gpu.sh                     # installs torch, mamba-ssm, SelfLearnAI
bash run_all.sh                       # auto-downloads TinyStories, then runs everything

# Override the corpus source if you want:
#   HF_DATASET=tiny_textbooks bash run_all.sh
#   HF_DATASET=cosmopedia HF_MAX_TOKENS=100000000 bash run_all.sh
```

Eval summary lands at `concept_lm/artifacts/runs/eval_summary.json`.

## Layout

```
concept_lm/
  config.py               ConceptMambaConfig dataclass
  data/                   text corpus stream, BPE tokenizer, concept-pair loader
  model/                  bridge, span-pool, ConceptMamba wrapper
  losses/                 aux-loss + λ schedule
  train/                  trainer, operator-loader, derangement shuffle
  eval/                   operator fidelity, direction probe, CKA, COGS probe
  scripts/
    01_reproduce_operators.py   trains 6 frozen operators in GTE-768 space
    02_train_baseline.py        Arm A
    03_train_concept.py         Arm B
    03b_train_shuffled.py       Arm C
    04_eval_all.py              full eval battery
  configs/mvp.yaml         all hyperparameters
```

## Decision rule (after eval)

- **Strong success** — Arm B beats A and C on fidelity by ≥0.2 AND probe AUC by ≥0.15, ppl within 10% of A → scale up
- **Weak signal** — B beats A but ties C → aux helps geometry generally, operator structure isn't the lever
- **Null** — B ≈ A on fidelity/probe → hypothesis rejected at this scale
- **Catastrophic interference** — B ppl > 1.2 × A → geometry incompatible with autoregressive training
