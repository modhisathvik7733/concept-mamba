#!/usr/bin/env bash
# End-to-end MVP pipeline. Assumes:
#   - setup_gpu.sh already ran successfully
#   - concept_lm/artifacts/corpus.txt exists (your textbook corpus)
#   - $SELFLEARNAI_ROOT is set (default: ~/SelfLearnAI)
#
# Stages (timings are RTX 4090 estimates):
#   1. Reproduce 6 frozen operators from SelfLearnAI pairs   (~5 min CPU/GPU)
#   2. Smoke runs of all 3 arms (20 steps each)              (~5 min)
#   3. Arm A — vanilla baseline                              (~3 hr)
#   4. Arm B — concept-regularized                           (~3 hr)
#   5. Arm C — shuffled-binding control                      (~3 hr)
#   6. Eval all checkpoints + write summary JSON             (~10 min)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

CORPUS="concept_lm/artifacts/corpus.txt"
HF_DATASET="${HF_DATASET:-tinystories}"     # tinystories | tiny_textbooks | cosmopedia | simple_wiki
HF_MAX_TOKENS="${HF_MAX_TOKENS:-200000000}" # 200M tokens default

if [ ! -f "$CORPUS" ]; then
  echo "[run_all] no $CORPUS -> downloading $HF_DATASET (~5-15 min)"
  python -m concept_lm.scripts.00_prepare_corpus --dataset "$HF_DATASET" --max-tokens "$HF_MAX_TOKENS"
fi
echo "[run_all] corpus: $CORPUS  ($(wc -l < "$CORPUS") lines, $(du -h "$CORPUS" | cut -f1))"

RUNS=concept_lm/artifacts/runs
mkdir -p "$RUNS"

# ---------- 1. Operators ----------
echo "============================================================"
echo "[run_all] STAGE 1/6 — reproducing 6 frozen operators"
echo "============================================================"
python -m concept_lm.scripts.01_reproduce_operators \
    --concepts plurality past_tense comparative opposite agentive superlative \
    --epochs 1500

# ---------- 2. Smoke (catch breakage before committing GPU hours) ----------
echo "============================================================"
echo "[run_all] STAGE 2/6 — smoke (20-step) runs of all 3 arms"
echo "============================================================"
python -m concept_lm.scripts.02_train_baseline       --smoke --run-dir "$RUNS/smoke_a"
python -m concept_lm.scripts.03_train_concept        --smoke --run-dir "$RUNS/smoke_b"
python -m concept_lm.scripts.03b_train_shuffled      --smoke --run-dir "$RUNS/smoke_c"

# ---------- 3. Arm A — baseline ----------
echo "============================================================"
echo "[run_all] STAGE 3/6 — Arm A (vanilla LM, 3000 steps)"
echo "============================================================"
python -m concept_lm.scripts.02_train_baseline \
    --run-dir "$RUNS/arm_a_baseline"

# ---------- 4. Arm B — concept-regularized ----------
echo "============================================================"
echo "[run_all] STAGE 4/6 — Arm B (true operator binding, 3000 steps)"
echo "============================================================"
python -m concept_lm.scripts.03_train_concept \
    --run-dir "$RUNS/arm_b_concept"

# ---------- 5. Arm C — shuffled control ----------
echo "============================================================"
echo "[run_all] STAGE 5/6 — Arm C (shuffled-binding control, 3000 steps)"
echo "============================================================"
python -m concept_lm.scripts.03b_train_shuffled \
    --run-dir "$RUNS/arm_c_shuffled"

# ---------- 6. Eval ----------
echo "============================================================"
echo "[run_all] STAGE 6/6 — eval all 3 checkpoints"
echo "============================================================"
python -m concept_lm.scripts.04_eval_all \
    --ckpt "$RUNS/arm_a_baseline/ckpt_step003000.pt" \
    --ckpt "$RUNS/arm_b_concept/ckpt_step003000.pt" \
    --ckpt "$RUNS/arm_c_shuffled/ckpt_step003000.pt" \
    --baseline-ckpt "$RUNS/arm_a_baseline/ckpt_step003000.pt" \
    --out "$RUNS/eval_summary.json"

echo ""
echo "============================================================"
echo "[run_all] PIPELINE COMPLETE."
echo "  Eval summary: $RUNS/eval_summary.json"
echo "  Decision rule (per the MVP plan):"
echo "    - Arm B beats A AND C on fidelity (+0.2) + AUC (+0.15) -> hypothesis confirmed"
echo "    - Arm B beats A but ties C                              -> regularization helps generally"
echo "    - Arm B == A                                            -> hypothesis rejected"
echo "============================================================"
