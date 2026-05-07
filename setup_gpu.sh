#!/usr/bin/env bash
# One-shot bootstrap for a fresh CUDA GPU box (RunPod / Vast.ai / Lambda / etc.).
# Run this from inside the cloned concept-mamba repo:
#   bash setup_gpu.sh
#
# Assumes: Ubuntu 22.04, CUDA >= 12.1, Python 3.10+, pip, git already present.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "[setup] repo root: $REPO_ROOT"

# ---------- 1. System deps (skip if already installed) ----------
if ! command -v git >/dev/null; then
  echo "[setup] installing git/build-essential ..."
  apt-get update -qq && apt-get install -y -qq git build-essential ninja-build
fi

# ---------- 2. Python deps ----------
echo "[setup] upgrading pip ..."
python -m pip install --upgrade pip wheel setuptools

echo "[setup] installing PyTorch (CUDA 12.1 wheels) ..."
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

echo "[setup] installing project requirements ..."
pip install -r "$REPO_ROOT/requirements.txt"

# Mamba-SSM and causal-conv1d build CUDA kernels — verify they imported.
python -c "import mamba_ssm, causal_conv1d, triton; print('[setup] mamba/causal-conv1d/triton OK')"

# ---------- 3. SelfLearnAI (provides ConceptOperator + FrozenGTE) ----------
SELFLEARNAI_ROOT="${SELFLEARNAI_ROOT:-$HOME/SelfLearnAI}"
if [ ! -d "$SELFLEARNAI_ROOT" ]; then
  echo "[setup] cloning SelfLearnAI -> $SELFLEARNAI_ROOT ..."
  git clone https://github.com/modhisathvik7733/SelfLearnAI "$SELFLEARNAI_ROOT"
fi
pip install -e "$SELFLEARNAI_ROOT"
python -c "from selflearnai.concepts.operator import ConceptOperator; from selflearnai.foundations.gte import FrozenGTE; print('[setup] SelfLearnAI OK')"

# ---------- 4. Sanity: GPU visible ----------
python - <<'PY'
import torch
print(f"[setup] torch={torch.__version__}  cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup] device={torch.cuda.get_device_name(0)}  mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
PY

# ---------- 5. Make $SELFLEARNAI_ROOT persist for future shells ----------
if ! grep -q "SELFLEARNAI_ROOT" "$HOME/.bashrc" 2>/dev/null; then
  echo "export SELFLEARNAI_ROOT=$SELFLEARNAI_ROOT" >> "$HOME/.bashrc"
fi
export SELFLEARNAI_ROOT

echo ""
echo "================================================================"
echo "[setup] DONE. Next steps:"
echo "  1. Place your textbook corpus at: concept_lm/artifacts/corpus.txt"
echo "  2. bash run_all.sh        # runs operators + 3 arms + eval"
echo "================================================================"
