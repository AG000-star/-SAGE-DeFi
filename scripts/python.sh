#!/usr/bin/env bash
set -euo pipefail
SAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SAGE_ROOT"
export HF_HOME="$SAGE_ROOT/models/.hf"
export XDG_CACHE_HOME="$SAGE_ROOT/.cache"
export MPLCONFIGDIR="$SAGE_ROOT/.cache/matplotlib"
export CUDA_CACHE_PATH="$SAGE_ROOT/.cache/cuda"
export TORCH_HOME="$SAGE_ROOT/.cache/torch"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$SAGE_ROOT"
exec "$SAGE_ROOT/.venv/bin/python" "$@"
