#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/miniconda3/envs/surgclear/bin:$PATH"
export PYTHONPATH="$PWD/.runtime/sft:$PWD/.runtime/training" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
case "${1:-}" in
  run|resume|probe|interface) ;;
  *) export CUDA_VISIBLE_DEVICES="" ;;
esac
exec "$HOME/miniconda3/envs/surgclear/bin/python" -u -m phase128.v1 "$@"
