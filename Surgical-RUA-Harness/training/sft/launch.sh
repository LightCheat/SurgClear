#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
name="${1:-baseline_01}"
if (( $# )); then shift; fi
[[ "$name" =~ ^[A-Za-z0-9_]+$ ]] || exit 2
unit="surgical-rua-${name}"
py="${RUA_PYTHON:-$HOME/miniconda3/envs/surgclear/bin/python}"
if [[ ! -x "$py" ]]; then py=$(command -v python); fi
root="$PWD/outputs/training/$name"
mkdir -p "$root"
if ! flock -n outputs/training/gpu.lock true; then echo "已有本地训练任务。"; exit 2; fi
if [[ -e "$root/done.json" ]]; then echo "该实验已经完成。";exit 2;fi
systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
  -p "StandardOutput=append:$root/supervisor.log" -p "StandardError=append:$root/supervisor.log" \
  -p "KillMode=mixed" -p "TimeoutStopSec=1800" \
  --setenv="RUA_SESSION=$unit" --setenv="PYTHONPATH=$PWD/.runtime/sft" \
  --setenv="OMP_NUM_THREADS=4" --setenv="OPENBLAS_NUM_THREADS=1" --setenv="MKL_NUM_THREADS=1" \
  --setenv="HF_HUB_OFFLINE=1" --setenv="HF_HUB_DISABLE_TELEMETRY=1" --setenv="PYTHONDONTWRITEBYTECODE=1" \
  --setenv="PYTORCH_ALLOC_CONF=expandable_segments:True" --setenv="MUJOCO_GL=egl" \
  "$py" -u -m training.sft.v0_control "$name" "$@"
systemctl --user show "$unit" -p MainPID -p ActiveState
echo "$root"
