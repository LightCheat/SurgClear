#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d="$PWD/outputs/offline/v0_02"
py="$HOME/miniconda3/envs/surgclear/bin/python"
mkdir -p "$d"
if [[ -e "$d/${1:-repro}_done.json" ]];then echo "评估已完成。";exit 0;fi
if [[ -e "$d/STOP" ]];then echo "检测到 STOP，移开该文件后可续跑。";exit 1;fi
command=(training.offline.run "$@")
if [[ "${1:-}" == probes ]];then command=(training.offline.probes);fi
systemd-run --user --unit=surgical-rua-offline-v0 --collect --working-directory="$PWD" \
  -p "StandardOutput=append:$d/run.log" -p "StandardError=append:$d/run.log" -p "TimeoutStopSec=120" \
  --setenv="PYTHONPATH=$PWD/.runtime/sft" --setenv=PYTHONDONTWRITEBYTECODE=1 \
  --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=HF_HUB_DISABLE_TELEMETRY=1 --setenv=MUJOCO_GL=egl \
  "$py" -u -m "${command[@]}"
