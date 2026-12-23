#!/usr/bin/env bash
# Resume only missing stages. A stopped or failed stage always blocks subsequent jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
d="$PWD/outputs/offline/v0_02"
mkdir -p "$d"
if [[ "$#" -eq 0 ]]; then
  exec systemd-run --user --unit=surgical-rua-offline-sequence --collect --working-directory="$PWD" \
    -p "StandardOutput=append:$d/sequence.log" -p "StandardError=append:$d/sequence.log" \
    "$PWD/training/offline/sequence.sh" worker
fi
for stage in repro full vision probes; do
    [[ ! -f "$d/STOP" ]] || exit 0
    marker="$d/$stage"_done.json
    if [[ ! -f "$marker" ]];then
        if ! systemctl --user is-active --quiet surgical-rua-offline-v0;then
            ./training/offline/launch.sh "$stage"
        fi
        while systemctl --user is-active --quiet surgical-rua-offline-v0;do
            date --iso-8601=seconds
            nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu --format=csv,noheader || true
            sleep 60
        done
        [[ ! -e "$d/STOP" ]] || exit 0
        [[ -s "$marker" ]] || { echo "Stage incomplete: $stage";exit 1; }
    fi
done
echo "Inference complete"
