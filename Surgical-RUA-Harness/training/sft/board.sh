#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
name="${1:-baseline_01}"
[[ "$name" =~ ^[A-Za-z0-9_]+$ ]] || exit 2
base="$PWD/outputs/training/$name"
[[ -d "$base" ]] || exit 1
exec tensorboard --host 127.0.0.1 --port "${2:-6006}" --logdir_spec "smoke:$base/sft_smoke/tensorboard,v0:$base/sft_v0/tensorboard" --load_fast=false
