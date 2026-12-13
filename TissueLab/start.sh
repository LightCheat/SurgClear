#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
# ROS and Conda may export paths for a different Python version.
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONUTF8=1
export no_proxy="127.0.0.1,localhost,${no_proxy:-${NO_PROXY:-}}"
export NO_PROXY="$no_proxy"
if [[ ! -x .venv/bin/python ]] || ! cmp -s requirements.txt .venv/installed-requirements.txt; then
    ./setup.sh
fi
exec "$PWD/.venv/bin/python" -u server.py "$@"
