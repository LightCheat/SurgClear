#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONUTF8=1
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_SYSTEM_CERTS=true UV_HTTP_TIMEOUT=180
mkdir -p local asset

uv_bin="${UV_BIN:-$PWD/local/tools/bin/uv}"
if [[ ! -x "$uv_bin" ]]; then
    if command -v uv >/dev/null; then
        uv_bin=$(command -v uv)
    else
        if ! /usr/bin/python3 -m pip --version >/dev/null 2>&1; then
            echo "请先安装 uv 或执行 sudo apt install python3-pip" >&2
            exit 1
        fi
        uv_bin="$PWD/local/tools/bin/uv"
        /usr/bin/python3 -m pip install --disable-pip-version-check --target "$PWD/local/tools" 'uv==0.13.15'
    fi
fi
if [[ ! -x .venv/bin/python ]]; then
    "$uv_bin" venv --managed-python --python 3.12 --seed .venv
fi
python_bin="$PWD/.venv/bin/python"
"$uv_bin" pip install --python "$python_bin" -r requirements.txt 'pytest>=8,<10'
"$uv_bin" pip check --python "$python_bin"
"$python_bin" -c 'import sys, flask, cv2, skimage, pipeline
print("Python", sys.version.split()[0])
print("Blender", pipeline.BLENDER or "未找到，请将 BLENDER_EXE 指向 Blender 可执行文件")'
cp requirements.txt .venv/installed-requirements.txt
