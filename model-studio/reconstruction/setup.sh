#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_HTTP_TIMEOUT=240 UV_SYSTEM_CERTS=true
if [[ ! -x .venv/bin/uv ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install uv
fi
.venv/bin/uv venv --python 3.11 --allow-existing .runtime
.venv/bin/uv pip install --python .runtime/bin/python -r requirements.txt
mkdir -p weights
hash=afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c
if ! echo "$hash  weights/depth.onnx" | sha256sum -c --status; then
  curl -fL --retry 3 https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx -o weights/download.onnx
  echo "$hash  weights/download.onnx" | sha256sum -c
  mv weights/download.onnx weights/depth.onnx
fi
.runtime/bin/python -c "import bpy, onnxruntime; print('Blender', bpy.app.version_string)"

# Conversion is isolated from Blender. Runtime inference only needs ONNX Runtime.
tools_hash=831e22e3930e3f7c3c08e5e9c2c86f0c047ad0fdf0e4426da531e16cc75c3814
if ! echo "$tools_hash  weights/tools.onnx" | sha256sum -c --status; then
  tmp="$(mktemp -d "$PWD/.test-tools-XXXXXXXX")"
  source_url=https://huggingface.co/MONAI/endoscopic_tool_segmentation/resolve/f0416a27d59516d9c1b6bec5181c9c33002c84fa
  curl -fL --retry 3 "$source_url/models/model.pt" -o "$tmp/model.pt"
  .venv/bin/uv run --no-project --isolated --python .runtime/bin/python \
    --index https://download.pytorch.org/whl/cpu \
    --with 'torch==2.11.0+cpu' --with 'monai==1.5.1' --with 'onnx==1.18.0' \
    export_tools.py "$tmp/model.pt" "$tmp/tools.onnx"
  echo "$tools_hash  $tmp/tools.onnx" | sha256sum -c
  mv "$tmp/tools.onnx" weights/tools.onnx
  unlink "$tmp/model.pt"
  rmdir "$tmp"
fi
.runtime/bin/python -c "import onnxruntime; onnxruntime.InferenceSession('weights/tools.onnx', providers=['CPUExecutionProvider'])"
