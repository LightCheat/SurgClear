#!/usr/bin/env bash
# Project-local CUDA build. No sudo or changes to other simulation projects.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime/build/include
build="$PWD/.runtime/build"
cuda_pip="$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"]+"/nvidia/cu13")')"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-$cuda_pip}"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib:$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDAToolkit_ROOT/lib:$CUDAToolkit_ROOT/lib64:${LIBRARY_PATH:-}"
export CPATH="$build/include:${CPATH:-}"
if ! command -v nvcc >/dev/null; then
    echo '需要 CUDA 的 nvcc。可将 CUDAToolkit_ROOT 设为本机 Toolkit 路径。' >&2
    exit 1
fi
download_archive(){
    local path="$1" url="$2" expected="$3"
    if [[ ! -f "$path" ]]; then
        curl -fsSL --retry 3 "$url" -o "$path.part"
        mv "$path.part" "$path"
    fi
    echo "$expected  $path" | sha256sum -c -
}
download_archive "$build/llama.tar.gz" https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/v1.1.1 fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b
if [[ ! -d "$build/llama.cpp-1.1.1" ]]; then
    tar -C "$build" -xzf "$build/llama.tar.gz"
fi
if [[ ! -f "$CUDAToolkit_ROOT/include/nvml.h" && ! -f "$build/include/nvml.h" ]]; then
    download_archive "$build/nvml.tar.xz" https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvml_dev/linux-x86_64/cuda_nvml_dev-linux-x86_64-13.0.39-archive.tar.xz 6c67a9f52a707938a114de85437eacef5a59c33e27f6a895deb8df2ea4bfbd58
    tar -xJOf "$build/nvml.tar.xz" --wildcards '*/include/nvml.h' >"$build/include/nvml.h"
fi
cmake -S "$build/llama.cpp-1.1.1" -B "$build/cuda" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-86}" \
    -DCMAKE_CUDA_COMPILER="$CUDAToolkit_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDAToolkit_ROOT" \
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=ON
cmake --build "$build/cuda" --target llama-server -j "${JOBS:-6}"
python -B rua_agent/download_qwen.py
