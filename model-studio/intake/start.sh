#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if ! command -v node >/dev/null && [ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node" ]; then
  export PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin:$PATH"
fi
if [ ! -f node_modules/three/build/three.module.js ]; then
  npm ci
fi
node node_modules/typescript/bin/tsc -p vendor/siwc/packages/local
export NODE_USE_ENV_PROXY="${NODE_USE_ENV_PROXY:-1}"
exec node server.js
