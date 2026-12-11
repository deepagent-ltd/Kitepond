#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# == 0 )); then
  printf 'Usage: %s MODEL_DIR [VLLM_OPTIONS...]\n' "$0" >&2
  exit 2
fi
model=$1
shift

exec kitepond serve "$model" --enable \
  --host 127.0.0.1 --port 8000 --served-model-name Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code --tensor-parallel-size 1 --data-parallel-size 1 \
  --decode-context-parallel-size 1 --gpu-memory-utilization 0.85 \
  --max-model-len 1048576 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "$@"
