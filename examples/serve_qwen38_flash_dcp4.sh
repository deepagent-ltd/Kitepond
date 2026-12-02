#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
  printf 'Usage: %s MODEL_DIR [VLLM_OPTIONS...]\n' "$0" >&2
  exit 2
fi
model=$1
shift

export KITEPOND_QSA_INDEX_OWNER=1
export KITEPOND_QWEN_QSA_INDEX_POOL_PERCENT=24

exec kitepond serve "$model" --enable \
  --host 127.0.0.1 --port 8000 --served-model-name qwen3.8-flash-next \
  --language-model-only --dtype bfloat16 --quantization fp8 \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --decode-context-parallel-size 4 --distributed-executor-backend mp \
  --dcp-comm-backend ag_rs --cp-kv-cache-interleave-size 1 \
  --gpu-memory-utilization 0.90 --no-enable-extensible-kv-cache \
  --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --block-size 64 --mamba-block-size 64 --enable-prefix-caching --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"device_buffer_size":3328}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":8}},{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":34359738368,"blocks_per_chunk":1,"offload_prompt_only":true}}]}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --engram-config '{"cpu_offload":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32]}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-prompt-tokens-details \
  "$@"
