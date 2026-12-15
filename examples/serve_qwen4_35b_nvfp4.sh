#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 MODEL_DIR {tp1|tp4|prefill|decode} [--host-pool-gib N] [VLLM_OPTIONS...]
  tp1, tp4          Standalone server on port 8000.
  prefill, decode   One TP4/DCP4 Mooncake engine on port 8100 or 8200.
                    Install mooncake-transfer-engine-cuda13==0.3.14.
                    Use separate GPU sets and a P/D router.
  --host-pool-gib   Host KV per engine in GiB (default 16, 100 for 16 full 1M requests).
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# < 2 )); then
    usage >&2
    exit 2
fi
model=$1
profile=$2
shift 2

tp=4
port=8000
role=
case "$profile" in
    tp1) tp=1 ;;
    tp4) ;;
    prefill) role=kv_producer; port=8100 ;;
    decode) role=kv_consumer; port=8200 ;;
    *) usage >&2; exit 2 ;;
esac

pool=16
if [[ ${1:-} == --host-pool-gib ]]; then
    pool=${2:-}
    if [[ ! "$pool" =~ ^[1-9][0-9]*(\.[0-9]+)?$ ]]; then
        printf 'Expected a positive host pool size in GiB\n' >&2
        exit 2
    fi
    shift 2
fi

printf -v transfer '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":%s}}' "$pool"
if [[ -n "$role" ]]; then
    # Long prefills can outlast the default Mooncake pull timeout.
    export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=${VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:-1500}
    export MC_FORCE_TCP=1
    transfer=$(cat <<EOF
{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_load_failure_policy":"fail",
 "kv_connector_extra_config":{"connectors":[
   {"kv_connector":"MooncakeConnector","kv_role":"$role","kv_connector_extra_config":{"mooncake_protocol":"tcp"}},
   $transfer]}}
EOF
)
    set -- --enable-request-id-headers "$@"
fi

exec kitepond serve "$model" --enable \
    --host 127.0.0.1 --port "$port" --served-model-name Qwen4-35B-A3B-NVFP4 \
    --trust-remote-code --tensor-parallel-size "$tp" --data-parallel-size 1 \
    --decode-context-parallel-size "$tp" --dcp-comm-backend ag_rs \
    --gpu-memory-utilization 0.90 --max-model-len 1048576 \
    --max-num-seqs 16 --max-num-batched-tokens 8192 --kv-transfer-config "$transfer" \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
    "$@"
