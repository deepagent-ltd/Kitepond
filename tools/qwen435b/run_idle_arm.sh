#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run one comparison arm on the idle TP1 experiment host.
set -euo pipefail
export TZ=UTC
control=$(realpath "${1:?baseline control directory}")
arm=${2:?pack, pack-rounded, or stock}
case "$arm" in
    pack|pack-rounded) pool_bytes=1342177280; packed=true ;;
    stock) pool_bytes=8589934592; packed=false ;;
    *) exit 2 ;;
esac
root="$control/kitepond-qwen435b-tp1"
here=$(cd "$(dirname "$0")" && pwd)
# A resumed run must use the mounts from this control directory.
run_id=$(printf '%s' "$control" | sha256sum | cut -c1-16)
label="$run_id-$arm-1m"
name="deepagent-kitepond-qwen4-$label"
image=vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
stamp=$(date -u +%Y%m%dT%H%M%SZ)
running() { [[ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" == true ]]; }

gpu_available() {
    local ids owners own_pids procs pid
    ids=$(docker ps -q) || return 1
    if [[ -n "$ids" ]]; then
        owners=$(docker inspect -f '{{.Name}} {{json .HostConfig.DeviceRequests}}' $ids |
            awk -v own="/$name" '$1 != own && $2 != "null" && $2 != "[]" {print $1}') || return 1
        [[ -z "$owners" ]] || return 1
    fi
    procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    own_pids=
    if running; then
        own_pids=$(docker top "$name" -eo pid | awk 'NR > 1 {print $1}') || return 1
    fi
    for pid in $procs; do
        [[ "$pid" =~ ^[0-9]+$ ]] && grep -qx "$pid" <<< "$own_pids" || return 1
    done
}

if docker inspect "$name" >/dev/null 2>&1; then
    [[ "$(docker inspect -f '{{index .Config.Labels "kitepond.qwen4.goal"}}' "$name")" == "$label" ]]
fi
if ! gpu_available; then
    echo "GPU assigned; no launch ($arm)"
    exit 42
fi
out=$(mktemp -d "$root/$arm-run-$stamp.XXXXXX")
echo "$out"
sampler_pid=
task_pid=
owned=false
boot_since=
cleanup() {
    status=$?
    trap - EXIT
    if [[ -n "$task_pid" ]]; then kill "$task_pid" 2>/dev/null || true; fi
    if [[ -n "$sampler_pid" ]]; then kill "$sampler_pid" 2>/dev/null || true; fi
    if [[ "$owned" == true ]]; then
        state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}' "$name" 2>/dev/null || true)
        printf '%s\n' "$state" > "$out/container-state.txt"
        docker logs --since "${boot_since:-0}" "$name" > "$out/server.log" 2>&1 || true
        if running; then docker stop -t 5 "$name" || status=1; fi
        if [[ "$status" != 0 && ( -z "$state" || "$state" == "exited 137 false" || "$state" == "exited 143 false" ) ]]; then
            status=43
        fi
    fi
    if [[ "$status" == 0 ]]; then
        printf '%s\n' "$out" > "$out/complete"
        cp "$out/complete" "$root/$arm-complete.tmp"
        mv "$root/$arm-complete.tmp" "$root/$arm-complete"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 43' TERM INT

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader --loop-ms=250 > "$out/device.csv" &
sampler_pid=$!
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/before-start-mib.txt"
if ! running; then
    if docker inspect "$name" >/dev/null 2>&1; then
        gpu_available || exit 42
        docker start "$name"
    else
        cache="$root/experiment-cache/$arm"
        if [[ "$arm" == pack-rounded ]]; then cache="$root/experiment-cache/pack"; fi
        mkdir -p "$cache"
        env_path=/overlay
        cmd=(-m vllm.entrypoints.cli.main serve /model)
        entrypoint=/usr/bin/python3
        launcher=()
        flags=(
            --dtype bfloat16 --quantization modelopt_mixed --kv-cache-dtype nvfp4
            --attention-config.indexer_kv_dtype fp8 --enable-prefix-caching
            --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
        )
        mounts=()
        if [[ "$packed" == true ]]; then
            packed_source="$root/src"
            if [[ -L "$root/pack-source" ]]; then packed_source=$(realpath "$root/pack-source"); fi
            if [[ "$arm" == pack-rounded ]]; then packed_source="$root/versions/staging-rounded/src"; fi
            env_path=/kitepond/src:/overlay
            cmd=(-c 'from kitepond.ops.cli import main; raise SystemExit(main())' serve /model --enable)
            flags=()
            mounts=(-v "$packed_source:/kitepond/src:ro")
            compat="$(dirname "$packed_source")/compat/vllm/v035"
            if [[ -d "$compat" ]]; then
                mounts+=(-v "$compat:/kitepond/compat/vllm/v035:ro")
            fi
        fi
        if nsys=$(command -v nsys); then
            nsys_root=$(dirname "$(dirname "$(readlink -f "$nsys")")")
            trace_dir="$root/experiment-traces/$arm"
            mkdir -p "$trace_dir"
            entrypoint=/nsys/bin/nsys
            mounts+=(-v "$nsys_root:/nsys:ro" -v "$trace_dir:/trace")
            launcher=(
                profile --sample=none --cpuctxsw=none --trace=cuda,nvtx
                --capture-range=cudaProfilerApi --capture-range-end=repeat:1:sync
                --cuda-graph-trace=graph --force-overwrite=true --output=/trace/cuda-graph
                /usr/bin/python3
            )
            flags+=(--profiler-config '{"profiler":"cuda"}')
        fi
        gpu_available || exit 42
        docker run -d --name "$name" --label "kitepond.qwen4.goal=$label" \
            --gpus device=0 --ipc=host -p 127.0.0.1::8000 \
            -v "$control/official:/overlay:ro" \
            -v "$cache:/root/.cache" -v "$control/cache/long-context:/bench:ro" \
            -v "$HOME/models/Qwen4-35B-A3B-NVFP4:/model:ro" "${mounts[@]}" \
            -e "PYTHONPATH=$env_path" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
            -e VLLM_LOG_STATS_INTERVAL=2 -e VLLM_DEBUG_WORKSPACE=1 -e VLLM_USE_RUST_FRONTEND=0 \
            --entrypoint "$entrypoint" "$image" "${launcher[@]}" "${cmd[@]}" "${flags[@]}" \
            --trust-remote-code --host 0.0.0.0 --port 8000 \
            --served-model-name Qwen4-35B-A3B-NVFP4 \
            --tensor-parallel-size 1 --max-model-len 1048576 --max-num-seqs 16 \
            --max-num-batched-tokens 8192 --kv-cache-memory-bytes "$pool_bytes" \
            --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_prefill_cudagraph_capture_tokens":8192,"max_decode_cudagraph_capture_requests":16}' \
            --disable-flashinfer-autotune --cudagraph-metrics
    fi
fi
owned=true
base="http://$(docker port "$name" 8000/tcp)"
boot_since=$(docker inspect -f '{{.State.StartedAt}}' "$name")
docker inspect -f '{{json .Config.Cmd}}' "$name" | python3 -c '
import json, sys
args = json.load(sys.stdin)
print(int(args[args.index("--kv-cache-memory-bytes") + 1]))
' > "$out/pool-bytes.txt"
if [[ "$packed" == true ]]; then
    # Resumed comparisons may still use a snapshot with a single bundled patch.
    docker exec "$name" /usr/bin/python3 -B -c '
from hashlib import sha256
from kitepond.models.qwen435b import runtime
if hasattr(runtime, "PATCH_FILE"):
    paths = (runtime.PATCH_FILE,)
else:
    from kitepond.integrations.vllm.v035 import runtime_patches
    paths = (layer.path for layer in runtime_patches(runtime.HISPARSE_NVFP4))
for path in paths:
    print(f"{sha256(path.read_bytes()).hexdigest()}  {path}")
' > "$out/kitepond-patch.sha256"
fi

for ((attempt=0; attempt<180; attempt++)); do
    running || exit 1
    gpu_available || exit 43
    if curl -fsS -m 2 "$base/health" >/dev/null 2>&1; then break; fi
    sleep 5
done
curl -fsS -m 2 "$base/health" >/dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/ready-mib.txt"

guarded() {
    local status=0
    "$@" &
    task_pid=$!
    while kill -0 "$task_pid" 2>/dev/null; do
        running || return 1
        gpu_available || return 43
        sleep 3
    done
    wait "$task_pid" || status=$?
    task_pid=
    return "$status"
}

smoke() {
    local phase=$1 since
    shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/$phase-idle-mib.txt"
    since=$(date -u +%FT%T.%NZ)
    guarded python3 "$here/smoke.py" --url "$base" --metric-settle-seconds 12 \
        --tokens "$control/cache/long-context/token-pool.json" "$@" > "$out/$phase.json" || return "$?"
    docker logs --since "$since" "$name" > "$out/$phase.log" 2>&1
}

smoke prefill-8192 --prompt-tokens 8192 --output-tokens 1
smoke long-1m --cache-salt "$stamp"
smoke warm-1m --cache-salt "$stamp"

capture_replays() {
    local trace_dir trace_file status=0 started
    trace_dir=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/trace"}}{{.Source}}{{end}}{{end}}' "$name") || return "$?"
    [[ -d "$trace_dir" ]] || return 1
    started=$(date +%s)
    guarded curl -fsS -m 60 -X POST "$base/start_profile" || return "$?"
    smoke profile-prefill --prompt-tokens 8192 --output-tokens 1 --metric-settle-seconds 0 &&
        smoke profile-decode --cache-salt "$stamp" --metric-settle-seconds 0 || status=$?
    if [[ "$status" == 43 ]]; then return 43; fi
    guarded curl -fsS -m 60 -X POST "$base/stop_profile" || return "$?"
    if [[ "$status" != 0 ]]; then return "$status"; fi
    for trace_file in "$trace_dir"/cuda-graph{.1,}.nsys-rep; do
        if [[ -s "$trace_file" && "$(stat -c %Y "$trace_file")" -ge "$started" ]]; then
            cp "$trace_file" "$out/cuda-graph.nsys-rep"
            return "$?"
        fi
    done
    return 1
}

if [[ "$(docker inspect -f '{{.Path}}' "$name")" == /nsys/bin/nsys ]]; then
    profile_status=0
    capture_replays > "$out/nsight.log" 2>&1 || profile_status=$?
    if [[ "$profile_status" == 43 ]]; then exit 43; fi
    printf '%s\n' "$profile_status" > "$out/nsight-exit-status.txt"
fi

bench=/bench/check_retrieval.py
if ! docker exec "$name" test -r "$bench"; then
    bench=/root/.cache/long-context/check_retrieval.py
fi
guarded docker exec -e QWEN4_BENCH_URL=http://127.0.0.1:8000 "$name" \
    python3 "$bench" --length 1048480 --workers 1 \
    --cache-salt "$stamp-retrieval" > "$out/retrieval-1m.jsonl"

if [[ "$arm" == pack-rounded ]]; then
    # Native HiSparse publishes counters every 2,000 forwards. Even full
    # MTP3 acceptance needs more steps than that for this decode.
    smoke host-recall --prompt-tokens 1039872 --output-tokens 8704
fi
