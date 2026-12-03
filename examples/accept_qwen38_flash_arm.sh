#!/usr/bin/env bash
# Run fixed acceptance requests against an already-running Qwen service.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 RUN_DIR [BASE_URL] [SERVED_MODEL]" >&2
  exit 2
fi

RUN_DIR=$1
BASE_URL=${2:-http://127.0.0.1:18230}
MODEL=${3:-qwen3.8-flash-next}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOOLS="$ROOT/tools/qwen38"
PYTHON=${QWEN_ACCEPT_PYTHON:-python3}
CASES=${CASES:-accuracy page-boundary smoke prefill decode apc}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-900}

if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  echo "missing initialized run manifest: $RUN_DIR/manifest.json" >&2
  exit 2
fi
if ! command -v "$PYTHON" >/dev/null; then
  echo "set QWEN_ACCEPT_PYTHON to the pinned replay Python with httpx 0.28.1" >&2
  exit 2
fi
: "${QWEN_REPLAY_VENDOR:?set QWEN_REPLAY_VENDOR to a compatible replay vendor directory}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

for case_name in $CASES; do
  case "$case_name" in
    accuracy|page-boundary|smoke|prefill|decode|apc)
      if [[ -e "$RUN_DIR/$case_name" ]]; then
        echo "refusing to replace or repeat existing case: $case_name" >&2
        exit 2
      fi
      "$PYTHON" -B "$TOOLS/acceptance.py" bench \
        --shape "$case_name" --execute --base-url "$BASE_URL" --model "$MODEL" \
        --replay-vendor "$QWEN_REPLAY_VENDOR" \
        --output "$RUN_DIR/$case_name" --timeout-seconds "$TIMEOUT_SECONDS"
      ;;
    agent)
      if [[ -e "$RUN_DIR/agent" ]]; then
        echo "refusing to replace or repeat existing case: agent" >&2
        exit 2
      fi
      "$PYTHON" -B "$TOOLS/acceptance.py" agent \
        --execute --base-url "$BASE_URL" --model "$MODEL" \
        --replay-vendor "$QWEN_REPLAY_VENDOR" \
        --dataset "${QWEN_REPLAY_DATASET:?required for agent}" \
        --cohort "${QWEN_REPLAY_COHORT:?required for agent}" \
        --protocol "${QWEN_REPLAY_PROTOCOL:?required for agent}" \
        --output "$RUN_DIR/agent" --timeout-seconds "$TIMEOUT_SECONDS"
      ;;
    pressure)
      if [[ -e "$RUN_DIR/pressure" ]]; then
        echo "refusing to replace or repeat existing case: pressure" >&2
        exit 2
      fi
      if [[ -z "${QWEN_PRESSURE_PLAN:-}" || ! -f "${QWEN_PRESSURE_PLAN:-}" ]]; then
        echo "pressure requires QWEN_PRESSURE_PLAN pointing to an observed executable pressure-plan" >&2
        exit 2
      fi
      "$PYTHON" -B "$TOOLS/acceptance.py" pressure-run \
        --plan "$QWEN_PRESSURE_PLAN" --execute --base-url "$BASE_URL" --model "$MODEL" \
        --replay-vendor "$QWEN_REPLAY_VENDOR" \
        --output "$RUN_DIR/pressure" --timeout-seconds "$TIMEOUT_SECONDS"
      ;;
    *)
      echo "unsupported case '$case_name'; collect remains metrics-only and soak needs a separate workload plan" >&2
      exit 2
      ;;
  esac
done

printf '%s\n' "Requests complete. Main thread must drain/stop, fill the release check, then seal:"
printf '  %q -B %q seal --run-dir %q --release RELEASE_CHECK.json --require-complete\n' \
  "$PYTHON" "$TOOLS/run_manifest.py" "$RUN_DIR"
