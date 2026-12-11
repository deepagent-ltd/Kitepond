#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
control=$(realpath "${1:?baseline control directory}")
here=$(cd "$(dirname "$0")" && pwd)
root="$control/kitepond-qwen435b-tp1"
candidate=${2:-pack}
case "$candidate" in
    pack) report="$root/comparison.json" ;;
    pack-rounded) report="$root/comparison-rounded.json" ;;
    *) exit 2 ;;
esac
exec 9>"$root/pack-monitor.lock"
flock -n 9 || exit 0
trap 'exit 0' TERM INT
previous=
while [[ ! -e "$root/pack-monitor.stop" ]]; do
    arm=$candidate
    if [[ -s "$root/$candidate-complete" ]]; then arm=stock; fi
    if [[ -s "$root/$candidate-complete" && -s "$root/stock-complete" ]]; then
        python3 "$here/compare_runs.py" --require-token-match "$(cat "$root/stock-complete")" \
            "$(cat "$root/$candidate-complete")" > "$report"
        printf '%s Comparison saved to %s\n' "$(date -u +%FT%TZ)" "$report"
        exit 0
    fi
    status=0
    bash "$here/run_idle_arm.sh" "$control" "$arm" > "$root/pack-monitor-last.log" 2>&1 || status=$?
    case "$status" in
        0)
            printf '%s Completed %s\n' "$(date -u +%FT%TZ)" "$arm"
            cat "$root/pack-monitor-last.log"
            ;;
        42)
            if [[ "$previous" != 42 ]]; then
                printf '%s GPU assigned; waiting for %s\n' "$(date -u +%FT%TZ)" "$arm"
            fi
            sleep 60
            ;;
        43)
            printf '%s Experiment stopped; backing off (%s)\n' "$(date -u +%FT%TZ)" "$arm"
            cat "$root/pack-monitor-last.log"
            sleep 60
            [[ -e "$root/pack-monitor.stop" ]] || sleep 60
            ;;
        *)
            printf '%s Experiment requires diagnosis (%s, status %d)\n' "$(date -u +%FT%TZ)" "$arm" "$status"
            cat "$root/pack-monitor-last.log"
            exit "$status"
            ;;
    esac
    previous=$status
done
