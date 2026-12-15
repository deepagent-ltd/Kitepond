#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize and verify matching stock and packed Qwen4 runs."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import subprocess

CONTEXT_TOKENS = 1 << 20
GRAPH_ROW = re.compile(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|")
EXECUTION_RANGE = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")


def graph_launch_counts(database):
    query = """
        SELECT coalesce(n.text, ns.value), count(*)
        FROM NVTX_EVENTS n
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
          ON r.globalTid = n.globalTid AND r.start >= n.start AND r.start < n.end
        JOIN StringIds api ON api.id = r.nameId
        LEFT JOIN StringIds ns ON ns.id = n.textId
        WHERE api.value LIKE '%GraphLaunch%' AND r.returnValue = 0
          AND coalesce(n.text, ns.value) LIKE 'execute_context_%'
        GROUP BY 1
    """
    by_range = {}
    prefill = decode = 0
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for text, count in connection.execute(query):
            match = EXECUTION_RANGE.fullmatch(text)
            if match is None:
                continue
            by_range[text] = count
            contexts, prefill_tokens, generations, decode_tokens = map(int, match.groups())
            if contexts == 1 and prefill_tokens >= 4096 and generations == 0:
                prefill += count
            if contexts == 0 and generations == 1 and decode_tokens == 4:
                decode += count
    return {
        "prefill_graph_launches": prefill,
        "decode_graph_launches": decode,
        "graph_launches_by_nvtx_range": by_range,
    }


def nsight_replays(run):
    trace = run / "cuda-graph.nsys-rep"
    if not trace.is_file():
        status = run / "nsight-exit-status.txt"
        return {"capture_exit_status": int(status.read_text())} if status.is_file() else None
    database = trace.with_suffix(".sqlite")
    if not database.is_file():
        result = subprocess.run(
            ["nsys", "export", "--type=sqlite", "--force-overwrite=true",
             f"--output={database}", str(trace)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode:
            return {"export_exit_status": result.returncode, "export_output": result.stderr[-1500:]}
    return graph_launch_counts(database)


def graph_rows(log):
    return [
        (int(unpadded), int(padded), mode, int(count))
        for unpadded, padded, mode, count in GRAPH_ROW.findall(log)
    ]


def graph_replays(prefill_log, long_log):
    prefill = [
        row for row in graph_rows(prefill_log)
        if row[0] == 8192 and row[2] == "PIECEWISE"
    ]
    long_rows = graph_rows(long_log)
    # The tail of a long prefill can use a 4096-token graph with fewer input rows.
    long_prefill = [
        row for row in long_rows
        if row[0] > 4 and row[1] >= 4096 and row[2] in ("FULL", "PIECEWISE")
    ]
    long_decode = [row for row in long_rows if row[0] <= 4 and row[2] == "FULL"]
    return prefill, long_prefill, long_decode


def summarize(run, *, packed):
    server = (run / "server.log").read_text()
    cold = json.loads((run / "long-1m.json").read_text())
    warm = json.loads((run / "warm-1m.json").read_text())
    prefill = json.loads((run / "prefill-8192.json").read_text())
    graph = (run / "long-1m.log").read_text()
    prefill_log = run / "prefill-8192.log"
    prefill_8192_replays, prefill_replays, decode_replays = graph_replays(
        prefill_log.read_text() if prefill_log.is_file() else "", graph
    )
    retrieval = [
        json.loads(line)
        for line in (run / "retrieval-1m.jsonl").read_text().splitlines()
        if line.lstrip().startswith("{")
    ]
    with (run / "device.csv").open() as stream:
        samples = [
            (
                datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc).timestamp(),
                int(memory.split()[0]),
            )
            for stamp, memory, _ in csv.reader(stream)
        ]
    ready_mib = int((run / "ready-mib.txt").read_text())
    before_start_mib = int((run / "before-start-mib.txt").read_text())
    warm_idle_mib = int((run / "long-1m-idle-mib.txt").read_text())
    pool_bytes = int((run / "pool-bytes.txt").read_text())
    request_samples = [
        memory for stamp, memory in samples
        if cold["started_at_unix"] <= stamp <= cold["finished_at_unix"]
    ]
    prefill_peak_mib = max(
        (memory for stamp, memory in samples
         if cold["started_at_unix"] <= stamp <= cold["started_at_unix"] + cold["ttft_seconds"]),
        default=None,
    )
    request_peak_mib = max(request_samples, default=None)
    cold_metrics = cold["metric_deltas"]
    recall_path = run / "host-recall.json"
    recall = json.loads(recall_path.read_text()) if recall_path.is_file() else None
    recall_metrics = cold_metrics
    if recall is not None:
        recall_metrics = recall["metric_deltas"]
    capacity = re.search(
        r"(GPU(?: \+ host)?) KV cache size: ([\d,]+) tokens, "
        r"Maximum concurrency for 1,048,576 tokens per request: ([\d.]+)x",
        server,
    )
    weights = re.search(r"Model loading took ([\d.]+) GiB", server)
    graphs = re.search(r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB", server)
    workspace = re.findall(r"Workspace locked. Current sizes: (\[[\d., ]*\])", server)
    completed_capture_modes = sorted(set(re.findall(
        r"Capturing CUDA graphs \((FULL|PIECEWISE)\):\s*100%", server
    )))
    errors = []
    if not all(r["prompt_tokens"] + r["output_tokens"] == CONTEXT_TOKENS for r in (cold, warm)):
        errors.append("Incorrect 1M request length")
    if prefill["prompt_tokens"] != 8192 or prefill["output_tokens"] != 1:
        errors.append("Missing the 8192-token prefill probe")
    if "FULL_AND_PIECEWISE" not in graph or completed_capture_modes != ["FULL", "PIECEWISE"]:
        errors.append("Missing completed FULL and PIECEWISE graph capture")
    if not prefill_8192_replays:
        errors.append("Missing PIECEWISE replay for the 8192-token prefill probe")
    if not prefill_replays or not decode_replays:
        errors.append("Missing prefill or decode replay in the 1M runtime metrics")
    if (
        [r["depth_pct"] for r in retrieval] != [5, 50, 95]
        or not all(r["prompt_tokens"] == 1048480 for r in retrieval)
    ):
        errors.append("Missing matched long-context retrieval cases")
    if cold_metrics.get("prefix_hits") != 0 or warm["metric_deltas"].get("prefix_hits", 0) <= 0:
        errors.append("Missing cold and warm APC evidence")
    if any(r["metric_deltas"].get("preemptions") != 0 for r in (cold, warm)):
        errors.append("Engine preemption counter missing or positive")
    if packed and (
        recall_metrics.get("h2d_bytes", 0) <= 0 or (cold["host_pool_fraction_peak"] or 0) <= 0
    ):
        errors.append("Missing HiSparse host occupancy or host-to-device KV transfer")
    if recall is not None and (
        recall["prompt_tokens"] + recall["output_tokens"] != CONTEXT_TOKENS
        or recall_metrics.get("preemptions") != 0
    ):
        errors.append("Host recall probe did not complete 1M tokens without preemption")
    if not all((request_samples, capacity, weights, graphs, prefill_peak_mib)):
        errors.append("Missing GPU sampling or engine memory/capacity logs")
    try:
        nsight = nsight_replays(run)
    except (OSError, sqlite3.Error) as exc:
        nsight = {"error": str(exc)}
    return {
        "run": str(run),
        "errors": errors,
        "configured_gpu_kv_pool_bytes": pool_bytes,
        "reported_capacity_tokens": int(capacity[2].replace(",", "")) if capacity else None,
        "reported_capacity_kind": capacity[1] if capacity else None,
        "reported_1m_capacity_requests": float(capacity[3]) if capacity else None,
        "weights_gib": float(weights[1]) if weights else None,
        "global_graph_gib": float(graphs[1]) if graphs else None,
        "workspace_manager_locked_mib": json.loads(workspace[-1]) if workspace else None,
        "gpu_before_start_mib": before_start_mib,
        "gpu_ready_mib": ready_mib,
        "gpu_warmed_idle_mib": warm_idle_mib,
        "gpu_1m_prefill_peak_mib": prefill_peak_mib,
        "gpu_1m_request_peak_mib": request_peak_mib,
        "gpu_1m_prefill_delta_over_warmed_idle_mib": (
            prefill_peak_mib - warm_idle_mib if prefill_peak_mib is not None else None
        ),
        "gpu_1m_request_delta_over_warmed_idle_mib": (
            request_peak_mib - warm_idle_mib if request_peak_mib is not None else None
        ),
        "captured_graph_modes": completed_capture_modes,
        "prefill_8192_graph_rows": prefill_8192_replays,
        "long_prefill_graph_rows": prefill_replays,
        "long_decode_graph_rows": decode_replays,
        "nsight_graph_replay": nsight,
        "prefill_8192_ttft_seconds": prefill["ttft_seconds"],
        "long_prefill_tps_including_ttft_overhead": cold["prompt_tokens"] / cold["ttft_seconds"],
        "long_decode_tps": (cold["output_tokens"] - 1) / cold["decode_seconds"],
        "cold_1m": cold,
        "warm_1m": warm,
        "host_recall_1m_metrics": recall_metrics if packed else None,
        "retrieval_1m_correct_count": sum(bool(r["retrieved_code"]) for r in retrieval),
        "retrieval_1m": retrieval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument(
        "--require-token-match", action="store_true",
        help="Require identical prompt and output tokens for the cold and warm 1M requests.",
    )
    args = parser.parse_args()
    stock = summarize(args.stock, packed=False)
    packed = summarize(args.packed, packed=True)
    stock_hits = {r["depth_pct"] for r in stock["retrieval_1m"] if r["retrieved_code"]}
    packed_hits = {r["depth_pct"] for r in packed["retrieval_1m"] if r["retrieved_code"]}
    missed_baseline_hits = sorted(stock_hits - packed_hits)
    if missed_baseline_hits:
        packed["errors"].append(f"Retrieval regression at depths {missed_baseline_hits}")
    prompt_matches = {}
    output_matches = {}
    for case in ("cold_1m", "warm_1m"):
        stock_hash = stock[case].get("prompt_token_ids_sha256")
        packed_hash = packed[case].get("prompt_token_ids_sha256")
        prompt_matches[case] = stock_hash == packed_hash if stock_hash and packed_hash else None
        output_matches[case] = stock[case]["output_token_ids"] == packed[case]["output_token_ids"]
        if prompt_matches[case] is False:
            packed["errors"].append(f"{case} prompt token IDs differ")
        if args.require_token_match:
            if prompt_matches[case] is None:
                packed["errors"].append(f"{case} is missing prompt token hashes")
            if not output_matches[case]:
                packed["errors"].append(f"{case} output token IDs differ")
    stock_ids = stock["cold_1m"]["output_token_ids"]
    packed_ids = packed["cold_1m"]["output_token_ids"]
    shared = next(
        (i for i, (a, b) in enumerate(zip(stock_ids, packed_ids)) if a != b),
        min(len(stock_ids), len(packed_ids)),
    )
    print(json.dumps({
        "stock": stock,
        "packed": packed,
        "cold_prompts_match": prompt_matches["cold_1m"],
        "warm_prompts_match": prompt_matches["warm_1m"],
        "cold_outputs_match": output_matches["cold_1m"],
        "warm_outputs_match": output_matches["warm_1m"],
        "cold_matching_output_prefix_tokens": shared,
        "retrieval_regression_depths_pct": missed_baseline_hits,
    }, indent=2))
    return int(bool(stock["errors"] or packed["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
