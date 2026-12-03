#!/usr/bin/env python3
"""Reduce Qwen acceptance request and metric evidence without inventing samples."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean


def finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def distribution(values, *, scale=1.0) -> dict:
    data = sorted(float(value) * scale for value in values if finite(value) and value >= 0)
    if not data:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}

    def percentile(fraction):
        position = (len(data) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(data) - 1)
        return data[lower] + (data[upper] - data[lower]) * (position - lower)

    return {
        "count": len(data),
        "mean": mean(data),
        "p50": percentile(0.5),
        "p90": percentile(0.9),
        "p99": percentile(0.99),
        "max": data[-1],
    }


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def series_map(sample: dict) -> dict:
    result = {}
    for row in sample.get("series", []):
        labels = tuple(sorted((row.get("labels") or {}).items()))
        result[(row["name"], labels)] = row["value"]
    return result


def aggregate(sample: dict, name: str, *, source: str | None = None):
    values = [
        value
        for (metric, labels), value in series_map(sample).items()
        if metric == name and (source is None or dict(labels).get("source") == source)
    ]
    return sum(values) if values else None


def counter_delta(before: dict, after: dict, name: str, *, source: str | None = None) -> dict:
    old, new = series_map(before), series_map(after)
    keys = {
        key
        for key in old.keys() | new.keys()
        if key[0] == name and (source is None or dict(key[1]).get("source") == source)
    }
    if not keys:
        return {"status": "missing", "before": None, "after": None, "delta": None}
    rows = []
    valid = True
    for key in sorted(keys):
        a, b = old.get(key), new.get(key)
        status = "observed"
        if a is None or b is None:
            status, valid = "series_missing", False
        elif not finite(a) or not finite(b) or a < 0 or b < a:
            status, valid = "invalid_or_reset", False
        rows.append({
            "labels": dict(key[1]),
            "status": status,
            "before": a,
            "after": b,
            "delta": b - a if status == "observed" else None,
        })
    return {
        "status": "observed" if valid else "incomplete",
        "before": sum(old[key] for key in keys) if valid else None,
        "after": sum(new[key] for key in keys) if valid else None,
        "delta": sum(new[key] - old[key] for key in keys) if valid else None,
        "series": rows,
    }


METRICS = {
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "preemptions": "vllm:num_preemptions_total",
    "apc_queries_tokens": "vllm:prefix_cache_queries_total",
    "apc_hits_tokens": "vllm:prefix_cache_hits_total",
    "external_apc_queries_tokens": "vllm:external_prefix_cache_queries_total",
    "external_apc_hits_tokens": "vllm:external_prefix_cache_hits_total",
    "prefill_execution_seconds": "vllm:request_prefill_time_seconds_sum",
    "decode_execution_seconds": "vllm:request_decode_time_seconds_sum",
    "mtp_drafts": "vllm:spec_decode_num_drafts_total",
    "mtp_draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "mtp_accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")


def process_identity(before: dict, after: dict) -> dict:
    def readings(sample):
        return sorted(
            (labels, value)
            for (name, labels), value in series_map(sample).items()
            if name == "process_start_time_seconds"
        )
    old, new = readings(before), readings(after)
    if not old or not new:
        status = "missing"
    elif old == new:
        status = "same"
    else:
        status = "changed"
    return {
        "status": status,
        "before": [{"labels": dict(labels), "value": value} for labels, value in old],
        "after": [{"labels": dict(labels), "value": value} for labels, value in new],
    }


def metric_deltas(before: dict | None, after: dict | None) -> dict:
    if before is None or after is None:
        return {"status": "missing_boundary", "counters": {}, "process_identity": {"status": "missing"}}
    identity = process_identity(before, after)
    counters = {
        key: counter_delta(before, after, name)
        for key, name in METRICS.items()
    }
    counters.update({
        f"prompt_{source}": counter_delta(
            before, after, "vllm:prompt_tokens_by_source_total", source=source
        )
        for source in SOURCES
    })
    dynamic = sorted({
        key[0]
        for sample in (before, after)
        for key in series_map(sample)
        if (
            "hisparse" in key[0].lower()
            and any(term in key[0].lower() for term in ("h2d", "d2h", "host_to_device", "device_to_host", "hit", "miss"))
        )
        or ("graph" in key[0].lower() and key[0].endswith("_total"))
        or key[0] == "vllm:spec_decode_num_accepted_tokens_per_pos_total"
    })
    counters.update({name: counter_delta(before, after, name) for name in dynamic})
    return {
        "status": "observed" if identity["status"] == "same" else "identity_" + identity["status"],
        "process_identity": identity,
        "elapsed_seconds": after["monotonic"] - before["monotonic"],
        "counters": counters,
        "running_after": aggregate(after, "vllm:num_requests_running"),
        "waiting_after": aggregate(after, "vllm:num_requests_waiting"),
    }


def request_summary(rows: list[dict], *, wall_seconds: float | None = None) -> dict:
    successful = [
        row["client"] for row in rows
        if (row.get("client") or {}).get("ok") is True
    ]
    clients = [row.get("client") or {} for row in rows]
    usages = [client.get("usage") or {} for client in successful]
    starts = [client.get("request_start") for client in clients if finite(client.get("request_start"))]
    ends = [client.get("end") for client in clients if finite(client.get("end"))]
    if wall_seconds is None and starts and ends and max(ends) > min(starts):
        wall_seconds = max(ends) - min(starts)
    input_tokens = sum(
        usage["prompt_tokens"] for usage in usages
        if type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] >= 0
    )
    output_tokens = sum(
        usage["completion_tokens"] for usage in usages
        if type(usage.get("completion_tokens")) is int and usage["completion_tokens"] >= 0
    )
    cached = [
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        for usage in usages
    ]
    intervals = sorted(
        (client["request_start"], client["end"])
        for client in clients
        if finite(client.get("request_start")) and finite(client.get("end"))
        and client["end"] >= client["request_start"]
    )
    peak = 0
    active = 0
    area = 0.0
    previous = None
    events = []
    for start, end in intervals:
        events.append((start, 1))
        events.append((end, -1))
    for timestamp, change in sorted(events, key=lambda item: (item[0], item[1])):
        if previous is not None:
            area += active * (timestamp - previous)
        active += change
        peak = max(peak, active)
        previous = timestamp
    burst_intervals = []
    token_intervals = []
    itl_unknown_requests = 0
    for client in successful:
        diagnostic = client.get("token_id_diagnostics") or {}
        gaps = diagnostic.get("inter_burst_intervals_s") or []
        burst_intervals.extend(gaps)
        bursts = diagnostic.get("burst_sizes") or []
        if bursts and all(size == 1 for size in bursts):
            token_intervals.extend(gaps)
        else:
            itl_unknown_requests += 1
    return {
        "requests": len(rows),
        "successful": len(successful),
        "failed": len(rows) - len(successful),
        "success_rate": len(successful) / len(rows) if rows else None,
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "usage_complete": len(usages) == len(rows) and all(
                type(usage.get("prompt_tokens")) is int
                and type(usage.get("completion_tokens")) is int
                for usage in usages
            ),
            "cached_input": sum(value for value in cached if type(value) is int),
            "cached_input_coverage": sum(type(value) is int for value in cached),
        },
        "latency_ms": {
            "ttft": distribution((client.get("ttft_s") for client in successful), scale=1000),
            "visible_ttft": distribution((client.get("visible_ttft_s") for client in successful), scale=1000),
            "tpot_whole_request": distribution((client.get("tpot_s") for client in successful), scale=1000),
            "itl_token": distribution(token_intervals, scale=1000),
            "itl_event_burst": distribution(burst_intervals, scale=1000),
            "e2el": distribution((client.get("e2el_s") for client in successful), scale=1000),
            "client_queue": distribution((row.get("client_queue_s") for row in rows), scale=1000),
        },
        "itl_semantics": {
            "token_itl_unavailable_requests": itl_unknown_requests,
            "rule": "Token ITL requires return_token_ids and exactly one token in every SSE event; other gaps are event-burst ITL only.",
        },
        "wall_seconds": wall_seconds,
        "throughput_tokens_per_second": {
            "input": input_tokens / wall_seconds if wall_seconds and wall_seconds > 0 else None,
            "output": output_tokens / wall_seconds if wall_seconds and wall_seconds > 0 else None,
            "scope": "Whole request wall from first request start through last response end; includes queueing, prefill, decode and drain.",
        },
        "actual_client_concurrency": {
            "peak": peak,
            "time_weighted_mean": area / wall_seconds if wall_seconds and wall_seconds > 0 else None,
            "basis": "Client HTTP request_start/end intervals on one monotonic clock.",
        },
    }


def steady_window(
    samples: list[dict],
    expected_concurrency: int,
    *,
    minimum_seconds: float = 5.0,
    maximum_gap_seconds: float = 0.6,
) -> dict:
    valid = [sample for sample in samples if sample.get("status") == "ok"]
    candidates = []
    start = 0
    for index in range(1, len(valid) + 1):
        previous = valid[index - 1]
        current = valid[index] if index < len(valid) else None
        continuous = current is not None and 0 < current["monotonic"] - previous["monotonic"] <= maximum_gap_seconds
        if continuous:
            for name in (
                "vllm:prompt_tokens_total",
                "vllm:num_preemptions_total",
                "vllm:prompt_tokens_by_source_total",
            ):
                if aggregate(previous, name) != aggregate(current, name):
                    continuous = False
            if aggregate(current, "vllm:num_requests_running") != expected_concurrency:
                continuous = False
            if aggregate(current, "vllm:num_requests_waiting") != 0:
                continuous = False
            old_generation = aggregate(previous, "vllm:generation_tokens_total")
            new_generation = aggregate(current, "vllm:generation_tokens_total")
            if old_generation is None or new_generation is None or new_generation < old_generation:
                continuous = False
        if not continuous:
            segment = valid[start:index]
            if len(segment) >= 2:
                first, last = segment[0], segment[-1]
                duration = last["monotonic"] - first["monotonic"]
                old_generation = aggregate(first, "vllm:generation_tokens_total")
                new_generation = aggregate(last, "vllm:generation_tokens_total")
                if (
                    duration >= minimum_seconds
                    and aggregate(first, "vllm:num_requests_running") == expected_concurrency
                    and aggregate(first, "vllm:num_requests_waiting") == 0
                    and old_generation is not None
                    and new_generation is not None
                    and new_generation > old_generation
                ):
                    candidates.append({
                        "start_monotonic": first["monotonic"],
                        "stop_monotonic": last["monotonic"],
                        "duration_seconds": duration,
                        "active_concurrency": expected_concurrency,
                        "generation_tokens": new_generation - old_generation,
                        "output_tokens_per_second": (new_generation - old_generation) / duration,
                        "sample_count": len(segment),
                        "prefill_or_admission_mixed": False,
                        "preemptions_observed": False,
                        "sample_gap_limit_seconds": maximum_gap_seconds,
                    })
            start = index
    if not candidates:
        return {
            "status": "unavailable",
            "reason": "No interval held the requested scheduler concurrency with zero waiting, unchanged prompt/preemption counters, bounded scrape gaps and increasing generation.",
            "minimum_seconds": minimum_seconds,
        }
    chosen = max(candidates, key=lambda row: row["duration_seconds"])
    return {"status": "observed_native_window", **chosen, "client_reconciliation": "not_evaluated"}


def reconcile_steady_window(window: dict, token_events: list[dict]) -> dict:
    if window.get("status") != "observed_native_window":
        return window
    start, stop = window["start_monotonic"], window["stop_monotonic"]
    selected = [
        row for row in token_events
        if start < row["received_at"] <= stop and type(row.get("token_count")) is int
        and row["token_count"] > 0
    ]
    by_request = {}
    for row in selected:
        by_request.setdefault(row["request_ordinal"], []).append(row)
    client_tokens = sum(row["token_count"] for row in selected)
    complete = (
        len(by_request) == window["active_concurrency"]
        and all(len(rows) >= 2 for rows in by_request.values())
        and client_tokens == window["generation_tokens"]
    )
    tpots = []
    gaps = []
    exactly_one = True
    for rows in by_request.values():
        rows.sort(key=lambda row: row["received_at"])
        later_tokens = sum(row["token_count"] for row in rows[1:])
        if later_tokens > 0 and rows[-1]["received_at"] > rows[0]["received_at"]:
            tpots.append((rows[-1]["received_at"] - rows[0]["received_at"]) / later_tokens)
        for left, right in zip(rows, rows[1:]):
            gaps.append(right["received_at"] - left["received_at"])
        exactly_one &= all(row["token_count"] == 1 for row in rows)
    result = {
        **window,
        "client_reconciliation": "observed" if complete else "not_reconciled",
        "client_token_events": len(selected),
        "client_distinct_requests": len(by_request),
        "client_tokens": client_tokens,
        "native_tokens": window["generation_tokens"],
        "steady_tpot_ms": distribution(tpots, scale=1000) if complete else None,
        "steady_event_itl_ms": distribution(gaps, scale=1000) if complete else None,
        "steady_token_itl_ms": distribution(gaps, scale=1000) if complete and exactly_one else None,
    }
    if result["status"] == "observed_native_window" and complete:
        result["status"] = "observed_client_and_native_window"
    return result


def engine_rates(deltas: dict) -> dict:
    counters = deltas.get("counters", {})

    def observed(name):
        row = counters.get(name) or {}
        return row.get("delta") if row.get("status") == "observed" else None

    prefill_seconds = observed("prefill_execution_seconds")
    computed = observed("prompt_local_compute")
    decode_seconds = observed("decode_execution_seconds")
    generated = observed("generation_tokens")
    drafts = observed("mtp_draft_tokens")
    accepted = observed("mtp_accepted_tokens")
    queries = observed("apc_queries_tokens")
    hits = observed("apc_hits_tokens")
    return {
        "prefill_computed_tokens_per_engine_second": computed / prefill_seconds
        if computed is not None and prefill_seconds and prefill_seconds > 0 else None,
        "prefill_basis": "prompt local_compute delta / vllm:request_prefill_time_seconds_sum delta; engine-reported request prefill execution, not whole-wall throughput.",
        "decode_tokens_per_engine_second": generated / decode_seconds
        if generated is not None and decode_seconds and decode_seconds > 0 else None,
        "mtp_accepted_per_draft_token": accepted / drafts
        if accepted is not None and drafts and drafts > 0 else None,
        "apc_hit_token_ratio": hits / queries
        if hits is not None and queries and queries > 0 else None,
    }
