#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure one cold Qwen4 request and sample its GPU/host cache occupancy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep, time
from urllib.request import Request, urlopen
from uuid import uuid4

METRICS = {
    "vllm:kv_cache_usage_perc": "gpu_pool_fraction",
    "vllm:hisparse_host_cache_usage_perc": "host_pool_fraction",
    "vllm:hisparse_host_to_device_bytes_total": "h2d_bytes",
    "vllm:hisparse_cache_hits_total": "hisparse_hits",
    "vllm:hisparse_cache_misses_total": "hisparse_misses",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prefix_cache_hits_total": "prefix_hits",
}


def sample_metrics(url):
    with urlopen(f"{url}/metrics", timeout=5) as response:
        lines = response.read().decode().splitlines()
    values = {}
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        name = line.split(maxsplit=1)[0].partition("{")[0]
        if label := METRICS.get(name):
            _, value = line.rsplit("}", 1) if "}" in line else line.split(maxsplit=1)
            values[label] = values.get(label, 0.0) + float(value.split()[0])
    return values


def measure(args, tokens):
    prompt = tokens[:args.prompt_tokens]
    prompt_hash = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    before = sample_metrics(args.url)
    finished = Event()
    peak = before.copy()
    failures = []

    def collect():
        while not finished.wait(0.2):
            try:
                for name, value in sample_metrics(args.url).items():
                    peak[name] = max(value, peak.get(name, value))
            except OSError as exc:
                failures.append(str(exc))

    payload = json.dumps({
        "model": args.model, "prompt": prompt,
        "max_tokens": args.output_tokens, "ignore_eos": True, "temperature": 0,
        "seed": 42, "cache_salt": args.cache_salt or str(uuid4()),
        "return_token_ids": True, "stream": True,
        "stream_options": {"include_usage": True},
    }, separators=(",", ":")).encode()
    request = Request(
        f"{args.url}/v1/completions", payload, {"Content-Type": "application/json"},
    )
    sampler = Thread(target=collect, daemon=True)
    started_at = time()
    started = monotonic()
    ids = []
    first = last = usage = None
    sampler.start()
    try:
        with urlopen(request, timeout=1800) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("error"):
                    raise RuntimeError(event["error"])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    if new_ids := choice.get("token_ids"):
                        last = monotonic()
                        first = last if first is None else first
                        ids.extend(new_ids)
    finally:
        finished_at = time()
        wall_seconds = monotonic() - started
        finished.set()
        sampler.join()
    sleep(args.metric_settle_seconds)
    after = sample_metrics(args.url)
    if not (
        usage and ids and usage["prompt_tokens"] == args.prompt_tokens
        and usage["completion_tokens"] == len(ids) == args.output_tokens
    ):
        raise RuntimeError(f"Unexpected request usage or generated token count: {usage}")
    deltas = {
        name: after[name] - before[name]
        for name in ("h2d_bytes", "hisparse_hits", "hisparse_misses", "preemptions", "prefix_hits")
        if name in before and name in after
    }
    return {
        "prompt_tokens": args.prompt_tokens,
        "prompt_token_ids_sha256": prompt_hash,
        "output_tokens": len(ids),
        "output_token_ids_sha256": sha256(json.dumps(ids).encode()).hexdigest(),
        "output_token_ids": ids,
        "first_token_id": ids[0],
        "started_at_unix": started_at,
        "finished_at_unix": finished_at,
        "ttft_seconds": first - started,
        "decode_seconds": last - first,
        "wall_seconds": wall_seconds,
        "gpu_pool_fraction_peak": peak.get("gpu_pool_fraction"),
        "host_pool_fraction_peak": peak.get("host_pool_fraction"),
        "metric_deltas": deltas,
        "metric_sample_errors": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18845")
    parser.add_argument("--model", default="Qwen4-35B-A3B-NVFP4")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=1048384)
    parser.add_argument("--output-tokens", type=int, default=192)
    parser.add_argument("--cache-salt")
    parser.add_argument("--metric-settle-seconds", type=float, default=0)
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    tokens = json.loads(args.tokens.read_text())
    if not 1 <= args.prompt_tokens <= len(tokens) or args.output_tokens < 1:
        parser.error("token pool must cover the prompt and output length must be positive")
    if args.metric_settle_seconds < 0:
        parser.error("metric settle time must be nonnegative")
    print(json.dumps(measure(args, tokens), indent=2))


if __name__ == "__main__":
    main()
