#!/usr/bin/env python3
"""Qwen3.8 acceptance requests against an existing service; never launches a model."""

from __future__ import annotations

import argparse
import asyncio
import copy
import gzip
import hashlib
import importlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from urllib.parse import urlsplit

from summarize import (
    aggregate,
    distribution,
    engine_rates,
    metric_deltas,
    read_jsonl,
    reconcile_steady_window,
    request_summary,
    steady_window,
)

SCHEMA = "kitepond.qwen38-acceptance.v1"
DEFAULT_MODEL = "qwen3.8-flash-next"
DEFAULT_BASE_URL = "http://127.0.0.1:18230"
DEFAULT_SEED = 20261201
REPLAY_VENDOR_FILES = (
    "__init__.py", "__main__.py", "cli.py", "client.py", "cohort.py",
    "dataset.py", "manifests.py", "metrics.py", "runner.py",
)
RELEVANT_TERMS = (
    "prompt_tokens",
    "generation_tokens",
    "num_requests_running",
    "num_requests_waiting",
    "num_preemptions",
    "prefix_cache",
    "spec_decode",
    "request_prefill_time",
    "request_decode_time",
    "request_success",
    "hisparse",
    "graph",
    "process_start_time",
)


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_json(value) -> str:
    return digest_bytes(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode())


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def file_ref(path: Path) -> dict:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def write_json(path: Path, value) -> None:
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as target:
        target.write(data)


def endpoint(value: str, *, api: bool = True) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use plain HTTP without embedded credentials, query or fragment")
    if parsed.hostname != "localhost":
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError as issue:
            raise ValueError("Only localhost or a literal private/loopback IP is allowed") from issue
        if not (address.is_private or address.is_loopback):
            raise ValueError("Public endpoints are not accepted by this fixed acceptance tool")
    path = parsed.path.rstrip("/")
    if api and not path.endswith("/v1"):
        path += "/v1"
    return parsed._replace(path=path).geturl().rstrip("/")


def replay_vendor_hashes(vendor: Path) -> dict[str, str]:
    expected_hashes = json.loads((vendor / "replay-vendor.sha256.json").read_bytes())
    if (
        not isinstance(expected_hashes, dict)
        or set(expected_hashes) != set(REPLAY_VENDOR_FILES)
        or any(
            not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            for digest in expected_hashes.values()
        )
    ):
        raise ValueError("Replay source manifest must identify every required module by SHA-256")
    actual = {}
    package = vendor / "deepswe_replay"
    for name in REPLAY_VENDOR_FILES:
        observed = sha256_file(package / name)
        if observed != expected_hashes[name]:
            raise ValueError(f"Replay source hash mismatch: {name}")
        actual[name] = observed
    return actual


def load_replay(vendor: Path | None):
    if vendor is None:
        raise ValueError("This operation requires --replay-vendor with compatible replay modules and their source manifest")
    vendor = vendor.resolve(strict=True)
    actual = replay_vendor_hashes(vendor)
    sys.path.insert(0, str(vendor))
    try:
        httpx = importlib.import_module("httpx")
        dataset = importlib.import_module("deepswe_replay.dataset")
        runner = importlib.import_module("deepswe_replay.runner")
        client = importlib.import_module("deepswe_replay.client")
        metrics = importlib.import_module("deepswe_replay.metrics")
    except ImportError as issue:
        raise ValueError("The pinned replay modules require httpx==0.28.1") from issue
    if httpx.__version__ != "0.28.1":
        raise ValueError("The pinned replay environment requires httpx==0.28.1")
    return httpx, dataset, runner, client, metrics, actual


def normalize_messages(messages):
    result = copy.deepcopy(messages)
    if not isinstance(result, list) or not result:
        raise ValueError("Recorded messages are missing")
    for message in result:
        if not isinstance(message, dict):
            raise ValueError("Recorded message is not an object")
        content = message.get("content")
        if isinstance(content, list):
            text, thoughts = [], []
            for item in content:
                if not isinstance(item, dict):
                    raise ValueError("Recorded content block is not an object")
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    text.append(item["text"])
                elif message.get("role") == "assistant" and item.get("type") == "thinking":
                    thought = item.get("thinking", item.get("text"))
                    if not isinstance(thought, str):
                        raise ValueError("Recorded thinking block is unavailable")
                    thoughts.append(thought)
                else:
                    raise ValueError("Redacted or non-text history is not silently dropped")
            message["content"] = "".join(text)
            if thoughts:
                thought = "\n".join(thoughts)
                if message.get("reasoning_content") not in (None, thought):
                    raise ValueError("Conflicting recorded reasoning")
                message["reasoning_content"] = thought
        if message.get("role") == "assistant" and isinstance(message.get("reasoning"), str):
            if message.get("reasoning_content") not in (None, message["reasoning"]):
                raise ValueError("Conflicting reasoning aliases")
            message["reasoning_content"] = message.pop("reasoning")
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ValueError("Invalid recorded tool call")
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                function["arguments"] = arguments
            if not isinstance(arguments, str) or not isinstance(json.loads(arguments), dict):
                raise ValueError("Tool arguments must decode to an object")
    return result


def qwen_chat_payload(payload: dict, *, model: str, seed: int, max_tokens: int) -> dict:
    result = {
        "model": model,
        "messages": normalize_messages(payload["messages"]),
        "tools": copy.deepcopy(payload["tools"]),
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
        "tool_choice": "auto",
        "include_reasoning": True,
        "n": 1,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if payload.get("cache_salt") is not None:
        result["cache_salt"] = payload["cache_salt"]
    return result


def completion_payload(
    model: str, prompt: list[int], output_tokens: int, seed: int, salt: str,
    *, top_logprobs: int | None = None,
) -> dict:
    result = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
        "n": 1,
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "ignore_eos": True,
        "stop": [],
        "stop_token_ids": [],
        "return_token_ids": True,
        "add_special_tokens": False,
        "cache_salt": salt,
    }
    if top_logprobs is not None:
        if type(top_logprobs) is not int or not 2 <= top_logprobs <= 10:
            raise ValueError("Accuracy cases require between two and ten top logprobs")
        result["logprobs"] = top_logprobs
    return result


def synthetic_prompt(seed: int, shape: str, ordinal: int, tokens: int, token_min: int, token_max: int) -> list[int]:
    nonce = digest_bytes(f"{seed}:{shape}:{ordinal}".encode())
    rng = random.Random(int.from_bytes(bytes.fromhex(nonce)[:8], "big"))
    return [rng.randint(token_min, token_max) for _ in range(tokens)]


PROMPT_SCORE_SCHEMA = "kitepond.qwen38-prompt-score.v1"
PROMPT_SCORE_COUNTS = {
    "accuracy": [8192] * 8,
    "page-boundary": [63, 64, 65, 4095, 4096, 4097, 8191, 8192],
}
QWEN_STOCK_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"


def load_pinned_httpx():
    try:
        httpx = importlib.import_module("httpx")
    except ImportError as issue:
        raise ValueError("prompt-score execution requires httpx==0.28.1") from issue
    if httpx.__version__ != "0.28.1":
        raise ValueError("prompt-score execution requires httpx==0.28.1")
    return httpx


def prompt_score_payload(model: str, prompt: list[int], seed: int, salt: str) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "echo": True,
        "max_tokens": 0,
        "prompt_logprobs": 0,
        "stream": False,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
        "return_token_ids": True,
        "add_special_tokens": False,
        "cache_salt": salt,
    }


def prompt_score_manifest(args) -> list[dict]:
    if args.shape not in PROMPT_SCORE_COUNTS:
        raise ValueError("prompt-score accepts only the accuracy and page-boundary fixed inputs")
    seed = getattr(args, "seed", DEFAULT_SEED)
    token_min = getattr(args, "token_id_min", 1000)
    token_max = getattr(args, "token_id_max", 30000)
    if (seed, token_min, token_max) != (DEFAULT_SEED, 1000, 30000):
        raise ValueError("prompt-score inputs are fixed at seed 20261201 and token IDs 1000..30000")
    rows = []
    for ordinal, count in enumerate(PROMPT_SCORE_COUNTS[args.shape]):
        prompt = synthetic_prompt(seed, args.shape, ordinal, count, token_min, token_max)
        salt = digest_bytes(f"cache:{seed}:{args.shape}:{ordinal}".encode())
        payload = prompt_score_payload(args.model, prompt, seed, salt)
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        rows.append({
            "request_ordinal": ordinal,
            "prompt": prompt,
            "payload": payload,
            "body": body,
            "input_tokens": count,
            "source_prompt_sha256": digest_json(prompt),
            "request_body_sha256": digest_bytes(body),
            "cache_salt": salt,
        })
    return rows


def prompt_score_plan(args) -> dict:
    rows = prompt_score_manifest(args)
    return {
        "schema": PROMPT_SCORE_SCHEMA,
        "kind": "prompt_score_collection_plan",
        "status": "PLAN_ONLY_NO_HTTP",
        "shape": args.shape,
        "model": args.model,
        "base_url": endpoint(args.base_url),
        "seed": getattr(args, "seed", DEFAULT_SEED),
        "requests": len(rows),
        "input_token_counts": [row["input_tokens"] for row in rows],
        "input_tokens_total": sum(row["input_tokens"] for row in rows),
        "request_manifest": [
            {key: value for key, value in row.items() if key not in ("prompt", "payload", "body")}
            for row in rows
        ],
        "request_contract": {
            key: value for key, value in rows[0]["payload"].items()
            if key not in ("model", "prompt", "cache_salt")
        },
        "source_prompts_sha256": digest_json([row["prompt"] for row in rows]),
        "source_request_bodies_sha256": digest_json([row["request_body_sha256"] for row in rows]),
        "token_id_min": getattr(args, "token_id_min", 1000),
        "token_id_max": getattr(args, "token_id_max", 30000),
        "offered_concurrency": 1,
        "timeout_seconds": args.timeout_seconds,
        "pinned_httpx": "0.28.1",
        "prefix_cache_policy": {
            "behavior": "A non-null prompt_logprobs request makes vLLM skip reading the prefix cache; do not manually clear caches.",
            "cache_salt": "The existing fixed per-shape/per-ordinal salt is retained.",
            "basis": f"vLLM stock {QWEN_STOCK_COMMIT} request processing",
            "manual_cache_clear_required": False,
        },
        "protocol_basis": {
            "commit": QWEN_STOCK_COMMIT,
            "path": "vllm/entrypoints/openai/completion/protocol.py",
            "constraint": "Streaming rejects prompt_logprobs > 0 or -1; zero is accepted but stream responses omit it. Observed non-streaming responses place prompt_logprobs and prompt_token_ids in choices[0], not at the top level.",
            "echo_max_tokens_zero_contract": {
                "choice_text": "",
                "internal_token_count": 1,
                "finish_reasons": ["length", "stop"],
                "accounting": "For this echo/max_tokens=0 implementation, completion_tokens=1 and total_tokens=prompt_tokens+1.",
                "finish_reason_contract": "Accept length, or natural EOS stop with stop_reason=null or exactly the sole internal token ID; reject mismatched stop identities. This is not normal early-stop generation evidence.",
                "stop_reason_token_identity_example": {"run": "dcp4-prompt-score-20261202T054440Z-2929939", "arm": "score-off-b", "shape": "accuracy", "ordinal": 0, "finish_reason": "stop", "stop_reason": 248044, "token_ids": [248044]},
            },
        },
        "observation_scope": "Cold fixed-prompt logprob collection only; echo/max_tokens=0 has one internal completion token, which can naturally stop at EOS, and is not an ordinary generated-token accuracy result.",
        "raw_evidence": {
            "requests": "requests.jsonl",
            "request_bodies": "requests/request-{ordinal}.json.gz",
            "responses": "responses/response-{ordinal}.json.gz",
        },
    }


def normalize_prompt_score_entry(entry, expected_token_id: int, ordinal: int, index: int) -> dict:
    label = f"request {ordinal} prompt token {index}"
    if not isinstance(entry, dict) or len(entry) != 1:
        raise ValueError(f"{label} must contain exactly one token logprob entry")
    raw_token_id, value = next(iter(entry.items()))
    if type(raw_token_id) is int:
        token_id = raw_token_id
    elif isinstance(raw_token_id, str) and raw_token_id.isascii() and raw_token_id.isdigit():
        token_id = int(raw_token_id)
    else:
        raise ValueError(f"{label} has an invalid token ID")
    if token_id != expected_token_id:
        raise ValueError(f"{label} token ID does not match prompt_token_ids")
    if not isinstance(value, dict) or "logprob" not in value or "decoded_token" not in value:
        raise ValueError(f"{label} lacks logprob or decoded_token")
    logprob = value["logprob"]
    if type(logprob) not in (int, float) or not math.isfinite(logprob):
        raise ValueError(f"{label} logprob is missing or non-finite")
    if not isinstance(value["decoded_token"], str):
        raise ValueError(f"{label} decoded_token is not a string")
    return {
        "token_id": token_id,
        "decoded_token": value["decoded_token"],
        "logprob": logprob,
    }


def validate_prompt_score_response(
    body, *, model: str, input_token_ids: list[int], ordinal: int = 0
) -> dict:
    if not isinstance(body, dict) or body.get("model") != model:
        raise ValueError(f"request {ordinal} response model does not match the request")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError(f"request {ordinal} is not a single-choice CompletionResponse")
    choice = choices[0]
    if choice.get("text") != "":
        raise ValueError(f"request {ordinal} echo/max_tokens=0 response text is not empty")
    returned_token_ids = choice.get("token_ids")
    if (
        not isinstance(returned_token_ids, list)
        or len(returned_token_ids) != 1
        or type(returned_token_ids[0]) is not int
    ):
        raise ValueError(f"request {ordinal} echo/max_tokens=0 response must contain exactly one token ID")
    finish_reason = choice.get("finish_reason")
    stop_reason = choice.get("stop_reason")
    if finish_reason not in ("length", "stop"):
        raise ValueError(f"request {ordinal} echo/max_tokens=0 response has an invalid finish reason")
    if finish_reason == "length" and stop_reason is not None:
        raise ValueError(f"request {ordinal} length response has an unexpected stop reason")
    if finish_reason == "stop" and stop_reason is not None and stop_reason != returned_token_ids[0]:
        raise ValueError(f"request {ordinal} natural-EOS stop token identity does not match")
    prompt_token_ids = choice.get("prompt_token_ids")
    if (
        not isinstance(prompt_token_ids, list)
        or any(type(token_id) is not int for token_id in prompt_token_ids)
        or prompt_token_ids != input_token_ids
    ):
        raise ValueError(f"request {ordinal} response prompt token IDs do not exactly match the input")
    usage = body.get("usage")
    expected_usage = {
        "prompt_tokens": len(input_token_ids),
        "completion_tokens": 1,
        "total_tokens": len(input_token_ids) + 1,
    }
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] != expected
        for key, expected in expected_usage.items()
    ):
        raise ValueError(f"request {ordinal} usage does not match observed echo/max_tokens=0 accounting")
    prompt_logprobs = choice.get("prompt_logprobs")
    if not isinstance(prompt_logprobs, list) or len(prompt_logprobs) != len(prompt_token_ids):
        raise ValueError(f"request {ordinal} prompt_logprobs do not cover every prompt token")
    scores = []
    for index, (entry, token_id) in enumerate(zip(prompt_logprobs, prompt_token_ids, strict=True)):
        if entry is None:
            if index != 0:
                raise ValueError(f"request {ordinal} prompt token {index} is missing its logprob")
            scores.append(None)
        else:
            scores.append(normalize_prompt_score_entry(entry, token_id, ordinal, index))
    return {
        "model": body["model"],
        "prompt_token_ids": prompt_token_ids,
        "usage": usage,
        "prompt_scores": scores,
    }


async def collect_prompt_scores(args, plan: dict, client) -> dict:
    manifest = prompt_score_manifest(args)
    if plan["source_prompts_sha256"] != digest_json([row["prompt"] for row in manifest]):
        raise ValueError("Prompt-score source inputs changed during collection")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / "requests").mkdir()
    (args.output / "responses").mkdir()
    write_json(args.output / "plan.json", {
        **plan,
        "status": "EXECUTE_AGAINST_EXISTING_SERVICE",
        "acceptance_tool_sha256": sha256_file(Path(__file__).resolve()),
    })
    base_url = endpoint(args.base_url)
    rows = []
    failures = []
    with (args.output / "requests.jsonl").open("x", encoding="utf-8") as ledger:
        for item in manifest:
            ordinal = item["request_ordinal"]
            with gzip.open(args.output / "requests" / f"request-{ordinal:04d}.json.gz", "xb") as target:
                target.write(item["body"])
            row = {
                key: value for key, value in item.items()
                if key not in ("prompt", "payload", "body")
            }
            try:
                response = await client.post(
                    base_url + "/completions",
                    content=item["body"],
                    headers={"Content-Type": "application/json"},
                    follow_redirects=False,
                )
                raw = response.content
                response_path = args.output / "responses" / f"response-{ordinal:04d}.json.gz"
                with gzip.open(response_path, "xb") as target:
                    target.write(raw)
                row["response"] = f"responses/{response_path.name}"
                row["response_sha256"] = digest_bytes(raw)
                response.raise_for_status()
                observed = validate_prompt_score_response(
                    json.loads(raw), model=args.model,
                    input_token_ids=item["prompt"], ordinal=ordinal,
                )
                row.update({
                    "status": "COLLECTED",
                    "model": observed["model"],
                    "input_token_ids": item["prompt"],
                    "prompt_token_ids": observed["prompt_token_ids"],
                    "prompt_scores": observed["prompt_scores"],
                    "usage": observed["usage"],
                    "actual_prompt_token_ids_sha256": digest_json(observed["prompt_token_ids"]),
                    "collected_logprobs": sum(score is not None for score in observed["prompt_scores"]),
                })
            except Exception as error:
                row.update({
                    "status": "ERROR",
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                failures.append({
                    "request_ordinal": ordinal,
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
            ledger.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            ledger.flush()
            rows.append(row)
    collected = [row for row in rows if row["status"] == "COLLECTED"]
    summary = {
        "schema": PROMPT_SCORE_SCHEMA,
        "kind": "prompt_score_collection_result",
        "status": "PASS_PROMPT_SCORE_COLLECTION" if len(collected) == len(manifest) else "INCOMPLETE",
        "shape": args.shape,
        "model": args.model,
        "seed": plan["seed"],
        "requests": len(manifest),
        "collected_requests": len(collected),
        "failed_requests": len(failures),
        "input_tokens_constructed": sum(row["input_tokens"] for row in manifest),
        "input_tokens_collected": sum(len(row["prompt_token_ids"]) for row in collected),
        "prompt_logprobs_collected": sum(row["collected_logprobs"] for row in collected),
        "minimum_expected_prompt_logprobs": sum(row["input_tokens"] - 1 for row in manifest),
        "failures": failures,
        "source_hashes": {
            "plan_sha256": sha256_file(args.output / "plan.json"),
            "prompt_sha256": [row["source_prompt_sha256"] for row in manifest],
            "request_body_sha256": [row["request_body_sha256"] for row in manifest],
            "prompts_sha256": plan["source_prompts_sha256"],
        },
        "actual_hashes": {
            "response_sha256": [row.get("response_sha256") for row in rows],
            "prompt_token_ids_sha256": [row.get("actual_prompt_token_ids_sha256") for row in rows],
        },
        "raw_evidence": plan["raw_evidence"],
        "observation_scope": plan["observation_scope"],
    }
    write_json(args.output / "summary.json", summary)
    return summary


async def run_prompt_score(args, *, client=None):
    plan = prompt_score_plan(args)
    if client is not None:
        return await collect_prompt_scores(args, plan, client)
    httpx = load_pinned_httpx()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout_seconds),
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
        trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0),
    ) as owned_client:
        return await collect_prompt_scores(args, plan, owned_client)


def bench_plan(args) -> dict:
    shapes = {
        "smoke": (128, 8, 1, 1),
        "accuracy": (8192, 64, 1, 8),
        "page-boundary": (64, 64, 1, 8),
        "prefill": (8192, 1, 32, 32),
        "decode": (8192, 1024, 32, 32),
        "apc": (8192, 32, 1, 5),
    }
    if args.shape not in shapes:
        raise ValueError("Unknown synthetic shape")
    input_tokens, output_tokens, concurrency, requests = shapes[args.shape]
    counts = [63, 64, 65, 4095, 4096, 4097, 8191, 8192] if args.shape == "page-boundary" else None
    prompts = [
        synthetic_prompt(
            args.seed, args.shape, index, counts[index] if counts else input_tokens,
            args.token_id_min, args.token_id_max,
        )
        for index in range(requests if args.shape != "apc" else 1)
    ]
    return {
        "schema": SCHEMA,
        "kind": "synthetic_plan",
        "status": "PLAN_ONLY_NO_HTTP",
        "shape": args.shape,
        "model": args.model,
        "base_url": endpoint(args.base_url),
        "seed": args.seed,
        "input_tokens_each_initial": input_tokens,
        "input_token_counts": counts,
        "output_tokens_each_exact": output_tokens,
        "offered_concurrency": concurrency,
        "requests": requests,
        "apc_chained_rounds": 4 if args.shape == "apc" else None,
        "apc_final_early_salt_probe": args.shape == "apc",
        "prompt_sha256": [digest_json(prompt) for prompt in prompts],
        "prompt_token_id_range": [args.token_id_min, args.token_id_max],
        "add_special_tokens": False,
        "cache_policy": "unique cache_salt per cold request; one salt per APC chain",
        "sampling": {
            "temperature": 0,
            "top_p": 1,
            "min_tokens": output_tokens,
            "max_tokens": output_tokens,
            "ignore_eos": True,
            "logprobs": 10 if args.shape in ("accuracy", "page-boundary") else None,
        },
        "actual_qwen_usage": "measured only by execute; plan token counts are request construction",
    }


def selected_series(snapshot):
    rows = []
    for key, value in sorted(snapshot.samples.items()):
        if any(term in key.name for term in RELEVANT_TERMS):
            rows.append({"name": key.name, "labels": dict(key.labels), "value": value})
    return rows


class MetricCollector:
    def __init__(self, httpx, metrics, client, url: str, output: Path, interval: float):
        self.httpx = httpx
        self.metrics = metrics
        self.client = client
        self.url = url
        self.output = output
        self.interval = interval
        self.samples = []
        self.errors = []
        self.stop = asyncio.Event()
        self.raw_path = output / "metrics-raw.jsonl.gz"
        self.sample_path = output / "metrics-samples.jsonl"
        self.raw_file = gzip.open(self.raw_path, "xt", encoding="utf-8")
        self.sample_file = self.sample_path.open("x", encoding="utf-8")

    def close(self):
        self.sample_file.close()
        self.raw_file.close()

    async def scrape(self, label: str | None = None):
        started = time.perf_counter()
        try:
            response = await self.client.get(self.url, timeout=5, follow_redirects=False)
            response.raise_for_status()
            raw = response.content
            if len(raw) > 16 * 1024 * 1024:
                raise ValueError("Prometheus response is too large")
            finished = time.perf_counter()
            snapshot = self.metrics.MetricsSnapshot.from_text(raw.decode(), timestamp=finished)
            row = {
                "status": "ok" if not snapshot.errors else "parse_error",
                "monotonic": finished,
                "started_monotonic": started,
                "label": label,
                "raw_sha256": digest_bytes(raw),
                "parse_errors": list(snapshot.errors),
                "series": selected_series(snapshot),
            }
            if label:
                (self.output / f"{label}.prom").write_bytes(raw)
        except Exception as error:
            finished = time.perf_counter()
            row = {
                "status": "error",
                "monotonic": finished,
                "started_monotonic": started,
                "label": label,
                "exception_type": type(error).__name__,
                "series": [],
            }
            self.errors.append(row)
        self.samples.append(row)
        self.sample_file.write(json.dumps(row, allow_nan=False) + "\n")
        self.sample_file.flush()
        self.raw_file.write(json.dumps({
            "monotonic": finished,
            "label": label,
            "status": row["status"],
            "text": raw.decode() if row["status"] != "error" else None,
        }, allow_nan=False) + "\n")
        self.raw_file.flush()
        return row

    async def run(self):
        await self.scrape("before")
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=self.interval)
            except TimeoutError:
                await self.scrape()

    async def drain(self, timeout: float = 30):
        deadline = time.perf_counter() + timeout
        row = self.samples[-1] if self.samples else await self.scrape()
        while time.perf_counter() < deadline:
            running = aggregate(row, "vllm:num_requests_running")
            waiting = aggregate(row, "vllm:num_requests_waiting")
            if running == 0 and waiting == 0:
                return True
            await asyncio.sleep(0.2)
            row = await self.scrape()
        return False


async def preflight(httpx, client, base_url: str, model: str):
    response = await client.get(base_url + "/models", timeout=15, follow_redirects=False)
    response.raise_for_status()
    body = response.json()
    present = any(item.get("id") == model for item in body.get("data", []) if isinstance(item, dict))
    if not present:
        raise ValueError("Served model ID does not match the acceptance manifest")
    return {"status": "observed", "model": model}


async def run_bench(args):
    plan = bench_plan(args)
    httpx, _, _, replay_client, replay_metrics, vendor_hashes = load_replay(args.replay_vendor)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / "events").mkdir()
    (args.output / "requests").mkdir()
    write_json(args.output / "plan.json", {
        **plan,
        "status": "EXECUTE_AGAINST_EXISTING_SERVICE",
        "replay_vendor_sha256": vendor_hashes,
        "acceptance_tool_sha256": sha256_file(Path(__file__).resolve()),
    })
    base_url = endpoint(args.base_url)
    limits = httpx.Limits(max_connections=plan["offered_concurrency"] + 4, max_keepalive_connections=plan["offered_concurrency"] + 4)
    rows = []
    token_events = []
    captured_ids = {}
    request_payloads = {}
    for index in range(plan["requests"]):
        ordinal = index if plan["shape"] != "apc" else 0
        counts = plan.get("input_token_counts")
        input_tokens = counts[index] if counts else plan["input_tokens_each_initial"]
        prompt = synthetic_prompt(args.seed, args.shape, ordinal, input_tokens, args.token_id_min, args.token_id_max)
        salt = digest_bytes(f"cache:{args.seed}:{args.shape}:{ordinal}".encode())
        request_payloads[index] = completion_payload(
            args.model, prompt, plan["output_tokens_each_exact"], args.seed, salt,
            top_logprobs=plan["sampling"]["logprobs"],
        )
    if plan["shape"] == "apc":
        for index in range(1, 5):
            request_payloads[index] = None

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout_seconds),
        limits=limits,
        trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0),
    ) as client:
        model_check = await preflight(httpx, client, base_url, args.model)
        collector = MetricCollector(
            httpx, replay_metrics, client,
            endpoint(args.base_url, api=False) + "/metrics",
            args.output,
            args.sample_seconds,
        )
        monitor = asyncio.create_task(collector.run())
        while not collector.samples:
            await asyncio.sleep(0.01)
        initial = collector.samples[0]
        if aggregate(initial, "vllm:num_requests_running") != 0 or aggregate(initial, "vllm:num_requests_waiting") != 0:
            collector.stop.set()
            await monitor
            collector.close()
            raise ValueError("Synthetic acceptance requires an idle existing service")
        semaphore = asyncio.Semaphore(plan["offered_concurrency"])
        active = 0
        peak = 0

        async def one(ordinal: int):
            nonlocal active, peak
            queued = time.perf_counter()
            async with semaphore:
                queue_end = time.perf_counter()
                payload = request_payloads[ordinal]
                if payload is None:
                    raise ValueError("APC predecessor did not produce a usable next prompt")
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
                with gzip.open(args.output / "requests" / f"request-{ordinal:04d}.json.gz", "xb") as target:
                    target.write(body)
                event_path = args.output / "events" / f"request-{ordinal:04d}.jsonl.gz"
                event_raw = os.fdopen(os.open(event_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
                event_file = gzip.GzipFile(fileobj=event_raw, mode="wb", filename="", mtime=0)
                ids = []
                active += 1
                peak = max(peak, active)

                def on_event(event):
                    event_file.write(json.dumps(event, ensure_ascii=False, allow_nan=False).encode() + b"\n")
                    parsed = event.get("parsed") or {}
                    count = 0
                    for choice in parsed.get("choices") or []:
                        values = choice.get("token_ids") or []
                        ids.extend(values)
                        count += len(values)
                    if count:
                        token_events.append({
                            "request_ordinal": ordinal,
                            "received_at": event["received_at"],
                            "token_count": count,
                        })

                try:
                    result = await replay_client.stream_request(
                        client, base_url + "/completions", payload, on_event=on_event
                    )
                finally:
                    active -= 1
                    event_file.close()
                    event_raw.close()
                captured_ids[ordinal] = ids
                row = {
                    "request_ordinal": ordinal,
                    "request_body_sha256": digest_bytes(body),
                    "prompt_sha256": digest_json(payload["prompt"]),
                    "prompt_tokens_constructed": len(payload["prompt"]),
                    "cache_salt": payload["cache_salt"],
                    "client_queue_s": queue_end - queued,
                    "client": result,
                }
                rows.append(row)
                with (args.output / "requests.jsonl").open("a", encoding="utf-8") as target:
                    target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                return result

        monitor_error = None
        try:
            if plan["shape"] == "apc":
                for ordinal in range(5):
                    result = await one(ordinal)
                    if not result.get("ok"):
                        break
                    if ordinal < 3:
                        output_ids = captured_ids[ordinal]
                        expected = plan["output_tokens_each_exact"]
                        if len(output_ids) != expected:
                            raise ValueError("APC chain requires exact generated token IDs from the live response")
                        previous = request_payloads[ordinal]["prompt"]
                        suffix = synthetic_prompt(args.seed, f"apc-turn-{ordinal + 1}", ordinal, 64, args.token_id_min, args.token_id_max)
                        next_prompt = previous + output_ids + suffix
                        request_payloads[ordinal + 1] = completion_payload(
                            args.model, next_prompt, expected, args.seed,
                            request_payloads[0]["cache_salt"],
                        )
                    elif ordinal == 3:
                        previous = request_payloads[ordinal]["prompt"]
                        salted = previous.copy()
                        salted[0] = args.token_id_min if salted[0] != args.token_id_min else args.token_id_min + 1
                        request_payloads[4] = completion_payload(
                            args.model, salted, plan["output_tokens_each_exact"], args.seed,
                            digest_bytes(f"early-salt:{args.seed}".encode()),
                        )
            else:
                await asyncio.gather(*(one(index) for index in range(plan["requests"])))
        except Exception as error:
            monitor_error = {"exception_type": type(error).__name__, "stage": "request_driver"}
        finally:
            drained = await collector.drain()
            await collector.scrape("after")
            collector.stop.set()
            await monitor
            collector.close()
        samples = collector.samples
        summary = request_summary(rows)
        summary.update({
            "schema": SCHEMA,
            "kind": "synthetic_result",
            "shape": plan["shape"],
            "plan_sha256": sha256_file(args.output / "plan.json"),
            "model_preflight": model_check,
            "offered_concurrency": plan["offered_concurrency"],
            "peak_driver_inflight": peak,
            "drained": drained,
            "driver_error": monitor_error,
            "collector_errors": collector.errors,
            "metric_deltas": metric_deltas(samples[0] if samples else None, samples[-1] if samples else None),
            "sampling_window": reconcile_steady_window(
                steady_window(samples, plan["offered_concurrency"], minimum_seconds=args.min_steady_seconds),
                token_events,
            ),
            "raw_evidence": {
                "requests": "requests.jsonl",
                "request_bodies": "requests/request-*.json.gz",
                "events": "events/request-*.jsonl.gz",
                "metrics": "metrics-samples.jsonl",
                "raw_metrics": "metrics-raw.jsonl.gz",
            },
        })
        summary["engine_rates"] = engine_rates(summary["metric_deltas"])
        expected_input = sum(row["prompt_tokens_constructed"] for row in rows)
        expected_output = plan["output_tokens_each_exact"] * len(rows)
        accounting = (
            len(rows) == plan["requests"]
            and summary["successful"] == plan["requests"]
            and summary["tokens"]["input"] == expected_input
            and summary["tokens"]["output"] == expected_output
            and all(
                (row["client"].get("token_id_diagnostics") or {}).get("matches_completion_usage") is True
                for row in rows
            )
        )
        apc_ok = True
        if plan["shape"] == "apc" and accounting:
            cached = [
                ((row["client"].get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                for row in rows
            ]
            apc_ok = (
                all(type(value) is int for value in cached)
                and cached[0] == 0
                and all(value > 0 for value in cached[1:4])
                and cached[4] == 0
            )
            summary["apc_cached_tokens_by_round"] = cached
        summary["checks"] = {
            "request_and_usage_accounting": accounting,
            "apc_hit_and_early_salt": apc_ok if plan["shape"] == "apc" else None,
            "same_service_process": summary["metric_deltas"]["process_identity"]["status"] == "same",
            "no_driver_or_collector_error": monitor_error is None and not collector.errors,
            "drained": drained,
        }
        summary["status"] = "PASS" if all(value is True for key, value in summary["checks"].items() if key != "apc_hit_and_early_salt" or plan["shape"] == "apc") else "FAIL"
        write_json(args.output / "summary.json", summary)
        return summary


def agent_config(args, runner, *, execute: bool):
    return runner.ReplayConfig(
        dataset_root=args.dataset,
        output_dir=args.output / "replay" if execute else args.output.parent / "unused-replay",
        protocol_audit=args.protocol,
        api_base=endpoint(args.base_url),
        model=args.model,
        mode="windows1024",
        max_inflight=2,
        session_limit=2,
        rounds_per_session=2,
        request_limit=4,
        max_tokens=args.max_tokens,
        output_budget="original",
        pacing="none",
        dp_policy="default",
        cache_policy="production",
        api_key_file=None,
        record_events=True,
        request_timeout_s=args.timeout_seconds,
        metrics_url=endpoint(args.base_url, api=False) + "/metrics",
        execute=execute,
        cohort_manifest_path=args.cohort,
    )


def make_agent_plan(args, dataset, runner):
    config = agent_config(args, runner, execute=False)
    plan = runner.plan_replay(config)
    source = dataset.ReplayDataset(args.dataset, args.protocol)
    reference = []
    sessions = []
    for run in plan["manifest"]["runs"]:
        turns = source.turns(run["episode_id"])[run["round_start"]:run["round_end"]]
        tokens = [turn["reference_usage"].get("prompt_tokens") for turn in turns]
        if not all(type(value) is int and value > 0 for value in tokens):
            raise ValueError("Selected source turn lacks reference prompt usage")
        reference.extend(tokens)
        sessions.append({
            "task_id": run["task_id"],
            "episode_id": run["episode_id"],
            "round_start": run["round_start"],
            "round_end": run["round_end"],
            "reference_prompt_tokens": tokens,
        })
    plan.update({
        "schema": SCHEMA,
        "kind": "agent_replay_plan",
        "status": "PLAN_ONLY_NO_HTTP",
        "source_glm_plan_schema": "glm53f.deepswe-paired-replay-plan.v1",
        "qwen_model": args.model,
        "qwen_seed": args.seed,
        "qwen_max_tokens_cap": args.max_tokens,
        "qwen_sampling": {
            "temperature": 0,
            "top_p": 1,
            "tool_choice": "auto",
            "natural_stop": True,
            "ignore_eos": False,
            "min_tokens": None,
        },
        "template_kwargs": {},
        "selected_sessions": sessions,
        "selected_reference": {
            "sessions": len(sessions),
            "rounds": len(reference),
            "concurrency": 2,
            "input_tokens": sum(reference),
            "by_turn": reference,
            "basis": "Original DeepSeek reference usage, not Qwen tokenization or measured Qwen usage.",
        },
        "dataset_ref": file_ref(args.cohort),
        "source_cohort_sha256": sha256_file(args.cohort),
        "source_dataset_root": str(args.dataset.resolve()),
        "protocol_ref": file_ref(args.protocol),
        "replay_vendor": str(args.replay_vendor.resolve()),
        "replay_vendor_sha256": replay_vendor_hashes(args.replay_vendor),
        "source_script_sha256": sha256_file(Path(__file__).resolve()),
        "scope": "Four complete recorded-history chat requests from two sessions; no tools execute, no Wazero score, no closed-loop task claim.",
    })
    return config, plan


async def run_agent(args):
    httpx, dataset, runner, _, replay_metrics, vendor_hashes = load_replay(args.replay_vendor)
    _, plan = make_agent_plan(args, dataset, runner)
    if vendor_hashes != plan["replay_vendor_sha256"]:
        raise ValueError("Replay source changed while planning")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(args.output / "plan.json", {**plan, "status": "EXECUTE_AGAINST_EXISTING_SERVICE"})
    config = agent_config(args, runner, execute=True)
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=4)
    driver_error = None
    replay_summary = None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout_seconds),
        limits=limits,
        trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0),
    ) as client:
        model_check = await preflight(httpx, client, config.api_base, args.model)
        collector = MetricCollector(
            httpx, replay_metrics, client, config.metrics_url, args.output, args.sample_seconds
        )
        monitor = asyncio.create_task(collector.run())
        while not collector.samples:
            await asyncio.sleep(0.01)
        initial = collector.samples[0]
        if aggregate(initial, "vllm:num_requests_running") != 0 or aggregate(initial, "vllm:num_requests_waiting") != 0:
            collector.stop.set()
            await monitor
            collector.close()
            raise ValueError("Agent replay requires an idle existing service")
        try:
            replay_summary = await runner.run_replay(
                config,
                payload_transform=lambda payload, context: qwen_chat_payload(
                    payload, model=args.model, seed=args.seed, max_tokens=args.max_tokens
                ),
            )
        except Exception as error:
            driver_error = {"exception_type": type(error).__name__, "stage": "agent_replay"}
        drained = await collector.drain()
        await collector.scrape("after")
        collector.stop.set()
        await monitor
        collector.close()
    request_path = args.output / "replay" / "requests.jsonl"
    rows = read_jsonl(request_path) if request_path.is_file() else []
    token_events = []
    for path in sorted((args.output / "replay" / "events").glob("request-*.jsonl.gz")):
        ordinal = int(path.stem.split("-")[1].split(".")[0])
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line in source:
                event = json.loads(line)
                parsed = event.get("parsed") or {}
                count = sum(len(choice.get("token_ids") or []) for choice in parsed.get("choices") or [])
                if count:
                    token_events.append({
                        "request_ordinal": ordinal,
                        "received_at": event["received_at"],
                        "token_count": count,
                    })
    summary = request_summary(rows, wall_seconds=(replay_summary or {}).get("replay_wall_seconds"))
    samples = collector.samples
    summary.update({
        "schema": SCHEMA,
        "kind": "agent_replay_result",
        "plan_sha256": sha256_file(args.output / "plan.json"),
        "model_preflight": model_check,
        "offered_concurrency": 2,
        "drained": drained,
        "driver_error": driver_error,
        "collector_errors": collector.errors,
        "replay_summary": replay_summary,
        "metric_deltas": metric_deltas(samples[0], samples[-1]),
        "sampling_window": reconcile_steady_window(
            steady_window(samples, 2, minimum_seconds=args.min_steady_seconds), token_events
        ),
        "cached_tokens_by_request": [
            ((row.get("client", {}).get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            for row in rows
        ],
        "source_reference_input_tokens": plan["selected_reference"]["input_tokens"],
        "quality_scope": "Performance and API/tool-format replay only; no P2P/F2P or task-quality score is inferred.",
        "raw_evidence": {
            "requests": "replay/requests.jsonl",
            "events": "replay/events/request-*.jsonl.gz",
            "runner_metrics": "replay/metrics-*.prom.gz",
            "periodic_metrics": "metrics-samples.jsonl",
            "raw_metrics": "metrics-raw.jsonl.gz",
        },
    })
    summary["engine_rates"] = engine_rates(summary["metric_deltas"])
    accounting = (
        len(rows) == 4
        and summary["successful"] == 4
        and summary["tokens"]["usage_complete"]
        and all(
            (row["client"].get("token_id_diagnostics") or {}).get("matches_completion_usage") is True
            for row in rows
        )
    )
    summary["checks"] = {
        "four_complete_recorded_history_requests": accounting,
        "same_service_process": summary["metric_deltas"]["process_identity"]["status"] == "same",
        "no_driver_or_collector_error": driver_error is None and not collector.errors,
        "drained": drained,
    }
    summary["status"] = "PASS_REPLAY" if all(summary["checks"].values()) else "FAIL"
    write_json(args.output / "summary.json", summary)
    return summary


async def run_collector(args):
    httpx, _, _, _, replay_metrics, vendor_hashes = load_replay(args.replay_vendor)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(args.output / "plan.json", {
        "schema": SCHEMA,
        "kind": "metrics_collection_plan",
        "status": "COLLECT_ONLY_NO_MODEL_REQUEST",
        "metrics_url": endpoint(args.base_url, api=False) + "/metrics",
        "duration_seconds": args.duration_seconds,
        "sample_seconds": args.sample_seconds,
        "replay_vendor_sha256": vendor_hashes,
    })
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(15), trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0),
    ) as client:
        collector = MetricCollector(
            httpx, replay_metrics, client,
            endpoint(args.base_url, api=False) + "/metrics",
            args.output, args.sample_seconds,
        )
        monitor = asyncio.create_task(collector.run())
        await asyncio.sleep(args.duration_seconds)
        collector.stop.set()
        await monitor
        await collector.scrape("after")
        collector.close()
    result = {
        "schema": SCHEMA,
        "kind": "metrics_collection_result",
        "status": "OBSERVED" if not collector.errors else "INCOMPLETE",
        "samples": len(collector.samples),
        "collector_errors": collector.errors,
        "model_requests_issued": 0,
        "note": "Collection alone is not pressure or performance evidence.",
    }
    write_json(args.output / "summary.json", result)
    return result


PRESSURE_CAPACITY_SCHEMA = "kitepond.qwen38-pressure-capacity.v1"
PRESSURE_PHASES = ("cold", "fill", "revisit", "probe")
PRESSURE_REQUIRED_COUNTERS = (
    "prompt_tokens",
    "generation_tokens",
    "preemptions",
    "apc_queries_tokens",
    "apc_hits_tokens",
    "external_apc_hits_tokens",
    "mtp_drafts",
    "mtp_draft_tokens",
    "mtp_accepted_tokens",
    "vllm:hisparse_cache_hits_total",
    "vllm:hisparse_cache_misses_total",
    "vllm:hisparse_host_to_device_bytes_total",
    "vllm:hisparse_device_to_host_bytes_total",
)
H2D_COUNTERS = ("vllm:hisparse_host_to_device_bytes_total", "vllm:hisparse_h2d_bytes_total")
D2H_COUNTERS = ("vllm:hisparse_device_to_host_bytes_total", "vllm:hisparse_d2h_bytes_total")


def pressure_plan_identity(plan: dict) -> str:
    return digest_json({
        "schema": plan.get("schema"),
        "kind": plan.get("kind"),
        "measured_inputs": plan.get("measured_inputs"),
        "derived": plan.get("derived"),
        "request_contract": plan.get("request_contract"),
        "capacity_evidence_sha256": (plan.get("capacity_evidence") or {}).get("sha256"),
    })


def pressure_capacity_evidence(path: Path | None, measured: dict) -> tuple[dict | None, dict | None]:
    if path is None:
        return None, None
    reference = file_ref(path)
    document = json.loads(path.read_bytes())
    required = {
        "gpu_hot_blocks_per_rank", "host_logical_blocks", "block_tokens", "dcp",
        "gdn_state_slots", "max_num_seqs",
    }
    if (
        not isinstance(document, dict)
        or document.get("schema") != PRESSURE_CAPACITY_SCHEMA
        or document.get("status") != "OBSERVED"
        or not isinstance(document.get("observed_at"), str)
        or not document["observed_at"]
        or not isinstance(document.get("measured_inputs"), dict)
        or not required <= document["measured_inputs"].keys()
        or any(document["measured_inputs"][key] != measured[key] for key in required)
    ):
        raise ValueError("Pressure capacity evidence is not an exact observed match for the plan")
    return reference, document


def pressure_plan(args) -> dict:
    positive = (
        args.gpu_hot_blocks_per_rank,
        args.host_logical_blocks,
        args.block_tokens,
        args.concurrency,
        args.gdn_state_slots,
        args.max_num_seqs,
        args.output_tokens,
        args.revisit_output_tokens,
        args.dcp,
    )
    if any(type(value) is not int or value <= 0 for value in positive):
        raise ValueError("Measured pressure capacities and output budgets must be positive integers")
    if args.dcp not in (1, 4):
        raise ValueError("This acceptance line supports DCP1 and DCP4 plans")
    if args.concurrency > args.max_num_seqs or args.concurrency + 1 > args.gdn_state_slots:
        raise ValueError("Declared scheduler or GDN slots cannot sustain the pressure cohort plus reserve")
    measured = {
        "gpu_hot_blocks_per_rank": args.gpu_hot_blocks_per_rank,
        "host_logical_blocks": args.host_logical_blocks,
        "block_tokens": args.block_tokens,
        "dcp": args.dcp,
        "gdn_state_slots": args.gdn_state_slots,
        "max_num_seqs": args.max_num_seqs,
    }
    evidence_ref, _ = pressure_capacity_evidence(args.capacity_evidence, measured)
    gpu_tokens = args.gpu_hot_blocks_per_rank * args.block_tokens * args.dcp
    host_tokens = args.host_logical_blocks * args.block_tokens
    mtp_tail = 3
    per_request_context = math.ceil(gpu_tokens * args.oversubscription / args.concurrency)
    input_tokens = max(args.block_tokens, per_request_context - args.output_tokens - mtp_tail)
    input_tokens = math.ceil(input_tokens / args.block_tokens) * args.block_tokens
    active_tokens = args.concurrency * (input_tokens + args.output_tokens + mtp_tail)
    peak_unique_tokens = 2 * active_tokens
    host_reserve = args.concurrency * (args.revisit_output_tokens + mtp_tail) + 2 * args.block_tokens
    feasible = (
        active_tokens > gpu_tokens
        and peak_unique_tokens + host_reserve <= host_tokens
    )
    derived = {
        "gpu_logical_hot_tokens_upper_bound": gpu_tokens,
        "host_logical_tokens": host_tokens,
        "concurrency": args.concurrency,
        "requests_per_cold_fill_revisit_stage": args.concurrency,
        "input_tokens_each": input_tokens,
        "output_tokens_each": args.output_tokens,
        "revisit_output_tokens_each": args.revisit_output_tokens,
        "mtp_tail_tokens_each": mtp_tail,
        "active_tokens_with_output_and_mtp": active_tokens,
        "peak_cold_plus_fill_tokens_with_output_and_mtp": peak_unique_tokens,
        "host_reserve_tokens": host_reserve,
        "oversubscription_vs_gpu_hot": active_tokens / gpu_tokens,
        "stages": ["cold", "fill", "revisit", "probe"],
        "feasible": feasible,
    }
    request_contract = {
        "base_url": endpoint(args.base_url, api=False),
        "model": args.model,
        "seed": args.seed,
        "token_id_min": args.token_id_min,
        "token_id_max": args.token_id_max,
        "probe_output_tokens": args.revisit_output_tokens,
    }
    plan = {
        "schema": SCHEMA,
        "kind": "pressure_plan",
        "status": "PLAN_FEASIBLE_NO_RESULTS" if feasible else "PLAN_INSUFFICIENT_MEASURED_CAPACITY",
        "execute_supported": feasible and evidence_ref is not None,
        "measurement_status": "OBSERVED" if evidence_ref is not None else "UNATTESTED",
        "reason": "Execution requires an exact observed capacity receipt and pressure-run --execute. No result is created by pressure-plan or collect.",
        "measured_inputs": measured,
        "derived": derived,
        "request_contract": request_contract,
        "capacity_evidence": evidence_ref,
        "required_observations": [
            "actual admission width and engine running/waiting gauges",
            "per-stage attributable D2H/H2D bytes, hit/miss, APC, MTP and graph counters",
            "positive H2D on the exact cold prompt+salt revisit after disjoint fill",
            "zero local APC hit and zero API cached_tokens on the changed-first-token/new-salt probe",
            "drained leases, pins and pages after the final request",
        ],
        "collector": (
            f"python {Path(__file__).resolve()} collect --execute "
            f"--base-url {args.base_url} --output RUN_DIR/pressure-metrics "
            f"--duration-seconds {args.duration_seconds} --sample-seconds {args.sample_seconds}"
        ),
    }
    plan["plan_identity_sha256"] = pressure_plan_identity(plan)
    return plan


def validate_pressure_plan(plan: dict) -> dict:
    required_derived = {
        "concurrency", "input_tokens_each", "output_tokens_each", "revisit_output_tokens_each",
        "gpu_logical_hot_tokens_upper_bound", "host_logical_tokens",
        "active_tokens_with_output_and_mtp", "peak_cold_plus_fill_tokens_with_output_and_mtp",
        "host_reserve_tokens", "feasible",
    }
    required_contract = {"base_url", "model", "seed", "token_id_min", "token_id_max", "probe_output_tokens"}
    if (
        plan.get("schema") != SCHEMA
        or plan.get("kind") != "pressure_plan"
        or plan.get("status") != "PLAN_FEASIBLE_NO_RESULTS"
        or plan.get("execute_supported") is not True
        or plan.get("measurement_status") != "OBSERVED"
        or not required_derived <= (plan.get("derived") or {}).keys()
        or not required_contract <= (plan.get("request_contract") or {}).keys()
        or plan.get("plan_identity_sha256") != pressure_plan_identity(plan)
    ):
        raise ValueError("pressure-run requires a complete, observed, executable pressure plan")
    measured = plan["measured_inputs"]
    derived = plan["derived"]
    contract = plan["request_contract"]
    positive = [*measured.values(), *(
        derived[key] for key in (
            "concurrency", "input_tokens_each", "output_tokens_each", "revisit_output_tokens_each",
            "host_reserve_tokens",
        )
    ), contract["probe_output_tokens"]]
    if any(type(value) is not int or value <= 0 for value in positive):
        raise ValueError("Pressure plan contains an invalid capacity or token budget")
    if (
        derived["feasible"] is not True
        or derived["concurrency"] > measured["max_num_seqs"]
        or derived["concurrency"] + 1 > measured["gdn_state_slots"]
        or derived["active_tokens_with_output_and_mtp"] <= derived["gpu_logical_hot_tokens_upper_bound"]
        or derived["peak_cold_plus_fill_tokens_with_output_and_mtp"] + derived["host_reserve_tokens"] > derived["host_logical_tokens"]
        or contract["probe_output_tokens"] != derived["revisit_output_tokens_each"]
    ):
        raise ValueError("Pressure plan no longer proves its capacity and scheduler invariants")
    evidence = plan.get("capacity_evidence") or {}
    if not isinstance(evidence.get("path"), str) or not isinstance(evidence.get("sha256"), str):
        raise ValueError("Pressure plan lacks its observed capacity evidence reference")
    evidence_path = Path(evidence["path"])
    if sha256_file(evidence_path) != evidence["sha256"]:
        raise ValueError("Pressure capacity evidence hash changed")
    pressure_capacity_evidence(evidence_path, measured)
    endpoint(contract["base_url"], api=False)
    if not isinstance(contract["model"], str) or not contract["model"].strip():
        raise ValueError("Pressure plan has no served model identity")
    if not 0 <= contract["token_id_min"] < contract["token_id_max"]:
        raise ValueError("Pressure plan has an invalid token ID range")
    return plan


def pressure_input_manifest(plan: dict) -> list[dict]:
    derived = plan["derived"]
    contract = plan["request_contract"]
    count = derived["concurrency"]
    prompts = {}
    used_first_tokens = set()
    for phase in ("cold", "fill"):
        for ordinal in range(count):
            prompt = synthetic_prompt(
                contract["seed"], f"pressure-{phase}", ordinal,
                derived["input_tokens_each"], contract["token_id_min"], contract["token_id_max"],
            )
            candidate = prompt[0]
            while candidate in used_first_tokens:
                candidate += 1
                if candidate > contract["token_id_max"]:
                    candidate = contract["token_id_min"]
            prompt[0] = candidate
            used_first_tokens.add(candidate)
            prompts[phase, ordinal] = prompt
    probe_prompt = prompts["cold", 0].copy()
    candidate = probe_prompt[0]
    while candidate in used_first_tokens:
        candidate += 1
        if candidate > contract["token_id_max"]:
            candidate = contract["token_id_min"]
    probe_prompt[0] = candidate
    rows = []
    for phase in PRESSURE_PHASES:
        for ordinal in range(1 if phase == "probe" else count):
            if phase == "probe":
                prompt = probe_prompt
                salt = digest_bytes(f"pressure-probe:{contract['seed']}".encode())
                output_tokens = contract["probe_output_tokens"]
                source_ordinal = 0
            else:
                source_phase = "cold" if phase == "revisit" else phase
                source_ordinal = ordinal
                prompt = prompts[source_phase, source_ordinal]
                salt = digest_bytes(f"pressure:{contract['seed']}:{source_phase}:{source_ordinal}".encode())
                output_tokens = (
                    derived["revisit_output_tokens_each"] if phase == "revisit"
                    else derived["output_tokens_each"]
                )
            rows.append({
                "phase": phase,
                "source_ordinal": source_ordinal,
                "request_ordinal": len(rows),
                "prompt": prompt,
                "prompt_sha256": digest_json(prompt),
                "prompt_tokens": len(prompt),
                "cache_salt": salt,
                "output_tokens": output_tokens,
            })
    validate_pressure_inputs(rows, count)
    return rows


def validate_pressure_inputs(rows: list[dict], count: int) -> bool:
    by_phase = {
        phase: sorted(
            (row for row in rows if row["phase"] == phase),
            key=lambda row: row["source_ordinal"],
        )
        for phase in PRESSURE_PHASES
    }
    if any(len(by_phase[phase]) != (1 if phase == "probe" else count) for phase in PRESSURE_PHASES):
        raise ValueError("Pressure phase request counts differ from the plan")
    first_tokens = set()
    for phase in ("cold", "fill"):
        for row in by_phase[phase]:
            if row["prompt"][0] in first_tokens or len(row["prompt"]) == 0:
                raise ValueError("Cold and fill prompts do not have disjoint first tokens")
            first_tokens.add(row["prompt"][0])
            if row["prompt_sha256"] != digest_json(row["prompt"]):
                raise ValueError("Pressure prompt hash mismatch")
    for cold, revisit in zip(by_phase["cold"], by_phase["revisit"], strict=True):
        if (
            cold["source_ordinal"] != revisit["source_ordinal"]
            or cold["prompt"] != revisit["prompt"]
            or cold["prompt_sha256"] != revisit["prompt_sha256"]
            or cold["cache_salt"] != revisit["cache_salt"]
        ):
            raise ValueError("Revisit does not exactly match the cold prompt and salt")
    probe = by_phase["probe"][0]
    if (
        probe["prompt"][0] in first_tokens
        or probe["cache_salt"] == by_phase["cold"][0]["cache_salt"]
        or probe["prompt"] == by_phase["cold"][0]["prompt"]
    ):
        raise ValueError("Zero-hit probe did not change both the first token and salt")
    return True


def pressure_input_hash(rows: list[dict]) -> str:
    return digest_json([{key: value for key, value in row.items() if key != "prompt"} for row in rows])


def pressure_counter(deltas: dict, names) -> dict:
    counters = deltas.get("counters", {})
    rows = [counters[name] for name in names if name in counters]
    observed = next((row for row in rows if row.get("status") == "observed"), None)
    if observed is not None:
        return {
            "status": "observed",
            "delta": observed["delta"],
            "metrics": {name: counters[name] for name in names if name in counters},
        }
    return {
        "status": "incomplete" if rows else "missing",
        "delta": None,
        "metrics": {name: counters[name] for name in names if name in counters},
    }


def pressure_verdict(stages: dict, *, inputs_aligned: bool, drained: bool, driver_error=None) -> dict:
    missing_phases = [phase for phase in PRESSURE_PHASES if phase not in stages]
    requests_ok = not missing_phases and all(
        stages[phase]["request_accounting"] for phase in PRESSURE_PHASES
    )
    processes = [
        stages[phase]["metric_deltas"]["process_identity"]["status"]
        for phase in PRESSURE_PHASES if phase in stages
    ]
    same_process = (
        not missing_phases and len(processes) == len(PRESSURE_PHASES)
        and all(status == "same" for status in processes)
    )
    coverage = {}
    for phase in PRESSURE_PHASES:
        if phase not in stages:
            coverage[phase] = "missing_phase"
            continue
        counters = stages[phase]["metric_deltas"].get("counters", {})
        missing = [
            name for name in PRESSURE_REQUIRED_COUNTERS
            if name not in counters or counters[name].get("status") != "observed"
        ]
        if not stages[phase].get("prompt_id_accounting", False):
            missing.append("prompt_token_ids")
        if not stages[phase].get("engine_token_accounting", False):
            missing.append("engine_token_accounting")
        if phase != "probe" and not any(
            "graph" in name.lower() and name.endswith("_total") for name in counters
        ):
            missing.append("graph_counters")
        coverage[phase] = "observed" if not missing else "incomplete:" + ",".join(missing)
    attributable = all(value == "observed" for value in coverage.values())
    revisit_h2d = (
        pressure_counter(stages["revisit"]["metric_deltas"], H2D_COUNTERS)
        if "revisit" in stages else {"status": "missing", "delta": None}
    )
    if "probe" in stages:
        local_apc = pressure_counter(stages["probe"]["metric_deltas"], ("apc_hits_tokens",))
        external_apc = pressure_counter(stages["probe"]["metric_deltas"], ("external_apc_hits_tokens",))
        both_observed = local_apc["status"] == external_apc["status"] == "observed"
        probe_apc = {
            "status": "observed" if both_observed else "incomplete",
            "delta": local_apc["delta"] + external_apc["delta"] if both_observed else None,
            "local": local_apc,
            "external": external_apc,
        }
    else:
        probe_apc = {"status": "missing", "delta": None}
    probe_cached = (
        stages["probe"]["cached_tokens"] if "probe" in stages else []
    )
    probe_hit = (
        probe_apc.get("delta") not in (None, 0)
        or any(type(value) is int and value != 0 for value in probe_cached)
    )
    probe_unknown = (
        probe_apc.get("delta") is None
        or len(probe_cached) != 1
        or any(value is None for value in probe_cached)
    )
    d2h = {
        phase: pressure_counter(stages[phase]["metric_deltas"], D2H_COUNTERS)
        for phase in ("cold", "fill") if phase in stages
    }
    revisit_miss = (
        pressure_counter(stages["revisit"]["metric_deltas"], ("vllm:hisparse_cache_misses_total",))
        if "revisit" in stages else {"status": "missing", "delta": None}
    )
    supporting = {
        "pre_revisit_d2h": d2h,
        "revisit_miss": revisit_miss,
        "d2h_and_miss_observed": (
            any(row.get("delta", 0) > 0 for row in d2h.values() if row.get("delta") is not None)
            and revisit_miss.get("delta") is not None and revisit_miss["delta"] > 0
        ),
    }
    checks = {
        "requests_and_usage": requests_ok,
        "input_prompt_and_salt_alignment": inputs_aligned,
        "drained_between_and_after_stages": drained,
        "same_service_process": same_process,
        "attributable_stage_counters": attributable,
        "revisit_positive_h2d": revisit_h2d.get("delta") is not None and revisit_h2d["delta"] > 0,
        "zero_hit_probe": not probe_hit and not probe_unknown and probe_apc.get("delta") == 0,
    }
    failed_driver = driver_error is not None and driver_error.get("status") != "INCOMPLETE"
    hard_failure = (
        failed_driver
        or (driver_error is None and (not requests_ok or not inputs_aligned))
        or (not drained and (driver_error is None or driver_error.get("status") != "INCOMPLETE"))
        or probe_hit
    )
    status = "FAIL" if hard_failure else "PASS_PRESSURE" if all(checks.values()) else "INCOMPLETE"
    return {
        "status": status,
        "checks": checks,
        "stage_counter_coverage": coverage,
        "revisit_h2d": revisit_h2d,
        "probe_apc_hits": probe_apc,
        "probe_cached_tokens": probe_cached,
        "supporting_evidence": supporting,
        "driver_error": driver_error,
    }


class PressureIncomplete(Exception):
    pass


def pressure_service(plan: dict, args) -> dict:
    service = plan["request_contract"]
    base_url = endpoint(service["base_url"], api=False)
    expected_base = getattr(args, "base_url", None)
    expected_model = getattr(args, "model", None)
    if expected_base is not None and endpoint(expected_base, api=False) != base_url:
        raise ValueError("Runtime base URL differs from the pressure plan")
    if expected_model is not None and expected_model != service["model"]:
        raise ValueError("Runtime model differs from the pressure plan")
    return {"base_url": base_url, "model": service["model"]}


def pressure_execution_plan(args) -> tuple[dict, list[dict], dict]:
    raw = args.plan.read_bytes()
    plan = validate_pressure_plan(json.loads(raw))
    rows = pressure_input_manifest(plan)
    service = pressure_service(plan, args)
    input_sha256 = pressure_input_hash(rows)
    execution = {
        "schema": SCHEMA,
        "kind": "pressure_execution_plan",
        "status": "PLAN_ONLY_NO_HTTP",
        "source_plan_file_sha256": digest_bytes(raw),
        "plan_identity_sha256": plan["plan_identity_sha256"],
        "input_sha256": input_sha256,
        "source_pressure_plan": plan,
        "service": service,
        "request_count": len(rows),
        "phase_request_counts": {
            phase: sum(row["phase"] == phase for row in rows) for phase in PRESSURE_PHASES
        },
        "sample_seconds": args.sample_seconds,
        "min_steady_seconds": args.min_steady_seconds,
        "timeout_seconds": args.timeout_seconds,
        "result_table": "pressure_only_not_normal_pool",
    }
    return plan, rows, execution


def pressure_gauges(samples: list[dict], start: float, stop: float) -> dict:
    result = {}
    for name, key in (
        ("vllm:num_requests_running", "running"),
        ("vllm:num_requests_waiting", "waiting"),
    ):
        values = [
            aggregate(sample, name)
            for sample in samples
            if start <= sample["monotonic"] <= stop and sample.get("status") == "ok"
        ]
        values = [value for value in values if value is not None]
        result[key] = {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "samples": len(values),
        }
    return result


async def run_pressure(args):
    source_plan, inputs, execution = pressure_execution_plan(args)
    httpx, _, _, replay_client, replay_metrics, vendor_hashes = load_replay(args.replay_vendor)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / "events").mkdir()
    (args.output / "requests").mkdir()
    plan_bytes = args.plan.read_bytes()
    if digest_bytes(plan_bytes) != execution["source_plan_file_sha256"]:
        raise ValueError("Pressure plan changed while opening the execution directory")
    with (args.output / "pressure-plan.json").open("xb") as target:
        target.write(plan_bytes)
    evidence_path = Path(source_plan["capacity_evidence"]["path"])
    evidence_bytes = evidence_path.read_bytes()
    if digest_bytes(evidence_bytes) != source_plan["capacity_evidence"]["sha256"]:
        raise ValueError("Pressure capacity evidence changed while opening the execution directory")
    with (args.output / "capacity-evidence.json").open("xb") as target:
        target.write(evidence_bytes)
    write_json(args.output / "input-manifest.json", {
        "schema": SCHEMA,
        "kind": "pressure_input_manifest",
        "input_sha256": execution["input_sha256"],
        "requests": [{key: value for key, value in row.items() if key != "prompt"} for row in inputs],
    })
    write_json(args.output / "plan.json", {
        **execution,
        "status": "EXECUTE_AGAINST_EXISTING_SERVICE",
        "replay_vendor_sha256": vendor_hashes,
        "acceptance_tool_sha256": sha256_file(Path(__file__).resolve()),
    })
    base_url = endpoint(execution["service"]["base_url"])
    model = execution["service"]["model"]
    contract = source_plan["request_contract"]
    count = source_plan["derived"]["concurrency"]
    limits = httpx.Limits(max_connections=count + 4, max_keepalive_connections=count + 4)
    request_rows = []
    token_events = []
    stages = {}
    stage_drains = []
    driver_error = None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout_seconds),
        limits=limits,
        trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0),
    ) as client:
        model_check = await preflight(httpx, client, base_url, model)
        collector = MetricCollector(
            httpx, replay_metrics, client,
            endpoint(execution["service"]["base_url"], api=False) + "/metrics",
            args.output,
            args.sample_seconds,
        )
        monitor = asyncio.create_task(collector.run())
        while not collector.samples:
            await asyncio.sleep(0.01)
        initial = collector.samples[0]
        semaphore = asyncio.Semaphore(count)

        async def one(item: dict):
            phase = item["phase"]
            ordinal = item["request_ordinal"]
            queued = time.perf_counter()
            async with semaphore:
                queue_end = time.perf_counter()
                payload = completion_payload(
                    model, item["prompt"], item["output_tokens"], contract["seed"], item["cache_salt"],
                )
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
                stem = f"{phase}-{ordinal:04d}"
                with gzip.open(args.output / "requests" / f"{stem}.json.gz", "xb") as target:
                    target.write(body)
                event_raw = os.fdopen(os.open(
                    args.output / "events" / f"{stem}.jsonl.gz",
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                ), "wb")
                event_file = gzip.GzipFile(fileobj=event_raw, mode="wb", filename="", mtime=0)
                ids = []

                def on_event(event):
                    event_file.write(json.dumps(event, ensure_ascii=False, allow_nan=False).encode() + b"\n")
                    parsed = event.get("parsed") or {}
                    count_ids = 0
                    for choice in parsed.get("choices") or []:
                        values = choice.get("token_ids") or []
                        ids.extend(values)
                        count_ids += len(values)
                    if count_ids:
                        token_events.append({
                            "phase": phase,
                            "request_ordinal": ordinal,
                            "received_at": event["received_at"],
                            "token_count": count_ids,
                        })

                try:
                    result = await replay_client.stream_request(
                        client, base_url + "/completions", payload, on_event=on_event
                    )
                finally:
                    event_file.close()
                    event_raw.close()
                row = {
                    **{key: value for key, value in item.items() if key != "prompt"},
                    "request_body_sha256": digest_bytes(body),
                    "client_queue_s": queue_end - queued,
                    "generated_token_ids": len(ids),
                    "client": result,
                }
                request_rows.append(row)
                with (args.output / "requests.jsonl").open("a", encoding="utf-8") as target:
                    target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                return row

        async def run_phase(phase: str):
            before = await collector.scrape(f"{phase}-before")
            if before.get("status") != "ok":
                raise PressureIncomplete(f"{phase} baseline metrics are unavailable")
            if aggregate(before, "vllm:num_requests_running") != 0 or aggregate(before, "vllm:num_requests_waiting") != 0:
                raise ValueError(f"{phase} did not start from a drained scheduler")
            phase_inputs = [row for row in inputs if row["phase"] == phase]
            await asyncio.gather(*(one(row) for row in phase_inputs))
            drained = await collector.drain()
            stage_drains.append(drained)
            after = await collector.scrape(f"{phase}-after")
            phase_rows = [row for row in request_rows if row["phase"] == phase]
            summary = request_summary(phase_rows)
            deltas = metric_deltas(before, after)
            expected_input = sum(row["prompt_tokens"] for row in phase_inputs)
            expected_output = sum(row["output_tokens"] for row in phase_inputs)
            expected_requests = len(phase_inputs)
            accounting = (
                len(phase_rows) == expected_requests
                and summary["successful"] == expected_requests
                and summary["tokens"]["input"] == expected_input
                and summary["tokens"]["output"] == expected_output
                and all(
                    row["generated_token_ids"] == row["output_tokens"]
                    and (row["client"].get("token_id_diagnostics") or {}).get("matches_completion_usage") is True
                    for row in phase_rows
                )
            )
            prompt_delta = deltas["counters"].get("prompt_tokens", {})
            generation_delta = deltas["counters"].get("generation_tokens", {})
            engine_accounting = (
                prompt_delta.get("status") == "observed"
                and generation_delta.get("status") == "observed"
                and prompt_delta.get("delta") == expected_input
                and generation_delta.get("delta") == expected_output
            )
            prompt_id_accounting = all(
                (row["client"].get("token_id_diagnostics") or {}).get("prompt_token_id_count")
                == row["prompt_tokens"]
                for row in phase_rows
            )
            ordered_rows = sorted(phase_rows, key=lambda row: row["request_ordinal"])
            cached = [
                ((row["client"].get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                for row in ordered_rows
            ]
            stage_events = [row for row in token_events if row["phase"] == phase]
            stages[phase] = {
                "result_table": "pressure",
                "request_summary": summary,
                "request_accounting": accounting,
                "prompt_id_accounting": prompt_id_accounting,
                "engine_token_accounting": engine_accounting,
                "cached_tokens": cached,
                "drained": drained,
                "metric_deltas": deltas,
                "engine_rates": engine_rates(deltas),
                "running_waiting": pressure_gauges(
                    collector.samples, before["monotonic"], after["monotonic"]
                ),
                "sampling_window": reconcile_steady_window(
                    steady_window(
                        [sample for sample in collector.samples if before["monotonic"] <= sample["monotonic"] <= after["monotonic"]],
                        count if phase != "probe" else 1,
                        minimum_seconds=args.min_steady_seconds,
                    ),
                    stage_events,
                ),
                "before": f"{phase}-before.prom",
                "after": f"{phase}-after.prom",
            }

        try:
            if initial.get("status") != "ok":
                raise PressureIncomplete("Initial process identity and scheduler metrics are unavailable")
            if aggregate(initial, "vllm:num_requests_running") != 0 or aggregate(initial, "vllm:num_requests_waiting") != 0:
                raise ValueError("Pressure execution requires an idle existing service")
            for phase in PRESSURE_PHASES:
                await run_phase(phase)
        except PressureIncomplete as error:
            driver_error = {"status": "INCOMPLETE", "reason": str(error)}
        except Exception as error:
            driver_error = {"status": "FAIL", "exception_type": type(error).__name__}
        finally:
            final_drained = await collector.drain()
            stage_drains.append(final_drained)
            await collector.scrape("after")
            collector.stop.set()
            await monitor
            collector.close()
    inputs_aligned = validate_pressure_inputs(inputs, count)
    if collector.errors and driver_error is None:
        driver_error = {
            "status": "INCOMPLETE",
            "reason": "metrics collector errors",
            "errors": collector.errors,
        }
    verdict = pressure_verdict(
        stages,
        inputs_aligned=inputs_aligned,
        drained=bool(stage_drains) and all(stage_drains),
        driver_error=driver_error,
    )
    summary = request_summary(request_rows)
    summary.update({
        "schema": SCHEMA,
        "kind": "pressure_result",
        "result_table": "pressure_only_not_normal_pool",
        "status": verdict["status"],
        "plan_identity_sha256": execution["plan_identity_sha256"],
        "source_plan_file_sha256": execution["source_plan_file_sha256"],
        "input_sha256": execution["input_sha256"],
        "model_preflight": model_check,
        "model": model,
        "stages": stages,
        "verdict": verdict,
        "collector_errors": collector.errors,
        "metric_deltas": metric_deltas(collector.samples[0], collector.samples[-1]),
        "raw_evidence": {
            "source_plan": "pressure-plan.json",
            "capacity_evidence": "capacity-evidence.json",
            "execution_plan": "plan.json",
            "input_manifest": "input-manifest.json",
            "requests": "requests.jsonl",
            "request_bodies": "requests/{phase}-{ordinal}.json.gz",
            "events": "events/{phase}-{ordinal}.jsonl.gz",
            "metrics": "metrics-samples.jsonl",
            "raw_metrics": "metrics-raw.jsonl.gz",
            "stage_boundaries": "{cold,fill,revisit,probe}-{before,after}.prom",
        },
    })
    write_json(args.output / "summary.json", summary)
    return summary


def rebuild_summary(args):
    rows = read_jsonl(args.run_dir / "requests.jsonl")
    samples = read_jsonl(args.run_dir / "metrics-samples.jsonl")
    token_events = []
    for path in sorted((args.run_dir / "events").glob("request-*.jsonl.gz")):
        ordinal = int(path.stem.split("-")[1].split(".")[0])
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line in source:
                event = json.loads(line)
                count = sum(
                    len(choice.get("token_ids") or [])
                    for choice in (event.get("parsed") or {}).get("choices") or []
                )
                if count:
                    token_events.append({
                        "request_ordinal": ordinal,
                        "received_at": event["received_at"],
                        "token_count": count,
                    })
    deltas = metric_deltas(samples[0] if samples else None, samples[-1] if samples else None)
    result = request_summary(rows)
    result.update({
        "schema": SCHEMA,
        "kind": "offline_reduced_result",
        "source_run": str(args.run_dir.resolve()),
        "metric_deltas": deltas,
        "engine_rates": engine_rates(deltas),
        "sampling_window": reconcile_steady_window(
            steady_window(samples, args.concurrency, minimum_seconds=args.min_steady_seconds),
            token_events,
        ),
    })
    write_json(args.output, result)
    return result


def parser():
    value = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = value.add_subparsers(dest="command", required=True)

    def common(command, *, output=True):
        command.add_argument("--base-url", default=DEFAULT_BASE_URL)
        command.add_argument("--replay-vendor", type=Path)
        command.add_argument("--sample-seconds", type=float, default=0.2)
        command.add_argument("--min-steady-seconds", type=float, default=5.0)
        command.add_argument("--timeout-seconds", type=float, default=900)
        if output:
            command.add_argument("--output", type=Path, required=True)

    for name in ("bench", "agent", "collect"):
        command = sub.add_parser(name)
        common(command)
        command.add_argument("--execute", action="store_true", help="Permit fixed HTTP requests; plan mode is the default")
        if name in ("bench", "agent"):
            command.add_argument("--model", default=DEFAULT_MODEL)
            command.add_argument("--seed", type=int, default=DEFAULT_SEED)
        if name == "bench":
            command.add_argument(
                "--shape",
                choices=("accuracy", "page-boundary", "smoke", "prefill", "decode", "apc"),
                required=True,
            )
            command.add_argument("--token-id-min", type=int, default=1000)
            command.add_argument("--token-id-max", type=int, default=30000)
        elif name == "agent":
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--cohort", type=Path, required=True)
            command.add_argument("--protocol", type=Path, required=True)
            command.add_argument("--max-tokens", type=int, default=256)
        else:
            command.add_argument("--duration-seconds", type=float, default=1800)

    prompt_score = sub.add_parser("prompt-score")
    prompt_score.add_argument("--shape", choices=tuple(PROMPT_SCORE_COUNTS), required=True)
    prompt_score.add_argument("--base-url", default=DEFAULT_BASE_URL)
    prompt_score.add_argument("--model", default=DEFAULT_MODEL)
    prompt_score.add_argument("--timeout-seconds", type=float, default=900)
    prompt_score.add_argument("--output", type=Path, required=True)
    prompt_score.add_argument("--execute", action="store_true", help="Permit fixed HTTP requests; plan mode is the default")

    pressure = sub.add_parser("pressure-plan")
    pressure.add_argument("--output", type=Path, required=True)
    pressure.add_argument("--base-url", default=DEFAULT_BASE_URL)
    pressure.add_argument("--model", default=DEFAULT_MODEL)
    pressure.add_argument("--seed", type=int, default=DEFAULT_SEED)
    pressure.add_argument("--token-id-min", type=int, default=1000)
    pressure.add_argument("--token-id-max", type=int, default=30000)
    pressure.add_argument("--gpu-hot-blocks-per-rank", type=int, required=True)
    pressure.add_argument("--host-logical-blocks", type=int, required=True)
    pressure.add_argument("--block-tokens", type=int, required=True)
    pressure.add_argument("--dcp", type=int, choices=(1, 4), required=True)
    pressure.add_argument("--gdn-state-slots", type=int, required=True)
    pressure.add_argument("--max-num-seqs", type=int, required=True)
    pressure.add_argument("--concurrency", type=int, default=16)
    pressure.add_argument("--output-tokens", type=int, default=1024)
    pressure.add_argument("--revisit-output-tokens", type=int, default=32)
    pressure.add_argument("--oversubscription", type=float, default=1.25)
    pressure.add_argument("--duration-seconds", type=float, default=300)
    pressure.add_argument("--sample-seconds", type=float, default=0.2)
    pressure.add_argument("--capacity-evidence", type=Path)

    pressure_run = sub.add_parser("pressure-run")
    pressure_run.add_argument("--plan", type=Path, required=True)
    pressure_run.add_argument("--output", type=Path, required=True)
    pressure_run.add_argument("--execute", action="store_true", help="Permit fixed HTTP requests; plan mode is the default")
    pressure_run.add_argument("--base-url")
    pressure_run.add_argument("--model")
    pressure_run.add_argument("--replay-vendor", type=Path)
    pressure_run.add_argument("--sample-seconds", type=float, default=0.2)
    pressure_run.add_argument("--min-steady-seconds", type=float, default=5.0)
    pressure_run.add_argument("--timeout-seconds", type=float, default=900)

    reduce = sub.add_parser("summarize")
    reduce.add_argument("--run-dir", type=Path, required=True)
    reduce.add_argument("--output", type=Path, required=True)
    reduce.add_argument("--concurrency", type=int, required=True)
    reduce.add_argument("--min-steady-seconds", type=float, default=5.0)
    return value


def validate_args(args):
    if getattr(args, "sample_seconds", None) is not None and not 0.1 <= args.sample_seconds <= 5:
        raise ValueError("sample-seconds must be between 0.1 and 5")
    if getattr(args, "min_steady_seconds", None) is not None and args.min_steady_seconds < 1:
        raise ValueError("min-steady-seconds must be at least one second")
    if getattr(args, "timeout_seconds", None) is not None and args.timeout_seconds <= 0:
        raise ValueError("timeout-seconds must be positive")
    if getattr(args, "token_id_min", None) is not None:
        if not 0 <= args.token_id_min < args.token_id_max:
            raise ValueError("Invalid synthetic token ID range")
    if getattr(args, "duration_seconds", None) is not None and args.duration_seconds <= 0:
        raise ValueError("duration-seconds must be positive")
    if args.command == "agent" and args.max_tokens <= 0:
        raise ValueError("max-tokens must be positive")
    if args.command == "pressure-plan" and (
        not math.isfinite(args.oversubscription) or args.oversubscription <= 1
    ):
        raise ValueError("Pressure oversubscription must be finite and exceed one")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    if args.command == "prompt-score":
        if args.execute:
            result = asyncio.run(run_prompt_score(args))
        else:
            result = prompt_score_plan(args)
            write_json(args.output, result)
    elif args.command == "pressure-plan":
        result = pressure_plan(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    elif args.command == "pressure-run":
        if args.execute:
            result = asyncio.run(run_pressure(args))
        else:
            _, _, result = pressure_execution_plan(args)
            write_json(args.output, result)
    elif args.command == "summarize":
        result = rebuild_summary(args)
    elif args.command == "bench":
        if args.execute:
            result = asyncio.run(run_bench(args))
        else:
            result = bench_plan(args)
            write_json(args.output, result)
    elif args.command == "agent":
        if args.execute:
            result = asyncio.run(run_agent(args))
        else:
            _, dataset, runner, _, _, _ = load_replay(args.replay_vendor)
            _, result = make_agent_plan(args, dataset, runner)
            write_json(args.output, result)
    else:
        if not args.execute:
            result = {
                "schema": SCHEMA,
                "kind": "metrics_collection_plan",
                "status": "PLAN_ONLY_NO_HTTP",
                "base_url": endpoint(args.base_url, api=False),
                "duration_seconds": args.duration_seconds,
                "sample_seconds": args.sample_seconds,
            }
            write_json(args.output, result)
        else:
            result = asyncio.run(run_collector(args))
    print(json.dumps({
        "status": result.get("status"),
        "kind": result.get("kind"),
        "requests": result.get("requests", result.get("resolved_request_limit")),
        "successful": result.get("successful"),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if result.get("status") not in ("FAIL", "INCOMPLETE", "PLAN_INSUFFICIENT_MEASURED_CAPACITY") else 2


if __name__ == "__main__":
    raise SystemExit(main())
