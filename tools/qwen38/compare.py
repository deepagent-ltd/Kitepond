#!/usr/bin/env python3
"""Compare fixed Qwen responses; expose numerical differences for explicit review."""

import argparse
import gzip
import json
import math
from pathlib import Path
import sys


SCHEMA = "kitepond.qwen38-response-comparison.v1"


def write_json(path, value):
    with path.open("xb") as target:
        target.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def choice_logprobs(choice, count):
    value = choice.get("logprobs")
    if value is None:
        return [None] * count
    if not isinstance(value, dict) or not isinstance(value.get("top_logprobs"), list):
        raise ValueError("Malformed completion logprobs")
    if len(value["top_logprobs"]) != count:
        raise ValueError("Logprob and returned token counts differ inside an SSE event")
    rows = []
    for index in range(count):
        row = {"top_logprobs": [value["top_logprobs"][index]]}
        for name in ("text_offset", "token_logprobs", "tokens"):
            if name in value:
                if not isinstance(value[name], list) or len(value[name]) != count:
                    raise ValueError(f"Logprob field {name} does not align with returned tokens")
                row[name] = [value[name][index]]
        rows.append(row)
    return rows


def read_case(directory):
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary.get("status") != "PASS":
        raise ValueError(f"Only a complete passing request case can be compared: {directory}")
    rows = {}
    with (directory / "requests.jsonl").open() as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                rows[row["request_ordinal"]] = row
    result = {}
    for ordinal, row in sorted(rows.items()):
        with gzip.open(directory / "requests" / f"request-{ordinal:04d}.json.gz", "rt") as source:
            body = json.load(source)
        ids = []
        distributions = []
        with gzip.open(directory / "events" / f"request-{ordinal:04d}.jsonl.gz", "rt") as source:
            for line in source:
                event = json.loads(line)
                for choice in (event.get("parsed") or {}).get("choices") or []:
                    values = choice.get("token_ids") or []
                    ids.extend(values)
                    distributions.extend(choice_logprobs(choice, len(values)))
        usage = (row.get("client") or {}).get("usage") or {}
        if not ids or usage.get("completion_tokens") != len(ids):
            raise ValueError(f"Response token ledger is incomplete for request {ordinal}")
        if not isinstance(body.get("prompt"), list):
            raise ValueError("Response comparison requires explicit completion prompt token IDs")
        result[ordinal] = {"body": body, "ids": ids, "logprobs": distributions}
    if not result:
        raise ValueError(f"No responses in {directory}")
    return result


def top_k_evidence(value):
    if not isinstance(value, dict):
        return None
    top = value.get("top_logprobs")
    if not isinstance(top, list) or not top or not all(isinstance(row, dict) for row in top):
        return None
    ordered = [(token, score) for row in top for token, score in row.items()]
    if len(ordered) < 2 or not all(
        type(score) in (int, float) and math.isfinite(score) for _, score in ordered
    ):
        return None
    ordered.sort(key=lambda row: row[1], reverse=True)
    return {
        "top_logprobs": top,
        "top2_margin_logprob": ordered[0][1] - ordered[1][1],
        "observation_scope": "Top-k only; not a full-vocabulary cross-entropy comparison",
    }


def pair(reference, candidate, *, require_same_prompt):
    rows = []
    if set(reference) != set(candidate):
        raise ValueError("The cases have different request ordinals")
    for ordinal in sorted(reference):
        old, new = reference[ordinal], candidate[ordinal]
        if require_same_prompt and old["body"].get("prompt") != new["body"].get("prompt"):
            raise ValueError(f"Request {ordinal} has different input token IDs")
        if old["ids"] == new["ids"]:
            rows.append({"request_ordinal": ordinal, "exact_match": True, "compared_tokens": len(old["ids"])})
            continue
        shared_prompt = 0
        for left, right in zip(old["body"]["prompt"], new["body"]["prompt"]):
            if left != right:
                break
            shared_prompt += 1
        index = next((i for i, (a, b) in enumerate(zip(old["ids"], new["ids"])) if a != b), None)
        if index is None:
            index = min(len(old["ids"]), len(new["ids"]))
        rows.append({
            "request_ordinal": ordinal,
            "exact_match": False,
            "shared_prompt_tokens": shared_prompt,
            "first_divergence_zero_based": index,
            "reference_token_id": old["ids"][index] if index < len(old["ids"]) else None,
            "candidate_token_id": new["ids"][index] if index < len(new["ids"]) else None,
            "reference_top_k": top_k_evidence(old["logprobs"][index] if index < len(old["ids"]) else None),
            "candidate_top_k": top_k_evidence(new["logprobs"][index] if index < len(new["ids"]) else None),
        })
    differences = [row for row in rows if not row["exact_match"]]
    return {
        "requests": len(rows),
        "exact_match_requests": len(rows) - len(differences),
        "first_divergences": differences,
        "top2_margin_complete_for_all_divergences": all(
            row["reference_top_k"] is not None and row["candidate_top_k"] is not None
            for row in differences
        ),
        "rows": rows,
    }


def compare(reference, baseline, candidate):
    spread = pair(reference, baseline, require_same_prompt=True)
    changed = pair(reference, candidate, require_same_prompt=True)
    exact = (
        spread["exact_match_requests"] == spread["requests"]
        and changed["exact_match_requests"] == changed["requests"]
    )
    return {
        "schema": SCHEMA,
        "status": "PASS_EXACT_MATCH" if exact else "REVIEW_REQUIRED_NUMERIC_DIFFERENCES",
        "baseline_repeat_spread": spread,
        "candidate_against_reference": changed,
        "interpretation": "Exact token equality is a sufficient structural check, not a general model-quality score. Every first divergence needs top-2-margin/LSE/backend-shape review before claiming numerical equivalence.",
    }


PROMPT_SCORE_COLLECTION_SCHEMA = "kitepond.qwen38-prompt-score.v1"
PROMPT_SCORE_COMPARISON_SCHEMA = "kitepond.qwen38-prompt-score-comparison.v1"


def validated_prompt_score_row(row):
    if not isinstance(row, dict) or row.get("status") != "COLLECTED":
        raise ValueError("Prompt-score comparison requires successfully collected request rows")
    ordinal = row.get("request_ordinal")
    input_ids = row.get("input_token_ids")
    prompt_ids = row.get("prompt_token_ids")
    if (
        type(ordinal) is not int
        or not isinstance(row.get("cache_salt"), str)
        or not row["cache_salt"]
        or not isinstance(input_ids, list)
        or not input_ids
        or any(type(token_id) is not int for token_id in input_ids)
        or not isinstance(prompt_ids, list)
        or prompt_ids != input_ids
    ):
        raise ValueError("Prompt-score input, salt and returned prompt token IDs must be complete")
    scores = row.get("prompt_scores")
    if not isinstance(scores, list) or len(scores) != len(prompt_ids):
        raise ValueError(f"Prompt-score request {ordinal} does not have complete token coverage")
    normalized = []
    for index, (score, token_id) in enumerate(zip(scores, prompt_ids, strict=True)):
        if score is None:
            if index != 0:
                raise ValueError(f"Prompt-score request {ordinal} token {index} is missing")
            normalized.append(None)
            continue
        if (
            not isinstance(score, dict)
            or score.get("token_id") != token_id
            or type(score.get("token_id")) is not int
            or not isinstance(score.get("decoded_token"), str)
            or type(score.get("logprob")) not in (int, float)
            or not math.isfinite(score["logprob"])
        ):
            raise ValueError(f"Prompt-score request {ordinal} token {index} is malformed or non-finite")
        normalized.append({
            "token_id": score["token_id"],
            "decoded_token": score["decoded_token"],
            "logprob": score["logprob"],
        })
    collected = sum(score is not None for score in normalized)
    if (
        row.get("collected_logprobs", collected) != collected
        or row.get("input_tokens", len(input_ids)) != len(input_ids)
    ):
        raise ValueError(f"Prompt-score request {ordinal} counts do not match its observations")
    return {
        "request_ordinal": ordinal,
        "status": "COLLECTED",
        "input_tokens": len(input_ids),
        "cache_salt": row["cache_salt"],
        "input_token_ids": input_ids,
        "prompt_token_ids": prompt_ids,
        "prompt_scores": normalized,
        "collected_logprobs": collected,
    }


def read_prompt_score_case(directory):
    summary = json.loads((directory / "summary.json").read_bytes())
    count = summary.get("requests")
    if (
        summary.get("schema") != PROMPT_SCORE_COLLECTION_SCHEMA
        or summary.get("kind") != "prompt_score_collection_result"
        or summary.get("status") != "PASS_PROMPT_SCORE_COLLECTION"
        or summary.get("shape") not in ("accuracy", "page-boundary")
        or not isinstance(summary.get("model"), str)
        or not summary["model"]
        or type(summary.get("seed")) is not int
        or type(count) is not int
        or count <= 0
        or summary.get("collected_requests") != count
        or summary.get("failed_requests") != 0
    ):
        raise ValueError(f"Only a complete fixed prompt-score collection can be compared: {directory}")
    rows = {}
    with (directory / "requests.jsonl").open() as source:
        for line in source:
            if line.strip():
                row = validated_prompt_score_row(json.loads(line))
                ordinal = row["request_ordinal"]
                if ordinal in rows:
                    raise ValueError(f"Duplicate prompt-score request ordinal {ordinal}")
                rows[ordinal] = row
    if set(rows) != set(range(count)):
        raise ValueError(f"Prompt-score request ordinals are incomplete in {directory}")
    return {
        "shape": summary["shape"],
        "model": summary["model"],
        "seed": summary["seed"],
        "requests": rows,
    }


def prompt_score_pair(reference, candidate):
    old_rows, new_rows = reference["requests"], candidate["requests"]
    if set(old_rows) != set(new_rows):
        raise ValueError("The prompt-score cases have different request ordinals")
    rows = []
    first_divergences = []
    numeric_deltas = []
    compared_logprobs = 0
    for ordinal in sorted(old_rows):
        old = validated_prompt_score_row(old_rows[ordinal])
        new = validated_prompt_score_row(new_rows[ordinal])
        if old["cache_salt"] != new["cache_salt"]:
            raise ValueError(f"Prompt-score request {ordinal} has a different fixed cache_salt")
        if (
            old["input_token_ids"] != new["input_token_ids"]
            or old["prompt_token_ids"] != new["prompt_token_ids"]
        ):
            raise ValueError(f"Prompt-score request {ordinal} has different input/prompt token IDs")
        differences = []
        request_compared = 0
        for index, (left, right) in enumerate(zip(old["prompt_scores"], new["prompt_scores"], strict=True)):
            if left is None and right is None:
                continue
            compared_logprobs += 1
            request_compared += 1
            if (
                left is not None
                and right is not None
                and left["logprob"] == right["logprob"]
            ):
                continue
            left_value = left["logprob"] if left is not None else None
            right_value = right["logprob"] if right is not None else None
            delta = abs(right_value - left_value) if left_value is not None and right_value is not None else None
            if delta is not None:
                numeric_deltas.append(delta)
            differences.append({
                "request_ordinal": ordinal,
                "first_divergence_zero_based": index,
                "token_id": old["prompt_token_ids"][index],
                "reference_token_id": old["prompt_token_ids"][index],
                "candidate_token_id": new["prompt_token_ids"][index],
                "reference_logprob": left_value,
                "candidate_logprob": right_value,
                "abs_delta": delta,
            })
        deltas = [row["abs_delta"] for row in differences if row["abs_delta"] is not None]
        rows.append({
            "request_ordinal": ordinal,
            "exact_match": not differences,
            "compared_tokens": len(old["prompt_token_ids"]),
            "compared_logprobs": request_compared,
            "differing_tokens": len(differences),
            "max_abs_delta": max(deltas) if deltas else (None if differences else 0.0),
            "first_divergence_zero_based": differences[0]["first_divergence_zero_based"] if differences else None,
        })
        if differences:
            first_divergences.append(differences[0])
    differing_tokens = sum(row["differing_tokens"] for row in rows)
    return {
        "requests": len(rows),
        "exact_match_requests": sum(row["exact_match"] for row in rows),
        "compared_logprobs": compared_logprobs,
        "differing_tokens": differing_tokens,
        "max_abs_delta": max(numeric_deltas) if numeric_deltas else (None if differing_tokens else 0.0),
        "first_divergence": first_divergences[0] if first_divergences else None,
        "first_divergences": first_divergences,
        "rows": rows,
    }


def compare_prompt_scores(reference, baseline, candidate):
    cases = (reference, baseline, candidate)
    if any(
        (case["shape"], case["model"], case["seed"])
        != (reference["shape"], reference["model"], reference["seed"])
        for case in cases[1:]
    ):
        raise ValueError("Prompt-score cases must use the same fixed shape, model and seed")
    pairs = {
        "OFF-A/OFF-B": prompt_score_pair(reference, baseline),
        "OFF-A/ON": prompt_score_pair(reference, candidate),
        "OFF-B/ON": prompt_score_pair(baseline, candidate),
    }
    exact = all(pair["differing_tokens"] == 0 for pair in pairs.values())
    return {
        "schema": PROMPT_SCORE_COMPARISON_SCHEMA,
        "kind": "prompt_score_comparison",
        "status": "PASS_EXACT_MATCH" if exact else "REVIEW_REQUIRED_NUMERIC_DIFFERENCES",
        "shape": reference["shape"],
        "model": reference["model"],
        "seed": reference["seed"],
        "requests": len(reference["requests"]),
        "pairs": pairs,
        "interpretation": "Strict logprob equality only, with no tolerance or automatic equivalence. Differences require numerical/backend review; this is not a model accuracy verdict. No full-vocabulary LSE is inferred from truncated top-k output.",
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    prompt_score = bool(argv and argv[0] == "prompt-score")
    if prompt_score:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if prompt_score:
        result = compare_prompt_scores(*(
            read_prompt_score_case(path)
            for path in (args.reference, args.baseline, args.candidate)
        ))
        write_json(args.output, result)
        print(json.dumps({
            "status": result["status"],
            "pairs": {
                name: {
                    "differing_tokens": pair["differing_tokens"],
                    "max_abs_delta": pair["max_abs_delta"],
                }
                for name, pair in result["pairs"].items()
            },
            "requests": result["requests"],
            "output": str(args.output),
        }, indent=2))
    else:
        result = compare(*(read_case(path) for path in (args.reference, args.baseline, args.candidate)))
        write_json(args.output, result)
        print(json.dumps({
            "status": result["status"],
            "baseline_exact": result["baseline_repeat_spread"]["exact_match_requests"],
            "candidate_exact": result["candidate_against_reference"]["exact_match_requests"],
            "requests": result["candidate_against_reference"]["requests"],
            "output": str(args.output),
        }, indent=2))
    return 0 if result["status"] == "PASS_EXACT_MATCH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
