import argparse
import asyncio
import contextlib
import copy
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "qwen38"
sys.path.insert(0, str(TOOLS))

import acceptance
import compare
import summarize


def client(start, end, *, tokens=3):
    return {
        "ok": True,
        "request_start": start,
        "end": end,
        "ttft_s": 0.25,
        "visible_ttft_s": 0.3,
        "tpot_s": 0.1,
        "e2el_s": end - start,
        "usage": {
            "prompt_tokens": 8,
            "completion_tokens": tokens,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "token_id_diagnostics": {
            "burst_sizes": [1] * tokens,
            "inter_burst_intervals_s": [0.1] * (tokens - 1),
            "matches_completion_usage": True,
        },
    }


def sample(now, running, generation, *, prompt=1024, waiting=0, preemptions=0):
    rows = [
        ("vllm:num_requests_running", running),
        ("vllm:num_requests_waiting", waiting),
        ("vllm:generation_tokens_total", generation),
        ("vllm:prompt_tokens_total", prompt),
        ("vllm:num_preemptions_total", preemptions),
    ]
    return {
        "status": "ok",
        "monotonic": now,
        "series": [
            {"name": name, "labels": {"engine": "0"}, "value": value}
            for name, value in rows
        ],
    }


class AcceptancePlanTests(unittest.TestCase):
    def test_replay_inputs_are_operator_supplied(self):
        args = acceptance.parser().parse_args([
            "agent", "--output", "agent-plan.json", "--replay-vendor", "vendor",
            "--dataset", "dataset", "--cohort", "cohort.json",
            "--protocol", "protocol.json",
        ])
        self.assertEqual(args.replay_vendor, Path("vendor"))
        self.assertEqual(args.dataset, Path("dataset"))
        self.assertEqual(args.cohort, Path("cohort.json"))
        self.assertEqual(args.protocol, Path("protocol.json"))
        with self.assertRaisesRegex(ValueError, "--replay-vendor"):
            acceptance.load_replay(None)

    def test_replay_vendor_validates_external_source_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            vendor = Path(directory)
            package = vendor / "deepswe_replay"
            package.mkdir()
            expected = {}
            for name in acceptance.REPLAY_VENDOR_FILES:
                path = package / name
                path.write_text(f"# fixture {name}\n", encoding="utf-8")
                expected[name] = acceptance.sha256_file(path)
            (vendor / "replay-vendor.sha256.json").write_text(json.dumps(expected))
            self.assertEqual(acceptance.replay_vendor_hashes(vendor), expected)
            (package / "runner.py").write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hash mismatch: runner.py"):
                acceptance.replay_vendor_hashes(vendor)

    def test_cold_shapes_and_deterministic_unique_prompts(self):
        for shape, expected in (
            ("prefill", (8192, 1, 32, 32)),
            ("decode", (8192, 1024, 32, 32)),
        ):
            args = argparse.Namespace(
                shape=shape, seed=20261201, model="qwen3.8-flash-next",
                base_url="http://127.0.0.1:18230", token_id_min=1000, token_id_max=30000,
            )
            plan = acceptance.bench_plan(args)
            self.assertEqual(
                (plan["input_tokens_each_initial"], plan["output_tokens_each_exact"],
                 plan["offered_concurrency"], plan["requests"]),
                expected,
            )
            self.assertEqual(len(set(plan["prompt_sha256"])), 32)
            self.assertEqual(plan["status"], "PLAN_ONLY_NO_HTTP")
            self.assertNotIn("actual_output_tokens", plan)

    def test_qwen_payload_preserves_history_and_rejects_redaction(self):
        payload = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "a"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "reason"},
                        {"type": "text", "text": "answer"},
                    ],
                    "tool_calls": [{
                        "id": "call1", "type": "function",
                        "function": {"name": "bash", "arguments": {"cmd": "true"}},
                    }],
                },
                {"role": "tool", "tool_call_id": "call1", "content": "ok"},
            ],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        }
        result = acceptance.qwen_chat_payload(payload, model="qwen", seed=7, max_tokens=32)
        self.assertEqual(result["messages"][1]["content"], "answer")
        self.assertEqual(result["messages"][1]["reasoning_content"], "reason")
        self.assertEqual(result["messages"][1]["tool_calls"][0]["function"]["arguments"], '{"cmd":"true"}')
        self.assertEqual(result["seed"], 7)
        self.assertEqual(result["temperature"], 0)
        self.assertNotIn("ignore_eos", result)
        payload["messages"][1]["content"] = [{"type": "redacted_thinking", "data": "x"}]
        with self.assertRaisesRegex(ValueError, "not silently dropped"):
            acceptance.qwen_chat_payload(payload, model="qwen", seed=7, max_tokens=32)


def prompt_score_response(payload):
    prompt = payload["prompt"]
    return {
        "id": "cmpl-fixed-prompt",
        "object": "text_completion",
        "created": 1,
        "model": payload["model"],
        "choices": [{
            "index": 0,
            "text": "",
            "logprobs": None,
            "finish_reason": "length",
            "stop_reason": None,
            "token_ids": [271],
            "prompt_token_ids": prompt.copy(),
            "prompt_logprobs": [
                None,
                *[
                    {
                        str(token_id): {
                            "logprob": -0.125 - index * 0.000001,
                            "rank": 1,
                            "decoded_token": f"token:{token_id}",
                        }
                    }
                    for index, token_id in enumerate(prompt[1:], start=1)
                ],
            ],
        }],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": 1,
            "total_tokens": len(prompt) + 1,
        },
    }


class FakeResponse:
    def __init__(self, body):
        self.content = json.dumps(body, allow_nan=False).encode()

    def raise_for_status(self):
        return None


class FakePromptScoreTransport:
    def __init__(self, mutator=None):
        self.calls = []
        self.raw_responses = []
        self.active = 0
        self.peak_active = 0
        self.mutator = mutator

    async def post(self, url, *, content, headers, follow_redirects):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(0)
            payload = json.loads(content)
            body = prompt_score_response(payload)
            if self.mutator is not None:
                self.mutator(body, len(self.calls))
            response = FakeResponse(body)
            self.calls.append({
                "url": url,
                "payload": payload,
                "headers": headers,
                "follow_redirects": follow_redirects,
            })
            self.raw_responses.append(response.content)
            return response
        finally:
            self.active -= 1


class PromptScoreTests(unittest.TestCase):
    def args(self, output, shape="page-boundary"):
        return argparse.Namespace(
            shape=shape,
            seed=20261201,
            model="qwen3.8-flash-next",
            base_url="http://127.0.0.1:18230",
            token_id_min=1000,
            token_id_max=30000,
            timeout_seconds=900,
            output=output,
        )

    def test_plan_only_cli_is_fixed_and_never_loads_http(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            with mock.patch.object(
                acceptance, "load_pinned_httpx",
                side_effect=AssertionError("plan-only must not initialize HTTP"),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    status = acceptance.main([
                        "prompt-score", "--shape", "page-boundary", "--output", str(output),
                    ])
            self.assertEqual(status, 0)
            plan = json.loads(output.read_bytes())
            self.assertEqual(plan["status"], "PLAN_ONLY_NO_HTTP")
            self.assertEqual(plan["requests"], 8)
            self.assertEqual(
                plan["input_token_counts"],
                [63, 64, 65, 4095, 4096, 4097, 8191, 8192],
            )
            self.assertEqual(plan["offered_concurrency"], 1)
            self.assertEqual(plan["timeout_seconds"], 900)
            self.assertEqual(plan["pinned_httpx"], "0.28.1")
            self.assertEqual(plan["request_contract"], {
                "echo": True,
                "max_tokens": 0,
                "prompt_logprobs": 0,
                "stream": False,
                "temperature": 0,
                "top_p": 1,
                "seed": 20261201,
                "return_token_ids": True,
                "add_special_tokens": False,
            })
            self.assertFalse(plan["prefix_cache_policy"]["manual_cache_clear_required"])
            self.assertIn(acceptance.QWEN_STOCK_COMMIT, plan["prefix_cache_policy"]["basis"])
            protocol = plan["protocol_basis"]
            self.assertIn("choices[0]", protocol["constraint"])
            contract = protocol["echo_max_tokens_zero_contract"]
            self.assertEqual(contract["choice_text"], "")
            self.assertEqual(contract["internal_token_count"], 1)
            self.assertEqual(contract["finish_reasons"], ["length", "stop"])
            self.assertIn("natural EOS", contract["finish_reason_contract"])
            self.assertIn("total_tokens=prompt_tokens+1", contract["accounting"])
            self.assertEqual(len(plan["request_manifest"]), 8)
            self.assertEqual(len(set(row["cache_salt"] for row in plan["request_manifest"])), 8)
            public = self.args(Path(directory) / "unused")
            public.base_url = "http://8.8.8.8:18230"
            with self.assertRaisesRegex(ValueError, "Public endpoints"):
                acceptance.prompt_score_plan(public)

    def test_accuracy_reuses_fixed_prompt_and_cache_salt_derivation(self):
        rows = acceptance.prompt_score_manifest(self.args(Path("unused"), "accuracy"))
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row["input_tokens"] == 8192 for row in rows))
        self.assertEqual(len(set(row["source_prompt_sha256"] for row in rows)), 8)
        first = rows[0]
        self.assertEqual(
            first["cache_salt"],
            acceptance.digest_bytes(b"cache:20261201:accuracy:0"),
        )
        self.assertEqual(first["payload"], {
            "model": "qwen3.8-flash-next",
            "prompt": first["prompt"],
            "echo": True,
            "max_tokens": 0,
            "prompt_logprobs": 0,
            "stream": False,
            "temperature": 0,
            "top_p": 1,
            "seed": 20261201,
            "return_token_ids": True,
            "add_special_tokens": False,
            "cache_salt": first["cache_salt"],
        })
        self.assertNotIn("logprobs", first["payload"])
        self.assertNotIn("min_tokens", first["payload"])
        for field, value in (("seed", 7), ("token_id_min", 999), ("token_id_max", 30001)):
            with self.subTest(field=field):
                nonfixed = self.args(Path("unused"), "accuracy")
                setattr(nonfixed, field, value)
                with self.assertRaisesRegex(ValueError, "inputs are fixed"):
                    acceptance.prompt_score_manifest(nonfixed)

    def test_response_schema_is_normalized_without_zero_filling(self):
        input_ids = [1000, 13164]
        payload = acceptance.prompt_score_payload("qwen", input_ids, 7, "salt")
        body = prompt_score_response(payload)
        choice = body["choices"][0]
        choice["prompt_logprobs"][1] = {
            "13164": {
                "logprob": -17.830516815185547,
                "rank": 196770,
                "decoded_token": " philosoph",
            }
        }
        self.assertNotIn("prompt_token_ids", body)
        self.assertNotIn("prompt_logprobs", body)
        self.assertEqual(choice["text"], "")
        self.assertEqual(choice["token_ids"], [271])
        self.assertEqual(choice["finish_reason"], "length")
        observed = acceptance.validate_prompt_score_response(
            body, model="qwen", input_token_ids=input_ids, ordinal=3,
        )
        self.assertIsNone(observed["prompt_scores"][0])
        self.assertEqual(observed["prompt_scores"][1], {
            "token_id": 13164,
            "decoded_token": " philosoph",
            "logprob": -17.830516815185547,
        })
        self.assertEqual(observed["usage"], {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_tokens": 3,
        })
        choice["prompt_logprobs"][0] = {
            "1000": {"logprob": -2.0, "decoded_token": "token:1000"}
        }
        observed = acceptance.validate_prompt_score_response(
            body, model="qwen", input_token_ids=input_ids
        )
        self.assertEqual(observed["prompt_scores"][0]["logprob"], -2.0)

    def test_natural_eos_stop_for_single_internal_token_is_accepted(self):
        input_ids = [1000, 13164]
        body = prompt_score_response(acceptance.prompt_score_payload("qwen", input_ids, 7, "salt"))
        choice = body["choices"][0]
        choice.update(finish_reason="stop", stop_reason=None, token_ids=[248046])
        observed = acceptance.validate_prompt_score_response(
            body, model="qwen", input_token_ids=input_ids, ordinal=4,
        )
        self.assertEqual(observed["prompt_token_ids"], input_ids)
        self.assertEqual(len(observed["prompt_scores"]), len(input_ids))
        self.assertEqual(choice["text"], "")
        self.assertEqual(choice["stop_reason"], None)
        self.assertEqual(observed["usage"]["completion_tokens"], 1)
        self.assertEqual(observed["usage"]["total_tokens"], len(input_ids) + 1)

        choice["stop_reason"] = 248046
        acceptance.validate_prompt_score_response(body, model="qwen", input_token_ids=input_ids)
        choice["stop_reason"] = 271
        with self.assertRaisesRegex(ValueError, "stop token identity"):
            acceptance.validate_prompt_score_response(body, model="qwen", input_token_ids=input_ids)
        choice.update(finish_reason="length", stop_reason=248046)
        with self.assertRaisesRegex(ValueError, "unexpected stop reason"):
            acceptance.validate_prompt_score_response(body, model="qwen", input_token_ids=input_ids)

    def test_missing_mismatched_and_non_finite_responses_are_rejected(self):
        payload = acceptance.prompt_score_payload("qwen", [10, 11, 12], 7, "salt")
        original = prompt_score_response(payload)
        mutations = {
            "model": lambda body: body.update(model="other"),
            "prompt IDs": lambda body: body["choices"][0]["prompt_token_ids"].__setitem__(1, 99),
            "top-level IDs fallback": lambda body: body.update(
                prompt_token_ids=body["choices"][0].pop("prompt_token_ids")
            ),
            "usage missing": lambda body: body["usage"].pop("prompt_tokens"),
            "unexpected completion usage": lambda body: body["usage"].update(completion_tokens=2),
            "wrong total usage": lambda body: body["usage"].update(total_tokens=3),
            "non-empty echo text": lambda body: body["choices"][0].update(text="unexpected"),
            "missing returned token": lambda body: body["choices"][0].pop("token_ids"),
            "wrong returned token count": lambda body: body["choices"][0].update(token_ids=[]),
            "wrong finish reason": lambda body: body["choices"][0].update(finish_reason="content_filter"),
            "inconsistent stop reason": lambda body: body["choices"][0].update(
                finish_reason="stop", stop_reason=248046
            ),
            "logprobs missing": lambda body: body["choices"][0].pop("prompt_logprobs"),
            "logprobs short": lambda body: body["choices"][0]["prompt_logprobs"].pop(),
            "later null": lambda body: body["choices"][0]["prompt_logprobs"].__setitem__(1, None),
            "wrong score token": lambda body: body["choices"][0]["prompt_logprobs"].__setitem__(
                1, {"99": {"logprob": -1.0, "decoded_token": "token:99"}}
            ),
            "decoded token missing": lambda body: body["choices"][0]["prompt_logprobs"][1]["11"].pop("decoded_token"),
            "nan": lambda body: body["choices"][0]["prompt_logprobs"][1]["11"].update(logprob=float("nan")),
            "infinity": lambda body: body["choices"][0]["prompt_logprobs"][1]["11"].update(logprob=float("inf")),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                body = copy.deepcopy(original)
                mutate(body)
                with self.assertRaises(ValueError):
                    acceptance.validate_prompt_score_response(
                        body, model="qwen", input_token_ids=[10, 11, 12]
                    )

    def test_async_fake_transport_collects_complete_serial_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(Path(directory) / "run")
            transport = FakePromptScoreTransport()
            summary = asyncio.run(acceptance.run_prompt_score(args, client=transport))
            counts = acceptance.PROMPT_SCORE_COUNTS["page-boundary"]
            self.assertEqual(summary["status"], "PASS_PROMPT_SCORE_COLLECTION")
            self.assertEqual(summary["collected_requests"], 8)
            self.assertEqual(summary["failed_requests"], 0)
            self.assertEqual(summary["input_tokens_collected"], sum(counts))
            self.assertEqual(summary["prompt_logprobs_collected"], sum(counts) - 8)
            self.assertEqual(len(transport.calls), 8)
            self.assertEqual(transport.peak_active, 1)
            self.assertTrue(all(
                call["url"] == "http://127.0.0.1:18230/v1/completions"
                and call["follow_redirects"] is False
                for call in transport.calls
            ))
            with (args.output / "requests.jsonl").open() as source:
                rows = [json.loads(line) for line in source]
            self.assertEqual([row["request_ordinal"] for row in rows], list(range(8)))
            for ordinal, (row, count) in enumerate(zip(rows, counts, strict=True)):
                self.assertEqual(row["status"], "COLLECTED")
                self.assertEqual(len(row["prompt_token_ids"]), count)
                self.assertEqual(len(row["prompt_scores"]), count)
                self.assertEqual(row["collected_logprobs"], count - 1)
                with gzip.open(
                    args.output / "responses" / f"response-{ordinal:04d}.json.gz", "rb"
                ) as source:
                    self.assertEqual(source.read(), transport.raw_responses[ordinal])
                self.assertEqual(
                    row["actual_prompt_token_ids_sha256"],
                    acceptance.digest_json(row["prompt_token_ids"]),
                )
            self.assertEqual(len(summary["actual_hashes"]["response_sha256"]), 8)
            plan = json.loads((args.output / "plan.json").read_bytes())
            self.assertEqual(plan["status"], "EXECUTE_AGAINST_EXISTING_SERVICE")
            collected_case = compare.read_prompt_score_case(args.output)
            self.assertEqual(len(collected_case["requests"]), 8)

    def test_async_collection_preserves_raw_response_and_rejects_missing_score(self):
        def drop_score(body, ordinal):
            if ordinal == 0:
                body["choices"][0]["prompt_logprobs"][1] = None

        with tempfile.TemporaryDirectory() as directory:
            args = self.args(Path(directory) / "run")
            transport = FakePromptScoreTransport(drop_score)
            summary = asyncio.run(acceptance.run_prompt_score(args, client=transport))
            self.assertEqual(summary["status"], "INCOMPLETE")
            self.assertEqual(summary["collected_requests"], 7)
            self.assertEqual(summary["failed_requests"], 1)
            self.assertEqual(summary["failures"][0]["request_ordinal"], 0)
            with (args.output / "requests.jsonl").open() as source:
                rows = [json.loads(line) for line in source]
            self.assertEqual(rows[0]["status"], "ERROR")
            self.assertNotIn("prompt_scores", rows[0])
            self.assertRegex(rows[0]["error"], "missing its logprob")
            self.assertEqual(rows[1]["status"], "COLLECTED")
            with gzip.open(args.output / "responses" / "response-0000.json.gz", "rb") as source:
                self.assertEqual(source.read(), transport.raw_responses[0])
            self.assertIsNone(summary["actual_hashes"]["prompt_token_ids_sha256"][0])


class RequestSummaryTests(unittest.TestCase):
    def test_latency_concurrency_and_itl_semantics(self):
        rows = [
            {"client": client(0, 2), "client_queue_s": 0.01},
            {"client": client(0.5, 1.5), "client_queue_s": 0.02},
        ]
        result = summarize.request_summary(rows)
        self.assertEqual(result["actual_client_concurrency"]["peak"], 2)
        self.assertEqual(result["actual_client_concurrency"]["time_weighted_mean"], 1.5)
        self.assertEqual(result["tokens"]["input"], 16)
        self.assertEqual(result["tokens"]["output"], 6)
        self.assertEqual(result["throughput_tokens_per_second"]["output"], 3)
        self.assertEqual(result["latency_ms"]["itl_token"]["count"], 4)
        coalesced = client(0, 1)
        coalesced["token_id_diagnostics"]["burst_sizes"] = [2, 1]
        result = summarize.request_summary([{"client": coalesced}])
        self.assertEqual(result["latency_ms"]["itl_token"]["count"], 0)
        self.assertEqual(result["latency_ms"]["itl_event_burst"]["count"], 2)
        self.assertEqual(result["itl_semantics"]["token_itl_unavailable_requests"], 1)

    def test_counter_deltas_do_not_zero_fill(self):
        before = sample(0, 0, 0)
        after = sample(1, 0, 10)
        after["series"].extend([
            {"name": "vllm:spec_decode_num_draft_tokens_total", "labels": {}, "value": 20},
            {"name": "vllm:spec_decode_num_accepted_tokens_total", "labels": {}, "value": 10},
            {"name": "vllm:hisparse_host_to_device_bytes_total", "labels": {}, "value": 128},
        ])
        before["series"].extend([
            {"name": "vllm:spec_decode_num_draft_tokens_total", "labels": {}, "value": 5},
            {"name": "vllm:spec_decode_num_accepted_tokens_total", "labels": {}, "value": 2},
            {"name": "vllm:hisparse_host_to_device_bytes_total", "labels": {}, "value": 100},
        ])
        deltas = summarize.metric_deltas(before, after)
        self.assertEqual(deltas["counters"]["mtp_accepted_tokens"]["delta"], 8)
        self.assertEqual(deltas["counters"]["vllm:hisparse_host_to_device_bytes_total"]["delta"], 28)
        self.assertEqual(deltas["counters"]["apc_hits_tokens"]["status"], "missing")
        self.assertIsNone(deltas["counters"]["apc_hits_tokens"]["delta"])
        self.assertEqual(summarize.engine_rates(deltas)["mtp_accepted_per_draft_token"], 8 / 15)
        before["series"].append({"name": "process_start_time_seconds", "labels": {}, "value": 123})
        after["series"].append({"name": "process_start_time_seconds", "labels": {}, "value": 123})
        self.assertEqual(summarize.metric_deltas(before, after)["status"], "observed")
        after["series"][-1]["value"] = 456
        self.assertEqual(summarize.metric_deltas(before, after)["status"], "identity_changed")


class SteadyWindowTests(unittest.TestCase):
    def test_native_and_client_reconciled_window(self):
        samples = [sample(index * 0.2, 32, index * 32) for index in range(31)]
        window = summarize.steady_window(samples, 32, minimum_seconds=5)
        self.assertEqual(window["status"], "observed_native_window")
        self.assertEqual(window["duration_seconds"], 6)
        self.assertEqual(window["generation_tokens"], 960)
        events = [
            {"request_ordinal": request, "received_at": timestamp, "token_count": 10}
            for request in range(32)
            for timestamp in (1, 3, 5)
        ]
        result = summarize.reconcile_steady_window(window, events)
        self.assertEqual(result["status"], "observed_client_and_native_window")
        self.assertEqual(result["client_distinct_requests"], 32)
        self.assertEqual(result["steady_tpot_ms"]["mean"], 200)
        self.assertIsNone(result["steady_token_itl_ms"])
        self.assertEqual(result["steady_event_itl_ms"]["mean"], 2000)

    def test_prefill_or_missing_client_breaks_qualification(self):
        samples = [sample(index * 0.2, 32, index * 32) for index in range(31)]
        samples[15] = sample(3, 32, 15 * 32, prompt=2048)
        window = summarize.steady_window(samples, 32, minimum_seconds=1)
        self.assertEqual(window["status"], "observed_native_window")
        self.assertLess(window["duration_seconds"], 3)
        result = summarize.reconcile_steady_window(window, [])
        self.assertEqual(result["client_reconciliation"], "not_reconciled")


class PressurePlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def args(self, host=1100, *, evidence=True):
        measured = {
            "gpu_hot_blocks_per_rank": 100,
            "host_logical_blocks": host,
            "block_tokens": 16,
            "dcp": 4,
            "gdn_state_slots": 64,
            "max_num_seqs": 32,
        }
        evidence_path = None
        if evidence:
            evidence_path = self.root / f"capacity-{host}.json"
            evidence_path.write_text(json.dumps({
                "schema": acceptance.PRESSURE_CAPACITY_SCHEMA,
                "status": "OBSERVED",
                "observed_at": "2026-12-01T00:00:00+00:00",
                "measured_inputs": measured,
            }))
        return argparse.Namespace(
            **measured,
            concurrency=4,
            output_tokens=64,
            revisit_output_tokens=4,
            oversubscription=1.25,
            duration_seconds=300,
            sample_seconds=0.2,
            base_url="http://127.0.0.1:18230",
            model="qwen3.8-flash-next",
            seed=20261201,
            token_id_min=1000,
            token_id_max=30000,
            capacity_evidence=evidence_path,
        )

    def write_plan(self, host=1100):
        path = self.root / f"pressure-{host}.json"
        path.write_text(json.dumps(acceptance.pressure_plan(self.args(host))))
        return path

    def execution_args(self, path):
        return argparse.Namespace(
            plan=path,
            base_url=None,
            model=None,
            sample_seconds=0.2,
            min_steady_seconds=1,
            timeout_seconds=30,
        )

    def test_observed_plan_is_executable_and_capacity_bound(self):
        result = acceptance.pressure_plan(self.args())
        self.assertEqual(result["status"], "PLAN_FEASIBLE_NO_RESULTS")
        self.assertTrue(result["execute_supported"])
        self.assertEqual(result["measurement_status"], "OBSERVED")
        self.assertEqual(result["plan_identity_sha256"], acceptance.pressure_plan_identity(result))
        self.assertGreater(result["derived"]["active_tokens_with_output_and_mtp"], 6400)
        self.assertLessEqual(
            result["derived"]["peak_cold_plus_fill_tokens_with_output_and_mtp"]
            + result["derived"]["host_reserve_tokens"],
            result["derived"]["host_logical_tokens"],
        )
        self.assertNotIn("h2d_bytes", result)
        acceptance.validate_pressure_plan(result)

    def test_capacity_or_unattested_plan_is_rejected(self):
        insufficient = acceptance.pressure_plan(self.args(1000))
        self.assertEqual(insufficient["status"], "PLAN_INSUFFICIENT_MEASURED_CAPACITY")
        self.assertFalse(insufficient["execute_supported"])
        unattested = acceptance.pressure_plan(self.args(evidence=False))
        self.assertEqual(unattested["measurement_status"], "UNATTESTED")
        self.assertFalse(unattested["execute_supported"])
        with self.assertRaisesRegex(ValueError, "observed, executable"):
            acceptance.validate_pressure_plan(unattested)
        args = self.args()
        evidence = self.root / "estimated.json"
        evidence.write_text(json.dumps({
            "schema": acceptance.PRESSURE_CAPACITY_SCHEMA,
            "status": "ESTIMATED",
            "observed_at": "2026-12-01T00:00:00+00:00",
            "measured_inputs": {
                key: getattr(args, key)
                for key in (
                    "gpu_hot_blocks_per_rank", "host_logical_blocks", "block_tokens",
                    "dcp", "gdn_state_slots", "max_num_seqs",
                )
            },
        }))
        args.capacity_evidence = evidence
        with self.assertRaisesRegex(ValueError, "exact observed match"):
            acceptance.pressure_plan(args)

    def test_phase_inputs_preserve_prompt_salt_and_input_identity(self):
        path = self.write_plan()
        source, rows, execution = acceptance.pressure_execution_plan(self.execution_args(path))
        self.assertEqual(execution["request_count"], 13)
        self.assertEqual(execution["phase_request_counts"], {"cold": 4, "fill": 4, "revisit": 4, "probe": 1})
        self.assertTrue(acceptance.validate_pressure_inputs(rows, 4))
        by_phase = {
            phase: [row for row in rows if row["phase"] == phase]
            for phase in acceptance.PRESSURE_PHASES
        }
        for cold, revisit in zip(by_phase["cold"], by_phase["revisit"], strict=True):
            self.assertEqual(cold["prompt"], revisit["prompt"])
            self.assertEqual(cold["cache_salt"], revisit["cache_salt"])
            self.assertEqual(cold["output_tokens"], 64)
            self.assertEqual(revisit["output_tokens"], 4)
        self.assertNotEqual(by_phase["probe"][0]["prompt"][0], by_phase["cold"][0]["prompt"][0])
        self.assertNotEqual(by_phase["probe"][0]["cache_salt"], by_phase["cold"][0]["cache_salt"])
        other_args = self.execution_args(path)
        other_args.sample_seconds = 0.5
        _, _, other = acceptance.pressure_execution_plan(other_args)
        self.assertEqual(execution["input_sha256"], other["input_sha256"])
        self.assertEqual(execution["plan_identity_sha256"], source["plan_identity_sha256"])
        broken = copy.deepcopy(rows)
        broken[8]["cache_salt"] = "different"
        with self.assertRaisesRegex(ValueError, "Revisit"):
            acceptance.validate_pressure_inputs(broken, 4)
        broken = copy.deepcopy(rows)
        broken[4]["prompt"][0] = broken[0]["prompt"][0]
        with self.assertRaisesRegex(ValueError, "disjoint first tokens"):
            acceptance.validate_pressure_inputs(broken, 4)


class PressureVerdictTests(unittest.TestCase):
    def metric_deltas(self, *, process=123, h2d=0, d2h=0, miss=0, apc=0, omit=None, before_h2d=0):
        names = {
            "vllm:prompt_tokens_total": 100,
            "vllm:generation_tokens_total": 10,
            "vllm:num_preemptions_total": 0,
            "vllm:prefix_cache_queries_total": 100,
            "vllm:prefix_cache_hits_total": apc,
            "vllm:external_prefix_cache_hits_total": 0,
            "vllm:spec_decode_num_drafts_total": 2,
            "vllm:spec_decode_num_draft_tokens_total": 6,
            "vllm:spec_decode_num_accepted_tokens_total": 4,
            "vllm:hisparse_cache_hits_total": 1,
            "vllm:hisparse_cache_misses_total": miss,
            "vllm:hisparse_host_to_device_bytes_total": h2d,
            "vllm:hisparse_device_to_host_bytes_total": d2h,
            "vllm:cuda_graph_replay_total": 10,
        }
        if omit:
            names = {key: value for key, value in names.items() if key != omit}
        before_values = {key: 0 for key in names}
        if omit != "vllm:hisparse_host_to_device_bytes_total":
            before_values["vllm:hisparse_host_to_device_bytes_total"] = before_h2d
        before = {
            "status": "ok", "monotonic": 0,
            "series": [
                *[{"name": key, "labels": {}, "value": value} for key, value in before_values.items()],
                {"name": "process_start_time_seconds", "labels": {}, "value": process},
            ],
        }
        after_process = 456 if process == 999 else process
        after = {
            "status": "ok", "monotonic": 1,
            "series": [
                *[{"name": key, "labels": {}, "value": value} for key, value in names.items()],
                {"name": "process_start_time_seconds", "labels": {}, "value": after_process},
            ],
        }
        return summarize.metric_deltas(before, after)

    def stages(self):
        return {
            "cold": self.stage(h2d=0, d2h=10, miss=1),
            "fill": self.stage(h2d=0, d2h=20, miss=2),
            "revisit": self.stage(h2d=128, d2h=0, miss=4, apc=80),
            "probe": self.stage(h2d=0, d2h=0, miss=0, apc=0),
        }

    def stage(self, **kwargs):
        cached = kwargs.pop("cached", 0)
        return {
            "request_accounting": True,
            "prompt_id_accounting": True,
            "engine_token_accounting": True,
            "cached_tokens": [cached],
            "metric_deltas": self.metric_deltas(**kwargs),
        }

    def verdict(self, stages, **kwargs):
        options = {"inputs_aligned": True, "drained": True, "driver_error": None}
        options.update(kwargs)
        return acceptance.pressure_verdict(stages, **options)

    def test_positive_revisit_h2d_passes_with_d2h_and_miss_evidence(self):
        result = self.verdict(self.stages())
        self.assertEqual(result["status"], "PASS_PRESSURE")
        self.assertTrue(all(result["checks"].values()))
        self.assertTrue(result["supporting_evidence"]["d2h_and_miss_observed"])
        self.assertEqual(result["revisit_h2d"]["delta"], 128)

    def test_missing_zero_or_reset_h2d_is_incomplete(self):
        for change in ("zero", "missing", "reset"):
            with self.subTest(change=change):
                stages = self.stages()
                if change == "zero":
                    stages["revisit"] = self.stage(h2d=0, miss=4)
                elif change == "missing":
                    stages["revisit"] = self.stage(h2d=0, miss=4, omit="vllm:hisparse_host_to_device_bytes_total")
                else:
                    stages["revisit"] = self.stage(h2d=0, miss=4, before_h2d=128)
                result = self.verdict(stages)
                self.assertEqual(result["status"], "INCOMPLETE")
                self.assertFalse(result["checks"]["revisit_positive_h2d"])

    def test_process_change_and_token_attribution_gap_are_incomplete(self):
        stages = self.stages()
        stages["revisit"] = self.stage(h2d=128, miss=4, process=999)
        self.assertEqual(self.verdict(stages)["status"], "INCOMPLETE")
        stages = self.stages()
        stages["fill"]["engine_token_accounting"] = False
        result = self.verdict(stages)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertIn("engine_token_accounting", result["stage_counter_coverage"]["fill"])
        stages = self.stages()
        stages["revisit"] = self.stage(h2d=128, miss=4, omit="vllm:cuda_graph_replay_total")
        result = self.verdict(stages)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertIn("graph_counters", result["stage_counter_coverage"]["revisit"])
        stages = self.stages()
        stages["cold"]["prompt_id_accounting"] = False
        result = self.verdict(stages)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertIn("prompt_token_ids", result["stage_counter_coverage"]["cold"])

    def test_probe_hit_is_rejected_but_unknown_is_incomplete(self):
        stages = self.stages()
        stages["probe"] = self.stage(apc=1)
        self.assertEqual(self.verdict(stages)["status"], "FAIL")
        stages = self.stages()
        stages["probe"] = self.stage(cached=1)
        self.assertEqual(self.verdict(stages)["status"], "FAIL")
        stages = self.stages()
        stages["probe"] = self.stage(cached=None)
        result = self.verdict(stages)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertFalse(result["checks"]["zero_hit_probe"])

    def test_incomplete_driver_does_not_become_a_request_failure(self):
        stages = self.stages()
        del stages["revisit"]
        result = self.verdict(stages, driver_error={"status": "INCOMPLETE", "reason": "counter unavailable"})
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual(self.verdict(
            self.stages(), drained=False,
            driver_error={"status": "INCOMPLETE", "reason": "metrics unavailable"},
        )["status"], "INCOMPLETE")
        self.assertEqual(self.verdict(self.stages(), drained=False)["status"], "FAIL")
        self.assertEqual(self.verdict(self.stages(), inputs_aligned=False)["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
