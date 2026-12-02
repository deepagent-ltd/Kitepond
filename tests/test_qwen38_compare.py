import argparse
import contextlib
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "qwen38"
sys.path.insert(0, str(TOOLS))

import acceptance
import compare


def case(root, name, responses, *, prompt=None):
    directory = root / name
    (directory / "requests").mkdir(parents=True)
    (directory / "events").mkdir()
    (directory / "summary.json").write_text(json.dumps({"status": "PASS"}))
    with (directory / "requests.jsonl").open("w") as rows:
        for ordinal, ids in enumerate(responses):
            body = acceptance.completion_payload(
                "qwen", [10, 11, 12] if prompt is None else prompt, len(ids), 7, "salt",
                top_logprobs=10,
            )
            with gzip.open(directory / "requests" / f"request-{ordinal:04d}.json.gz", "wt") as target:
                json.dump(body, target)
            event = {"parsed": {"choices": [{
                "token_ids": ids,
                "logprobs": {
                    "top_logprobs": [{"a": -0.01, "b": -4.0}] * len(ids),
                },
            }]}}
            with gzip.open(directory / "events" / f"request-{ordinal:04d}.jsonl.gz", "wt") as target:
                target.write(json.dumps(event) + "\n")
            row = {
                "request_ordinal": ordinal,
                "client": {"usage": {"completion_tokens": len(ids)}},
            }
            rows.write(json.dumps(row) + "\n")
    return directory


def prompt_score_case(root, name, observations, *, prompts=None, shape="accuracy"):
    directory = root / name
    directory.mkdir(parents=True)
    if prompts is None:
        prompts = [[10, 11, 12], [20, 21]][:len(observations)]
    rows = []
    for ordinal, values in enumerate(observations):
        ids = prompts[ordinal]
        scores = [
            None if value is None else {
                "token_id": ids[index],
                "decoded_token": f"token:{ids[index]}",
                "logprob": value,
            }
            for index, value in enumerate(values)
        ]
        rows.append({
            "request_ordinal": ordinal,
            "status": "COLLECTED",
            "input_tokens": len(ids),
            "cache_salt": f"fixed-salt-{ordinal}",
            "input_token_ids": ids,
            "prompt_token_ids": ids.copy(),
            "prompt_scores": scores,
            "collected_logprobs": sum(value is not None for value in scores),
        })
    with (directory / "requests.jsonl").open("w") as target:
        for row in rows:
            target.write(json.dumps(row) + "\n")
    (directory / "summary.json").write_text(json.dumps({
        "schema": compare.PROMPT_SCORE_COLLECTION_SCHEMA,
        "kind": "prompt_score_collection_result",
        "status": "PASS_PROMPT_SCORE_COLLECTION",
        "shape": shape,
        "model": "qwen",
        "seed": 20261201,
        "requests": len(rows),
        "collected_requests": len(rows),
        "failed_requests": 0,
    }))
    return directory


class AccuracyInputTests(unittest.TestCase):
    def args(self, shape):
        return argparse.Namespace(
            shape=shape, seed=20261201, model="qwen3.8-flash-next",
            base_url="http://127.0.0.1:18230", token_id_min=1000, token_id_max=30000,
        )

    def test_accuracy_and_boundary_keep_probabilities_out_of_performance_shapes(self):
        plan = acceptance.bench_plan(self.args("accuracy"))
        self.assertEqual(plan["sampling"]["logprobs"], 10)
        self.assertEqual(plan["output_tokens_each_exact"], 64)
        self.assertEqual(plan["offered_concurrency"], 1)
        boundary = acceptance.bench_plan(self.args("page-boundary"))
        self.assertEqual(boundary["input_token_counts"], [63, 64, 65, 4095, 4096, 4097, 8191, 8192])
        for shape in ("smoke", "prefill", "decode", "apc"):
            self.assertIsNone(acceptance.bench_plan(self.args(shape))["sampling"]["logprobs"])
        payload = acceptance.completion_payload("qwen", [1, 2], 2, 7, "salt", top_logprobs=10)
        self.assertEqual(payload["logprobs"], 10)
        self.assertNotIn("logprobs", acceptance.completion_payload("qwen", [1, 2], 2, 7, "salt"))


class ResponseComparisonTests(unittest.TestCase):
    def test_exact_and_first_divergence_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = compare.read_case(case(root, "reference", [[1, 2, 3], [4, 5, 6]]))
            repeat = compare.read_case(case(root, "repeat", [[1, 2, 3], [4, 5, 6]]))
            candidate = compare.read_case(case(root, "candidate", [[1, 2, 3], [4, 7, 6]]))
            exact = compare.compare(reference, repeat, repeat)
            self.assertEqual(exact["status"], "PASS_EXACT_MATCH")
            changed = compare.compare(reference, repeat, candidate)
            self.assertEqual(changed["status"], "REVIEW_REQUIRED_NUMERIC_DIFFERENCES")
            divergence = changed["candidate_against_reference"]["first_divergences"][0]
            self.assertEqual(divergence["first_divergence_zero_based"], 1)
            self.assertEqual(divergence["reference_top_k"]["top2_margin_logprob"], 3.99)
            self.assertTrue(changed["candidate_against_reference"]["top2_margin_complete_for_all_divergences"])
            with self.assertRaisesRegex(ValueError, "different input"):
                compare.pair(reference, compare.read_case(case(
                    root, "different-input", [[1, 2, 3], [4, 5, 6]], prompt=[10, 11, 99]
                )), require_same_prompt=True)

    def test_on_candidate_must_use_the_same_fixed_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = compare.read_case(case(root, "reference", [[1, 2, 3]]))
            repeat = compare.read_case(case(root, "repeat", [[1, 2, 3]]))
            candidate = compare.read_case(case(root, "candidate", [[1, 2, 3]], prompt=[10, 11, 99]))
            with self.assertRaisesRegex(ValueError, "different input token IDs"):
                compare.compare(reference, repeat, candidate)

    def test_non_finite_or_missing_probabilities_are_not_a_near_tie_pass(self):
        self.assertIsNone(compare.top_k_evidence(None))
        self.assertIsNone(compare.top_k_evidence({
            "top_logprobs": [{"a": -0.1, "b": float("nan")}]
        }))


class PromptScoreComparisonTests(unittest.TestCase):
    def test_exact_three_way_comparison_and_cli_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observations = [[None, -1.0, -2.0], [None, -3.0]]
            paths = [
                prompt_score_case(root, name, observations)
                for name in ("off-a", "off-b", "on")
            ]
            reference, baseline, candidate = [
                compare.read_prompt_score_case(path) for path in paths
            ]
            result = compare.compare_prompt_scores(reference, baseline, candidate)
            self.assertEqual(result["status"], "PASS_EXACT_MATCH")
            self.assertEqual(set(result["pairs"]), {"OFF-A/OFF-B", "OFF-A/ON", "OFF-B/ON"})
            for pair in result["pairs"].values():
                self.assertEqual(pair["differing_tokens"], 0)
                self.assertEqual(pair["max_abs_delta"], 0.0)
                self.assertEqual(pair["compared_logprobs"], 3)
                self.assertIsNone(pair["first_divergence"])
            output = root / "comparison.json"
            with contextlib.redirect_stdout(io.StringIO()):
                status = compare.main([
                    "prompt-score",
                    "--reference", str(paths[0]),
                    "--baseline", str(paths[1]),
                    "--candidate", str(paths[2]),
                    "--output", str(output),
                ])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.read_bytes())["status"], "PASS_EXACT_MATCH")

    def test_all_three_pairs_report_first_divergence_counts_and_max_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            off_a = compare.read_prompt_score_case(prompt_score_case(
                root, "off-a", [[None, -1.0, -2.0], [None, -3.0]]
            ))
            off_b = compare.read_prompt_score_case(prompt_score_case(
                root, "off-b", [[None, -1.0, -2.5], [None, -3.0]]
            ))
            on = compare.read_prompt_score_case(prompt_score_case(
                root, "on", [[None, -1.25, -2.0], [None, -3.0]]
            ))
            result = compare.compare_prompt_scores(off_a, off_b, on)
            self.assertEqual(result["status"], "REVIEW_REQUIRED_NUMERIC_DIFFERENCES")
            repeat = result["pairs"]["OFF-A/OFF-B"]
            self.assertEqual(repeat["differing_tokens"], 1)
            self.assertEqual(repeat["max_abs_delta"], 0.5)
            self.assertEqual(repeat["first_divergence"]["first_divergence_zero_based"], 2)
            changed = result["pairs"]["OFF-A/ON"]
            self.assertEqual(changed["differing_tokens"], 1)
            self.assertEqual(changed["max_abs_delta"], 0.25)
            self.assertEqual(changed["first_divergence"], {
                "request_ordinal": 0,
                "first_divergence_zero_based": 1,
                "token_id": 11,
                "reference_token_id": 11,
                "candidate_token_id": 11,
                "reference_logprob": -1.0,
                "candidate_logprob": -1.25,
                "abs_delta": 0.25,
            })
            independent = result["pairs"]["OFF-B/ON"]
            self.assertEqual(independent["differing_tokens"], 2)
            self.assertEqual(independent["max_abs_delta"], 0.5)
            self.assertEqual(independent["first_divergence"]["reference_logprob"], -1.0)
            output = root / "review.json"
            with contextlib.redirect_stdout(io.StringIO()):
                status = compare.main([
                    "prompt-score",
                    "--reference", str(root / "off-a"),
                    "--baseline", str(root / "off-b"),
                    "--candidate", str(root / "on"),
                    "--output", str(output),
                ])
            self.assertEqual(status, 2)
            self.assertEqual(
                json.loads(output.read_bytes())["status"],
                "REVIEW_REQUIRED_NUMERIC_DIFFERENCES",
            )

    def test_mismatched_incomplete_and_non_finite_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observations = [[None, -1.0, -2.0], [None, -3.0]]
            reference = compare.read_prompt_score_case(prompt_score_case(
                root, "reference", observations
            ))
            baseline = compare.read_prompt_score_case(prompt_score_case(
                root, "baseline", observations
            ))
            candidate = compare.read_prompt_score_case(prompt_score_case(
                root, "candidate", observations,
                prompts=[[10, 11, 99], [20, 21]],
            ))
            with self.assertRaisesRegex(ValueError, "different input/prompt token IDs"):
                compare.compare_prompt_scores(reference, baseline, candidate)
            invalid = {
                "short coverage": [None, -1.0],
                "missing later token": [None, None, -2.0],
                "nan": [None, float("nan"), -2.0],
                "infinity": [None, float("inf"), -2.0],
            }
            for name, scores in invalid.items():
                with self.subTest(name=name):
                    path = prompt_score_case(root, f"invalid-{name}", [scores])
                    with self.assertRaises(ValueError):
                        compare.read_prompt_score_case(path)

    def test_tiny_numeric_difference_is_review_not_an_equivalence_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = compare.read_prompt_score_case(prompt_score_case(
                root, "reference", [[None, -1.0, -2.0]]
            ))
            baseline = compare.read_prompt_score_case(prompt_score_case(
                root, "baseline", [[None, -1.0, -2.0]]
            ))
            candidate = compare.read_prompt_score_case(prompt_score_case(
                root, "candidate", [[None, -1.000000000001, -2.0]]
            ))
            result = compare.compare_prompt_scores(reference, baseline, candidate)
            self.assertEqual(result["status"], "REVIEW_REQUIRED_NUMERIC_DIFFERENCES")
            self.assertEqual(result["pairs"]["OFF-A/ON"]["differing_tokens"], 1)

    def test_legacy_completion_cli_remains_the_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                case(root, name, [[1, 2, 3]])
                for name in ("reference", "baseline", "candidate")
            ]
            output = root / "legacy.json"
            with contextlib.redirect_stdout(io.StringIO()):
                status = compare.main([
                    "--reference", str(paths[0]),
                    "--baseline", str(paths[1]),
                    "--candidate", str(paths[2]),
                    "--output", str(output),
                ])
            self.assertEqual(status, 0)
            result = json.loads(output.read_bytes())
            self.assertEqual(result["schema"], compare.SCHEMA)
            self.assertEqual(result["status"], "PASS_EXACT_MATCH")
            self.assertNotIn("pairs", result)


if __name__ == "__main__":
    unittest.main()
