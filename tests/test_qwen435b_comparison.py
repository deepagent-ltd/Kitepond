# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "tools/qwen435b/compare_runs.py"


def run_result():
    return {
        "errors": [],
        "retrieval_1m": [],
        "cold_1m": {"prompt_token_ids_sha256": "same", "output_token_ids": [1, 2]},
        "warm_1m": {"prompt_token_ids_sha256": "same", "output_token_ids": [1, 2]},
    }


class CompareRunsTests(unittest.TestCase):
    def test_graph_replays_include_the_padded_long_prefill_tail(self):
        graph_replays = runpy.run_path(str(SCRIPT))["graph_replays"]
        prefill, long_prefill, long_decode = graph_replays(
            "| 8192 | 8192 | 0 | PIECEWISE | 1 |",
            "| 3904 | 4096 | 192 | PIECEWISE | 1 |\n"
            "| 4 | 4 | 0 | FULL | 71 |\n"
            "| 1 | 1 | 0 | PIECEWISE | 2 |",
        )
        self.assertEqual(prefill, [(8192, 8192, "PIECEWISE", 1)])
        self.assertEqual(long_prefill, [(3904, 4096, "PIECEWISE", 1)])
        self.assertEqual(long_decode, [(4, 4, "FULL", 71)])

    def compare(self, packed, *, strict=True):
        main = runpy.run_path(str(SCRIPT))["main"]
        argv = [str(SCRIPT), "stock", "packed"]
        if strict:
            argv.append("--require-token-match")
        stdout = StringIO()
        with (
            patch.dict(main.__globals__, summarize=lambda _, packed: runs[packed]),
            patch.object(sys, "argv", argv),
            redirect_stdout(stdout),
        ):
            runs = {False: run_result(), True: packed}
            status = main()
        return status, json.loads(stdout.getvalue())

    def test_matching_inputs_and_outputs_pass(self):
        status, report = self.compare(run_result())
        self.assertEqual(status, 0)
        self.assertTrue(report["cold_prompts_match"])
        self.assertTrue(report["cold_outputs_match"])
        self.assertTrue(report["warm_outputs_match"])

    def test_mismatch_fails_strict_mode_for_either_request(self):
        for case, output_field in (
            ("cold_1m", "cold_outputs_match"), ("warm_1m", "warm_outputs_match")
        ):
            with self.subTest(case=case):
                packed = run_result()
                packed[case]["output_token_ids"] = [1, 9]
                status, report = self.compare(packed)
                self.assertEqual(status, 1)
                self.assertFalse(report[output_field])
                self.assertIn(f"{case} output token IDs differ", report["packed"]["errors"])

    def test_different_prompts_fail_in_either_mode(self):
        for strict in (False, True):
            with self.subTest(strict=strict):
                packed = run_result()
                packed["cold_1m"]["prompt_token_ids_sha256"] = "different"
                status, report = self.compare(packed, strict=strict)
                self.assertEqual(status, 1)
                self.assertFalse(report["cold_prompts_match"])

    def test_missing_hash_requires_new_results_in_strict_mode(self):
        for strict in (False, True):
            with self.subTest(strict=strict):
                packed = run_result()
                del packed["warm_1m"]["prompt_token_ids_sha256"]
                status, report = self.compare(packed, strict=strict)
                self.assertEqual(status, int(strict))
                self.assertIsNone(report["warm_prompts_match"])
