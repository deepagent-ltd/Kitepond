import argparse
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "qwen38"
sys.path.insert(0, str(TOOLS))

import capacity


def args(**overrides):
    value = argparse.Namespace(
        tp=8, dp=1, dcp="all", block_tokens=16, max_model_len=262144,
        target_logical_tokens=capacity.DEFAULT_TARGET_TOKENS,
        host_headroom_ratio=0.25, host_pool_gib=None,
    )
    for key, item in overrides.items():
        setattr(value, key, item)
    return value


class QwenCapacityTests(unittest.TestCase):
    def test_main_kv_matches_design_table(self):
        dcp1 = capacity.build_arm(args(), 1, {})
        dcp4 = capacity.build_arm(args(), 4, {})
        self.assertEqual(dcp1["main_kv_per_million_logical_tokens"]["per_rank_gib"], 6.5)
        self.assertEqual(dcp1["main_kv_per_million_logical_tokens"]["whole_machine_gib"], 52)
        self.assertEqual(dcp4["main_kv_per_million_logical_tokens"]["per_rank_gib"], 1.625)
        self.assertEqual(dcp4["main_kv_per_million_logical_tokens"]["whole_machine_gib"], 13)
        self.assertEqual(dcp1["index_per_million_logical_tokens"]["per_rank_bytes"], 416 * 1048576)
        self.assertEqual(dcp4["index_per_million_logical_tokens"]["per_rank_bytes"], 416 * 1048576)
        self.assertEqual(dcp1["raw_key_ring_payload_per_request"]["per_rank_bytes"], 23296)

    def test_host_pool_logical_budget_has_rank_physical_replication(self):
        dcp1 = capacity.build_arm(args(), 1, {})["host_pool"]
        dcp4 = capacity.build_arm(args(), 4, {})["host_pool"]
        self.assertEqual(dcp1["recommended_first_start_host_pool_gib"], 8)
        self.assertEqual(dcp4["recommended_first_start_host_pool_gib"], 8)
        self.assertNotEqual(dcp1["recommended_first_start_host_pool_gib"], 384)
        self.assertAlmostEqual(dcp1["physical_to_logical_allocated_amplification"], 4)
        self.assertAlmostEqual(dcp4["physical_to_logical_allocated_amplification"], 1)
        self.assertAlmostEqual(dcp1["whole_machine_gib"], 32, delta=0.001)
        self.assertAlmostEqual(dcp4["whole_machine_gib"], 8, delta=0.001)
        self.assertTrue(dcp1["meets_one_max_context_planner_minimum"])
        self.assertTrue(dcp1["meets_target_with_headroom"])
        self.assertGreater(dcp1["planner_min_blocks_for_one_max_context"], 16384)

    def test_tp4_dp2_main_kv_separates_logical_and_physical_scopes(self):
        arms = capacity.build_budget(args(tp=4, dp=2), {})["arms"]
        self.assertEqual(tuple(arms), ("dcp1", "dcp2"))
        dcp1 = arms["dcp1"]["main_kv_per_million_logical_tokens"]
        dcp2 = arms["dcp2"]["main_kv_per_million_logical_tokens"]
        self.assertEqual(dcp1["per_rank_gib"], 6.5)
        self.assertEqual(dcp1["per_request_group_gib"], 26)
        self.assertEqual(dcp1["whole_machine_gib"], 52)
        self.assertEqual(dcp2["per_rank_gib"], 3.25)
        self.assertEqual(dcp2["per_request_group_gib"], 13)
        self.assertEqual(dcp2["whole_machine_gib"], 26)
        for main_kv in (dcp1, dcp2):
            self.assertEqual(main_kv["logical_tokens_per_dp_replica"], 1048576)
            self.assertEqual(main_kv["logical_tokens_whole_machine"], 2 * 1048576)
            self.assertEqual(main_kv["logical_gib_per_dp_replica"], 13)
            self.assertEqual(main_kv["logical_gib_whole_machine"], 26)
            self.assertEqual(main_kv["ranks_whole_machine"], 8)

    def test_tp4_dp2_host_pool_sums_independent_logical_pools(self):
        arms = capacity.build_budget(args(tp=4, dp=2), {})["arms"]
        dcp1 = arms["dcp1"]["host_pool"]
        dcp2 = arms["dcp2"]["host_pool"]
        self.assertEqual(dcp1["recommended_first_start_host_pool_gib"], 8)
        self.assertEqual(dcp2["recommended_first_start_host_pool_gib"], 8)
        self.assertAlmostEqual(dcp1["per_rank_gib"], 4, delta=0.001)
        self.assertAlmostEqual(dcp1["per_request_group_gib"], 16, delta=0.001)
        self.assertAlmostEqual(dcp1["whole_machine_gib"], 32, delta=0.001)
        self.assertAlmostEqual(dcp2["per_rank_gib"], 2, delta=0.001)
        self.assertAlmostEqual(dcp2["per_request_group_gib"], 8, delta=0.001)
        self.assertAlmostEqual(dcp2["whole_machine_gib"], 16, delta=0.001)
        self.assertAlmostEqual(dcp1["physical_to_logical_allocated_amplification"], 2)
        self.assertAlmostEqual(dcp2["physical_to_logical_allocated_amplification"], 1)
        self.assertEqual(dcp1["rank_local_block_bytes"], dcp1["logical_block_bytes"] // 2)
        self.assertEqual(dcp2["rank_local_block_bytes"], dcp2["logical_block_bytes"] // 4)
        for pool in (dcp1, dcp2):
            self.assertEqual(pool["independent_logical_pools_whole_machine"], 2)
            self.assertEqual(pool["logical_pool_scope"], "independent_per_dp_replica")
            self.assertEqual(pool["ranks_whole_machine"], 8)
            self.assertEqual(pool["whole_machine_bytes"], pool["per_rank_bytes"] * 8)
            self.assertEqual(
                pool["logical_allocated_bytes_whole_machine"],
                pool["logical_allocated_bytes_per_dp_replica"] * 2,
            )
            self.assertEqual(
                pool["logical_tokens_whole_machine"],
                pool["logical_tokens_per_dp_replica"] * 2,
            )
            self.assertEqual(pool["logical_budget_bytes_whole_machine"], 16 * capacity.GIB)

    def test_tp4_dp2_ram_reserves_still_count_eight_ranks(self):
        observed = {
            "host_available_gib": 40,
            "host_machine_gib": {"system_and_driver_reserve": 2},
            "host_per_rank_gib": {"runtime_reserve": 1},
        }
        arms = capacity.build_budget(args(tp=4, dp=2), observed)["arms"]
        dcp1 = arms["dcp1"]["host_pool"]
        dcp2 = arms["dcp2"]["host_pool"]
        self.assertEqual(dcp1["explicit_host_per_rank_reserves_whole_machine_gib"], 8)
        self.assertEqual(dcp1["ram_feasibility"], "insufficient_declared_available")
        self.assertEqual(dcp2["ram_feasibility"], "within_declared_available_and_reserves")
        self.assertAlmostEqual(
            dcp2["host_available_after_new_pinned_and_explicit_reserves_gib"],
            40 - dcp2["whole_machine_gib"] - 2 - 8,
        )

    def test_topology_and_dcp_whitelist_rejects_other_combinations(self):
        for overrides in (
            {"tp": 4, "dp": 1, "dcp": 1},
            {"tp": 8, "dp": 2, "dcp": 1},
            {"tp": 4, "dp": 2, "dcp": 4},
            {"tp": 8, "dp": 1, "dcp": 2},
            {"tp": 4, "dp": 2, "dcp": 8},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    capacity.build_budget(args(**overrides), {})

    def test_explicit_384_is_not_silently_reinterpreted(self):
        arm = capacity.build_arm(args(host_pool_gib=384), 1, {})["host_pool"]
        self.assertEqual(arm["selected_host_pool_gib"], 384)
        self.assertAlmostEqual(arm["whole_machine_gib"], 1536, delta=1)
        self.assertAlmostEqual(arm["per_rank_gib"], 192, delta=0.1)

    def test_ram_reserves_and_unmeasured_categories_remain_explicit(self):
        observed = {
            "host_available_gib": 80,
            "host_machine_gib": {
                "system_and_driver_reserve": 1,
                "ple_actual_pss_shared_and_private": 47.68,
            },
            "device_per_rank_gib": {
                "cuda_graph_capture_and_replay_pools": None,
                "gdn_state_and_apc_checkpoints": 2,
            },
        }
        result = capacity.build_budget(args(), observed)
        self.assertEqual(
            result["arms"]["dcp1"]["host_pool"]["ram_feasibility"],
            "insufficient_declared_available",
        )
        self.assertEqual(
            result["arms"]["dcp4"]["host_pool"]["ram_feasibility"],
            "within_declared_available_and_reserves",
        )
        self.assertIsNone(
            result["unmeasured_ledger"]["device"]
            ["cuda_graph_capture_and_replay_pools"]["per_rank_gib"]
        )
        self.assertEqual(
            result["unmeasured_ledger"]["device"]
            ["gdn_state_and_apc_checkpoints"]["whole_machine_gib"],
            16,
        )
        self.assertEqual(
            result["unmeasured_ledger"]["host"]
            ["ple_actual_pss_shared_and_private"]["whole_machine_gib"],
            47.68,
        )

    def observed_complete(self, *, resident_off=False):
        return {
            "resident_off": resident_off,
            "host_layout": {
                "host_num_blocks": 775,
                "logical_block_bytes": 1000,
                "rank_local_block_bytes": 128,
                "host_allocated_bytes_per_rank": 99200,
                "host_allocated_bytes_whole_machine": 793600,
            },
            "gpu_hot": {"num_blocks": 630, "allocated_bytes_whole_machine": 640000},
            "native_offload": {"actual_allocated_bytes_whole_machine": 34359738368},
            "memory_observations": {
                "mem_available_bytes_before": 1000,
                "mem_available_bytes_after": 900,
                "dev_shm_free_bytes_before": 800,
                "dev_shm_free_bytes_after": 700,
                "minimum_mem_available_bytes": 800,
                "minimum_dev_shm_free_bytes": 600,
                "process_identity_verified": True,
                "smaps_rollup": [
                    {"pss_bytes": 100, "rss_bytes": 500},
                    {"pss_bytes": 200, "rss_bytes": 600},
                ],
            },
        }

    def release(self):
        return {
            "stopped": {"removed": True},
            "gpu": {
                "compute_apps": [],
                "devices": {f"GPU-{index}": {"used_memory_mib": 0} for index in range(8)},
            },
        }

    def test_measured_override_and_capacity_gate(self):
        observed = self.observed_complete()
        arm = capacity.build_arm(args(block_tokens=832), 4, observed)
        report = {
            "status": "OBSERVED_PARTIAL",
            "evidence_input": observed,
            "arms": {"dcp4": arm},
        }
        self.assertEqual(arm["host_pool"]["host_blocks"], 775)
        self.assertEqual(arm["host_pool"]["per_rank_bytes"], 99200)
        self.assertEqual(arm["host_pool"]["whole_machine_bytes"], 793600)
        self.assertEqual(arm["host_pool"]["host_layout_status"], "OBSERVED")
        self.assertEqual(arm["gpu_hot"]["gpu_hot_status"], "OBSERVED")
        self.assertEqual(arm["native_offload"]["native_offload_status"], "OBSERVED")
        verdict = capacity.evaluate_capacity(
            report, performance={"required": True, "passed": True}, release=self.release()
        )
        self.assertEqual(verdict["status"], "PASS_CAPACITY_OBSERVED")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["categories"]["pss_rank_sum_bytes"], 300)
        self.assertIsNone(verdict["categories"]["pss_whole_machine_unique_bytes"])
        self.assertNotEqual(verdict["categories"]["pss_rank_sum_bytes"], 1100)

    def test_missing_fields_are_not_backfilled_as_measurements(self):
        observed = {
            "host_layout": {"host_num_blocks": 775, "display_host_gib": 4.0},
            "gpu_hot": {"num_blocks": 630, "display_gpu_hot_gib": 1.0},
            "native_offload": {"cpu_bytes_to_use": 34359738368},
            "memory_observations": {},
        }
        arm = capacity.build_arm(args(block_tokens=832), 4, observed)
        report = {"status": "OBSERVED_PARTIAL", "evidence_input": observed, "arms": {"dcp4": arm}}
        self.assertEqual(arm["host_pool"]["host_layout_status"], "INCOMPLETE")
        self.assertIn("logical_block_bytes", arm["host_pool"]["missing_host_layout_fields"])
        self.assertIn("rank_local_block_bytes", arm["host_pool"]["missing_host_layout_fields"])
        self.assertEqual(arm["gpu_hot"]["gpu_hot_status"], "INCOMPLETE")
        self.assertEqual(arm["native_offload"]["native_offload_status"], "INCOMPLETE")
        verdict = capacity.evaluate_capacity(
            report, performance={"required": True, "passed": True}, release=self.release()
        )
        self.assertEqual(verdict["status"], "INCOMPLETE")
        self.assertFalse(verdict["passed"])
        self.assertIn("pss", verdict["missing_requirements"])
        self.assertIn("ram_shm", verdict["missing_requirements"])
        empty = capacity.build_budget(args(), {})
        self.assertEqual(empty["status"], "ESTIMATE_NOT_MEASURED")

    def test_resident_off_hot_is_not_applicable_but_process_ram_and_release_remain_required(self):
        observed = self.observed_complete(resident_off=True)
        observed["host_layout"] = {"status": "NOT_APPLICABLE"}
        observed["gpu_hot"] = {}
        observed["native_offload"] = {"status": "NOT_APPLICABLE"}
        arm = capacity.build_arm(args(block_tokens=832), 4, observed)
        report = {"status": "OBSERVED_PARTIAL", "evidence_input": observed, "arms": {"dcp4": arm}}
        verdict = capacity.evaluate_capacity(
            report, performance={"required": False, "passed": True}, release=self.release()
        )
        self.assertEqual(verdict["status"], "PASS_CAPACITY_OBSERVED")
        self.assertEqual(verdict["categories"]["host_layout"], "NOT_APPLICABLE")
        self.assertEqual(verdict["categories"]["gpu_hot"], "NOT_APPLICABLE")
        self.assertEqual(verdict["categories"]["native_offload"], "NOT_APPLICABLE")
        self.assertEqual(verdict["categories"]["admission_performance"], "NOT_REQUIRED")
        self.assertIsNone(verdict["categories"]["pss_whole_machine_unique_bytes"])

    def test_resident_off_missing_pss_still_fails_without_hot_requirement(self):
        observed = self.observed_complete(resident_off=True)
        observed["host_layout"] = {"status": "NOT_APPLICABLE"}
        observed["gpu_hot"] = {}
        observed["native_offload"] = {"status": "NOT_APPLICABLE"}
        observed["memory_observations"]["process_identity_verified"] = False
        observed["memory_observations"]["smaps_rollup"] = []
        arm = capacity.build_arm(args(block_tokens=832), 4, observed)
        report = {"status": "OBSERVED_PARTIAL", "evidence_input": observed, "arms": {"dcp4": arm}}
        verdict = capacity.evaluate_capacity(
            report, performance={"required": False, "passed": True}, release=self.release()
        )
        self.assertEqual(verdict["status"], "INCOMPLETE")
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["missing_requirements"], ["pss"])
        self.assertEqual(verdict["categories"]["gpu_hot"], "NOT_APPLICABLE")

    def test_observed_allocation_mismatch_and_bad_pss_are_rejected(self):
        observed = self.observed_complete()
        observed["host_layout"]["host_allocated_bytes_per_rank"] = 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            capacity.build_arm(args(block_tokens=832), 4, observed)
        parsed = capacity.parse_smaps_rollup("Pss: 2 kB\nRss: 10 kB\n")
        self.assertEqual(parsed["pss_bytes"], 2048)
        self.assertEqual(parsed["rss_bytes"], 10240)

    def test_real_hma_line_keeps_block_counts_without_inventing_strides(self):
        logs = "(EngineCore pid=1037) INFO [layout.py:380] HiSparse HMA: 4.0 GiB host source (775 blocks), 1.0 GiB shared GPU indexer/resident/hot pool (630 blocks).\n"
        parsed = capacity.parse_hisparse_layout(logs)
        self.assertEqual(parsed["host_layout"]["host_num_blocks"], 775)
        self.assertEqual(parsed["gpu_hot"]["num_blocks"], 630)
        self.assertNotIn("logical_block_bytes", parsed["host_layout"])
        self.assertNotIn("rank_local_block_bytes", parsed["host_layout"])
        self.assertIn("no exact logical or rank stride", parsed["host_layout"]["evidence_scope"])


if __name__ == "__main__":
    unittest.main()
