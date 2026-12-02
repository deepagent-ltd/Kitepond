#!/usr/bin/env python3
"""Qwen3.8 QSA logical/physical capacity ledger with conservative first-start sizing."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

SCHEMA = "kitepond.qwen38-capacity.v1"
GIB = 2**30
MIB = 2**20
QSA_LAYERS = 13
TARGET_QSA_LAYERS = 12
DRAFT_QSA_LAYERS = 1
KV_HEADS = 2
HEAD_DIM = 256
KV_STATES = 2
FP8_BYTES = 1
INDEX_HEAD_DIM = 128
INDEX_COMPRESSION = 4
RAW_KEY_BYTES = 2
MTP_TOKENS = 3
DEFAULT_TARGET_TOKENS = 2 * 196608 + 2 * 8192 + 4 * 1024
MODEL_FILE_BYTES = 185_523_317_458
PLE_RAW_BYTES = 51_200_245_760
UNKNOWN_DEVICE = (
    "gdn_state_and_apc_checkpoints",
    "mtp_non_kv_scratch_and_leases",
    "cuda_graph_capture_and_replay_pools",
    "weights_and_ple_device_residency",
    "activations_nccl_and_workspaces",
    "cuda_allocator_reserved_not_currently_allocated",
)
UNKNOWN_HOST = (
    "ple_actual_pss_shared_and_private",
    "model_page_cache_actual_and_reclaimable",
    "process_pss_and_shared_segments",
    "benchmark_and_runtime_misc",
)


def require_positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def gib(value: int) -> float:
    return value / GIB


def per_scope(per_rank_bytes: int, tp: int, dp: int) -> dict:
    return {
        "per_rank_bytes": per_rank_bytes,
        "per_rank_gib": gib(per_rank_bytes),
        "per_request_group_bytes": per_rank_bytes * tp,
        "per_request_group_gib": gib(per_rank_bytes * tp),
        "whole_machine_bytes": per_rank_bytes * tp * dp,
        "whole_machine_gib": gib(per_rank_bytes * tp * dp),
        "request_groups": dp,
        "ranks_per_request_group": tp,
        "ranks_whole_machine": tp * dp,
    }


def next_power_of_two_gib(required_bytes: int) -> int:
    required_gib = math.ceil(required_bytes / GIB)
    return 1 << (required_gib - 1).bit_length()


def parse_hisparse_layout(logs: str) -> dict:
    matches = list(re.finditer(
        r"HiSparse HMA: ([0-9.]+) GiB host source \(([0-9]+) blocks\), "
        r"([0-9.]+) GiB shared GPU indexer/resident/hot pool \(([0-9]+) blocks\)",
        logs,
    ))
    if not matches:
        return {}
    host_values = {int(match[2]) for match in matches}
    hot_values = {int(match[4]) for match in matches}
    return {
        "host_layout": {
            "host_num_blocks": min(host_values),
            "display_host_gib": sorted({match[1] for match in matches}),
            "evidence_scope": "Exact printed block count only; no exact logical or rank stride is inferred from display GiB",
        },
        "gpu_hot": {
            "num_blocks": min(hot_values),
            "display_gpu_hot_gib": sorted({match[3] for match in matches}),
        },
    }


def parse_smaps_rollup(text: str) -> dict:
    fields = {
        "Pss": "pss_bytes",
        "Rss": "rss_bytes",
        "Pss_Anon": "pss_anon_bytes",
        "Pss_File": "pss_file_bytes",
        "Pss_Shmem": "pss_shmem_bytes",
        "Shared_Clean": "shared_clean_bytes",
        "Shared_Dirty": "shared_dirty_bytes",
        "Private_Clean": "private_clean_bytes",
        "Private_Dirty": "private_dirty_bytes",
    }
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([A-Za-z_]+):\s+([0-9]+) kB", line.strip())
        if match and match[1] in fields:
            result[fields[match[1]]] = int(match[2]) * 1024
    if "pss_bytes" not in result or "rss_bytes" not in result:
        raise ValueError("smaps_rollup lacks Pss or Rss")
    return result


def build_arm(args, dcp: int, observed: dict) -> dict:
    logical_token_bytes = QSA_LAYERS * KV_STATES * KV_HEADS * HEAD_DIM * FP8_BYTES
    rank_token_bytes = logical_token_bytes // (KV_HEADS * dcp)
    logical_block_bytes = logical_token_bytes * args.block_tokens
    rank_block_bytes = rank_token_bytes * args.block_tokens
    planner_min_blocks = math.ceil(args.max_model_len / args.block_tokens) + 2
    target_with_headroom = math.ceil(args.target_logical_tokens * (1 + args.host_headroom_ratio))
    target_blocks = math.ceil(target_with_headroom / args.block_tokens) + 2
    required_blocks = max(planner_min_blocks, target_blocks)
    required_bytes = required_blocks * logical_block_bytes
    recommended_gib = next_power_of_two_gib(required_bytes)
    host_pool_gib = args.host_pool_gib if args.host_pool_gib is not None else recommended_gib
    if not math.isfinite(host_pool_gib) or host_pool_gib <= 0:
        raise ValueError("host-pool-gib must be finite and positive")
    host_budget = int(host_pool_gib * GIB)
    host_blocks = host_budget // logical_block_bytes
    if host_blocks <= 0:
        raise ValueError("host-pool-gib has no allocatable logical blocks")
    allocated_logical_bytes = host_blocks * logical_block_bytes
    rank_pinned_bytes = host_blocks * rank_block_bytes
    logical_tokens = host_blocks * args.block_tokens
    physical = per_scope(rank_pinned_bytes, args.tp, args.dp)
    physical.update({
        "logical_budget_bytes_per_dp_replica": host_budget,
        "logical_budget_bytes_whole_machine": host_budget * args.dp,
        "logical_allocated_bytes_per_dp_replica": allocated_logical_bytes,
        "logical_allocated_gib_per_dp_replica": gib(allocated_logical_bytes),
        "logical_allocated_bytes_whole_machine": allocated_logical_bytes * args.dp,
        "logical_allocated_gib_whole_machine": gib(allocated_logical_bytes * args.dp),
        "logical_tokens_per_dp_replica": logical_tokens,
        "logical_tokens_whole_machine": logical_tokens * args.dp,
        "independent_logical_pools_whole_machine": args.dp,
        "logical_pool_scope": "independent_per_dp_replica",
        "physical_byte_scope": "rank_sum_over_tp_times_dp",
        "physical_to_logical_allocated_amplification": (
            rank_pinned_bytes * args.tp * args.dp / (allocated_logical_bytes * args.dp)
        ),
        "pinned_is_allocated_not_requested_budget": True,
    })
    host_machine_reserve = sum(
        value for value in observed.get("host_machine_gib", {}).values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    host_rank_reserve = sum(
        value for value in observed.get("host_per_rank_gib", {}).values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ) * args.tp * args.dp
    available = observed.get("host_available_gib")
    remaining = (
        available - physical["whole_machine_gib"] - host_machine_reserve - host_rank_reserve
        if isinstance(available, (int, float)) and not isinstance(available, bool)
        else None
    )
    gpu_hot_blocks = observed.get("gpu_hot_blocks_per_rank")
    hot_ratio = None
    if type(gpu_hot_blocks) is int and gpu_hot_blocks > 0:
        gpu_hot_tokens = gpu_hot_blocks * args.block_tokens * dcp
        hot_ratio = logical_tokens / gpu_hot_tokens
    arm = {
        "layout": {"tp": args.tp, "dp": args.dp, "dcp": dcp, "ep": args.tp * args.dp},
        "qsa_assumptions": {
            "target_qsa_layers": TARGET_QSA_LAYERS,
            "draft_qsa_layers": DRAFT_QSA_LAYERS,
            "host_source_layers_conservative": QSA_LAYERS,
            "kv_heads_total": KV_HEADS,
            "local_kv_heads_per_rank": 1,
            "head_dim": HEAD_DIM,
            "k_and_v_states": KV_STATES,
            "main_and_index_dtype_bytes": FP8_BYTES,
            "selector_and_index_replicated_across_dcp": True,
            "scheduler_block_tokens": args.block_tokens,
            "exact_upstream_layout_must_be_confirmed_from_startup": True,
        },
        "main_kv_per_million_logical_tokens": {
            **per_scope(rank_token_bytes * 1_048_576, args.tp, args.dp),
            "logical_tokens_per_dp_replica": 1_048_576,
            "logical_tokens_whole_machine": 1_048_576 * args.dp,
            "logical_bytes_per_dp_replica": logical_token_bytes * 1_048_576,
            "logical_gib_per_dp_replica": gib(logical_token_bytes * 1_048_576),
            "logical_bytes_whole_machine": logical_token_bytes * 1_048_576 * args.dp,
            "logical_gib_whole_machine": gib(logical_token_bytes * 1_048_576 * args.dp),
        },
        "index_per_million_logical_tokens": per_scope(
            QSA_LAYERS * INDEX_HEAD_DIM * FP8_BYTES // INDEX_COMPRESSION * 1_048_576,
            args.tp,
            args.dp,
        ),
        "raw_key_ring_payload_per_request": per_scope(
            QSA_LAYERS * INDEX_HEAD_DIM * RAW_KEY_BYTES * (INDEX_COMPRESSION + MTP_TOKENS),
            args.tp,
            args.dp,
        ),
        "host_pool": {
            "formula": {
                "logical_block_bytes": "sum(host layers * K/V states * all KV heads * block tokens * head dim * dtype bytes)",
                "host_blocks": "floor(host_pool_gib * 2^30 / logical_block_bytes)",
                "rank_pinned": "host_blocks * rank_local_block_bytes",
                "qsa_gqa_scope": "host_pool_gib sizes logical capacity per DP replica; GQA pool is not shared by TP ranks",
            },
            "logical_token_bytes": logical_token_bytes,
            "rank_local_token_bytes": rank_token_bytes,
            "logical_block_bytes": logical_block_bytes,
            "rank_local_block_bytes": rank_block_bytes,
            "planner_min_blocks_for_one_max_context": planner_min_blocks,
            "target_blocks_with_headroom": target_blocks,
            "minimum_bytes_for_target": required_bytes,
            "minimum_gib_for_target": gib(required_bytes),
            "recommended_first_start_host_pool_gib": recommended_gib,
            "selected_host_pool_gib": host_pool_gib,
            "host_blocks": host_blocks,
            "meets_one_max_context_planner_minimum": host_blocks >= planner_min_blocks,
            "meets_target_with_headroom": host_blocks >= target_blocks,
            **physical,
            "host_available_after_new_pinned_and_explicit_reserves_gib": remaining,
            "explicit_host_machine_reserves_gib": host_machine_reserve,
            "explicit_host_per_rank_reserves_whole_machine_gib": host_rank_reserve,
            "ram_feasibility": (
                "within_declared_available_and_reserves" if remaining is not None and remaining >= 0
                else "insufficient_declared_available" if remaining is not None
                else "unknown_requires_memavailable_and_actual_pss"
            ),
            "host_to_gpu_hot_logical_capacity_ratio": hot_ratio,
            "capacity_ratio_is_not_measured_admission_or_speedup": True,
        },
    }
    return apply_observed_arm(arm, observed, args, dcp)


def observed_positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"Observed {name} must be a positive integer")
    return value


def observed_nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"Observed {name} must be a nonnegative integer")
    return value


def apply_observed_arm(arm: dict, observed: dict, args, dcp: int) -> dict:
    pool = arm["host_pool"]
    layout = observed.get("host_layout") or {}
    if not isinstance(layout, dict):
        raise ValueError("host_layout must be an object")
    host_blocks = layout.get("host_num_blocks")
    logical_stride = layout.get("logical_block_bytes")
    rank_stride = layout.get("rank_local_block_bytes")
    rank_allocated = layout.get("host_allocated_bytes_per_rank")
    machine_allocated = layout.get("host_allocated_bytes_whole_machine")
    logical_allocated = layout.get("logical_allocated_bytes_per_dp_replica")
    for name, value in (
        ("host_num_blocks", host_blocks),
        ("logical_block_bytes", logical_stride),
        ("rank_local_block_bytes", rank_stride),
        ("host_allocated_bytes_per_rank", rank_allocated),
        ("host_allocated_bytes_whole_machine", machine_allocated),
        ("logical_allocated_bytes_per_dp_replica", logical_allocated),
    ):
        if value is not None:
            observed_positive(value, name)
    if host_blocks is not None:
        pool["host_blocks"] = host_blocks
        pool["logical_tokens_per_dp_replica"] = host_blocks * args.block_tokens
        pool["logical_tokens_whole_machine"] = host_blocks * args.block_tokens * args.dp
    if logical_stride is not None and host_blocks is not None:
        pool["logical_allocated_bytes_per_dp_replica"] = host_blocks * logical_stride
        pool["logical_allocated_gib_per_dp_replica"] = gib(host_blocks * logical_stride)
        pool["logical_allocated_bytes_whole_machine"] = host_blocks * logical_stride * args.dp
        pool["logical_allocated_gib_whole_machine"] = gib(host_blocks * logical_stride * args.dp)
    if logical_allocated is not None:
        pool["logical_allocated_bytes_per_dp_replica"] = logical_allocated
        pool["logical_allocated_gib_per_dp_replica"] = gib(logical_allocated)
        pool["logical_allocated_bytes_whole_machine"] = logical_allocated * args.dp
        pool["logical_allocated_gib_whole_machine"] = gib(logical_allocated * args.dp)
    if rank_stride is not None and host_blocks is not None:
        pool["per_rank_bytes"] = host_blocks * rank_stride
        pool["per_rank_gib"] = gib(host_blocks * rank_stride)
        if rank_allocated is not None and rank_allocated != host_blocks * rank_stride:
            raise ValueError("Observed host rank allocation does not match blocks times rank stride")
    if rank_allocated is not None:
        pool["per_rank_bytes"] = rank_allocated
        pool["per_rank_gib"] = gib(rank_allocated)
    pool["per_request_group_bytes"] = pool["per_rank_bytes"] * args.tp
    pool["per_request_group_gib"] = gib(pool["per_request_group_bytes"])
    if machine_allocated is not None:
        if rank_allocated is not None and machine_allocated != rank_allocated * args.tp * args.dp:
            raise ValueError("Observed whole-machine allocation differs from the rank sum")
        pool["whole_machine_bytes"] = machine_allocated
    else:
        pool["whole_machine_bytes"] = pool["per_rank_bytes"] * args.tp * args.dp
    pool["whole_machine_gib"] = gib(pool["whole_machine_bytes"])
    if rank_stride is not None:
        pool["rank_local_block_bytes"] = rank_stride
    if logical_stride is not None:
        pool["logical_block_bytes"] = logical_stride
    missing = [
        name for name, value in (
            ("host_num_blocks", host_blocks),
            ("logical_block_bytes", logical_stride),
            ("rank_local_block_bytes", rank_stride),
        )
        if value is None
    ]
    if rank_allocated is None and machine_allocated is None:
        missing.append("host_allocated_bytes_per_rank_or_whole_machine")
    pool["host_layout_status"] = layout.get("status") or ("OBSERVED" if layout and not missing else "INCOMPLETE" if layout else "ESTIMATE_NOT_MEASURED")
    pool["missing_host_layout_fields"] = missing
    pool["observed_override"] = {
        key: value for key, value in layout.items()
        if key in {
            "host_num_blocks", "logical_block_bytes", "rank_local_block_bytes",
            "host_allocated_bytes_per_rank", "host_allocated_bytes_whole_machine",
            "logical_allocated_bytes_per_dp_replica", "display_host_gib", "display_gpu_hot_gib",
        }
    }
    pool["physical_to_logical_allocated_amplification"] = (
        pool["whole_machine_bytes"] / (pool["logical_allocated_bytes_per_dp_replica"] * args.dp)
    )

    hot = observed.get("gpu_hot") or {}
    if not isinstance(hot, dict):
        raise ValueError("gpu_hot must be an object")
    hot_blocks = hot.get("num_blocks", observed.get("gpu_hot_blocks_per_rank"))
    if hot_blocks is not None:
        observed_positive(hot_blocks, "gpu_hot.num_blocks")
    hot_rank = hot.get("allocated_bytes_per_rank")
    hot_machine = hot.get("allocated_bytes_whole_machine")
    if hot_rank is not None:
        observed_nonnegative(hot_rank, "gpu_hot.allocated_bytes_per_rank")
    if hot_machine is not None:
        observed_nonnegative(hot_machine, "gpu_hot.allocated_bytes_whole_machine")
    hot_missing = [] if hot_blocks is not None else ["num_blocks"]
    if hot_rank is None and hot_machine is None:
        hot_missing.append("allocated_bytes_per_rank_or_whole_machine")
    arm["gpu_hot"] = {
        **hot,
        "num_blocks": hot_blocks,
        "gpu_hot_status": hot.get("status") or ("OBSERVED" if hot and not hot_missing else "INCOMPLETE" if hot or hot_blocks is not None else "ESTIMATE_NOT_MEASURED"),
        "missing_gpu_hot_fields": hot_missing,
    }

    offload = observed.get("native_offload") or {}
    if not isinstance(offload, dict):
        raise ValueError("native_offload must be an object")
    offload_rank = offload.get("actual_allocated_bytes_per_rank")
    offload_machine = offload.get("actual_allocated_bytes_whole_machine")
    if offload_rank is not None:
        observed_nonnegative(offload_rank, "native_offload.actual_allocated_bytes_per_rank")
    if offload_machine is not None:
        observed_nonnegative(offload_machine, "native_offload.actual_allocated_bytes_whole_machine")
    offload_missing = [] if offload_rank is not None or offload_machine is not None else ["actual_allocated_bytes_per_rank_or_whole_machine"]
    arm["native_offload"] = {
        **offload,
        "native_offload_status": offload.get("status") or ("OBSERVED" if offload and not offload_missing else "INCOMPLETE" if offload else "ESTIMATE_NOT_MEASURED"),
        "missing_native_offload_fields": offload_missing,
    }
    return arm


def evaluate_capacity(report: dict, *, performance: dict, release: dict | None) -> dict:
    arm = report["arms"]["dcp4"]
    evidence = report.get("evidence_input", {})
    resident_off = evidence.get("resident_off") is True
    host_status = arm["host_pool"]["host_layout_status"]
    hot_status = arm["gpu_hot"]["gpu_hot_status"]
    offload_status = arm["native_offload"]["native_offload_status"]
    categories = {
        "host_layout": "NOT_APPLICABLE" if resident_off else host_status,
        "gpu_hot": "NOT_APPLICABLE" if resident_off else hot_status,
        "native_offload": "NOT_APPLICABLE" if resident_off else offload_status,
    }
    memory = evidence.get("memory_observations") or {}
    if not isinstance(memory, dict):
        raise ValueError("memory_observations must be an object")
    smaps = memory.get("smaps_rollup") or []
    pss_valid = (
        isinstance(smaps, list)
        and bool(smaps)
        and memory.get("process_identity_verified") is True
        and all(type(row.get("pss_bytes")) is int and row["pss_bytes"] >= 0 for row in smaps)
    )
    categories["pss"] = "OBSERVED" if pss_valid else "INCOMPLETE"
    categories["pss_rank_sum_bytes"] = sum(row["pss_bytes"] for row in smaps) if pss_valid else None
    categories["pss_whole_machine_unique_bytes"] = memory.get("pss_unique_bytes_whole_machine")
    categories["pss_scope"] = "rank_sum_not_unique; RSS is not PSS"
    ram_fields = (
        "mem_available_bytes_before", "mem_available_bytes_after",
        "dev_shm_free_bytes_before", "dev_shm_free_bytes_after",
        "minimum_mem_available_bytes", "minimum_dev_shm_free_bytes",
    )
    ram_missing = [name for name in ram_fields if type(memory.get(name)) is not int or memory[name] < 0]
    ram_valid = not ram_missing and (
        memory["mem_available_bytes_after"] >= memory["minimum_mem_available_bytes"]
        and memory["dev_shm_free_bytes_after"] >= memory["minimum_dev_shm_free_bytes"]
    )
    categories["ram_shm"] = "OBSERVED" if ram_valid else "INCOMPLETE"
    categories["ram_shm_missing"] = ram_missing
    categories["ram_shm_after"] = {
        name: memory.get(name)
        for name in ("mem_available_bytes_after", "dev_shm_free_bytes_after")
    }
    categories["admission_performance"] = (
        "NOT_REQUIRED" if performance.get("required") is False
        else "OBSERVED" if performance.get("passed") is True
        else "INCOMPLETE"
    )
    release_valid = (
        isinstance(release, dict)
        and release.get("stopped", {}).get("removed") is True
        and release.get("gpu", {}).get("compute_apps") == []
        and all(row.get("used_memory_mib") == 0 for row in release.get("gpu", {}).get("devices", {}).values())
        and len(release.get("gpu", {}).get("devices", {})) == 8
    )
    categories["release"] = "OBSERVED" if release_valid else "INCOMPLETE"
    missing = [name for name in ("host_layout", "gpu_hot", "native_offload", "pss", "ram_shm", "admission_performance", "release") if categories[name] not in ("OBSERVED", "NOT_APPLICABLE", "NOT_REQUIRED")]
    return {
        "status": "PASS_CAPACITY_OBSERVED" if not missing else "INCOMPLETE",
        "passed": not missing,
        "missing_requirements": missing,
        "categories": categories,
        "source_report_status": report["status"],
    }


def build_budget(args, observed: dict) -> dict:
    require_positive(args.tp, "tp")
    require_positive(args.dp, "dp")
    require_positive(args.block_tokens, "block-tokens")
    require_positive(args.max_model_len, "max-model-len")
    require_positive(args.target_logical_tokens, "target-logical-tokens")
    allowed_dcps = {(8, 1): (1, 4), (4, 2): (1, 2)}.get((args.tp, args.dp))
    if allowed_dcps is None:
        raise ValueError("Unsupported TP/DP layout; expected exactly TP8 DP1 or TP4 DP2")
    if not 0 <= args.host_headroom_ratio <= 1:
        raise ValueError("host-headroom-ratio must be between zero and one")
    dcps = allowed_dcps if args.dcp == "all" else (args.dcp,)
    if any(dcp not in allowed_dcps for dcp in dcps):
        raise ValueError(
            f"Unsupported TP{args.tp} DP{args.dp} DCP combination; "
            f"this layout only accepts DCP {allowed_dcps}"
        )
    arms = {f"dcp{dcp}": build_arm(args, dcp, observed) for dcp in dcps}

    def scoped(name, *, host=False):
        per_rank = observed.get("host_per_rank_gib" if host else "device_per_rank_gib", {}).get(name)
        explicit_machine = observed.get("host_machine_gib", {}).get(name) if host else None
        machine = explicit_machine if explicit_machine is not None else (
            per_rank * args.tp * args.dp if per_rank is not None else None
        )
        return {
            "per_rank_gib": per_rank,
            "whole_machine_gib": machine,
            "machine_scope": "explicit_shared_or_machine" if explicit_machine is not None else "rank_sum",
        }

    return {
        "schema": SCHEMA,
        "status": "OBSERVED_PARTIAL" if observed else "ESTIMATE_NOT_MEASURED",
        "evidence_input": observed,
        "model": "Qwen3.8-Flash-Next-FP8",
        "inputs": {
            "block_tokens": args.block_tokens,
            "max_model_len_including_output": args.max_model_len,
            "target_logical_tokens": args.target_logical_tokens,
            "target_basis": "Two 192 Ki middle turns + two 8 Ki initial turns + 4 Ki output/lookahead; override with the exact selected replay and pool plan.",
            "host_headroom_ratio": args.host_headroom_ratio,
            "host_pool_gib_explicit": args.host_pool_gib,
            "gpu_memory_utilization_required_elsewhere": 0.90,
        },
        "arms": arms,
        "fixed_model_file_evidence": {
            "model_files_total_bytes": MODEL_FILE_BYTES,
            "model_files_total_gib": gib(MODEL_FILE_BYTES),
            "ple_raw_tensor_payload_bytes": PLE_RAW_BYTES,
            "ple_raw_tensor_payload_gib": gib(PLE_RAW_BYTES),
            "warning": "File bytes and raw PLE tensors are not actual pinned, PSS, shared or reclaimable page-cache measurements.",
        },
        "unmeasured_ledger": {
            "device": {name: scoped(name) for name in UNKNOWN_DEVICE},
            "host": {name: scoped(name, host=True) for name in UNKNOWN_HOST},
            "rule": "Every measured device value needs per-rank series and the tightest rank. Explicit machine values are used for shared PLE/page cache; rank values are summed only for physically copied/private state.",
            "reserve_rule": "host_machine_gib and host_per_rank_gib reserve entries must be disjoint actual reservations, not two labels for the same bytes.",
        },
        "first_start_rule": {
            "selection": "Use each arm's recommended_first_start_host_pool_gib only after RAM feasibility and exact upstream strides pass; never substitute 384 GiB as a default.",
            "normal_pool": "The conservative candidate is a starting budget, not proof of C32 admission, pressure, capacity expansion or performance.",
            "required_next_measurements": [
                "startup logical_block_bytes, host_num_blocks and host_block_stride per rank",
                "GPU indexer/resident/hot page counts and GDN/MTP tail reservations",
                "per-rank pinned, process PSS, /dev/shm, PLE sharing and page cache before/after",
                "actual C32 admission, preemption, attributable H2D and final release",
            ],
        },
    }


def read_observed(path: Path | None) -> dict:
    if path is None:
        return {}
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Observed capacity input must be an object")
    for scope in ("host_machine_gib", "host_per_rank_gib", "device_per_rank_gib"):
        rows = value.get(scope, {})
        if not isinstance(rows, dict):
            raise ValueError(f"{scope} must be an object")
        for name, item in rows.items():
            if item is not None and (
                not isinstance(item, (int, float))
                or isinstance(item, bool)
                or not math.isfinite(item)
                or item < 0
            ):
                raise ValueError(f"Invalid {scope}.{name}")
    for name in ("host_available_gib", "gpu_hot_blocks_per_rank"):
        item = value.get(name)
        if item is not None and (
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not math.isfinite(item)
            or item < 0
        ):
            raise ValueError(f"Invalid {name}")
    return value


def parser():
    value = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    value.add_argument("--dcp", choices=("1", "2", "4", "all"), default="all")
    value.add_argument("--tp", type=int, default=8)
    value.add_argument("--dp", type=int, default=1)
    value.add_argument("--block-tokens", type=int, required=True)
    value.add_argument("--max-model-len", type=int, default=262144)
    value.add_argument("--target-logical-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    value.add_argument("--host-headroom-ratio", type=float, default=0.25)
    value.add_argument("--host-pool-gib", type=float)
    value.add_argument("--observed", type=Path, help="Optional measured JSON; null remains unknown")
    value.add_argument("--output", type=Path, required=True)
    return value


def main():
    args = parser().parse_args()
    args.dcp = int(args.dcp) if args.dcp != "all" else "all"
    result = build_budget(args, read_observed(args.observed))
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as target:
        target.write(data)
    print(json.dumps({
        "status": result["status"],
        "arms": {
            name: {
                "recommended_first_start_host_pool_gib": arm["host_pool"]["recommended_first_start_host_pool_gib"],
                "selected_host_pool_gib": arm["host_pool"]["selected_host_pool_gib"],
                "whole_machine_pinned_gib": arm["host_pool"]["whole_machine_gib"],
                "ram_feasibility": arm["host_pool"]["ram_feasibility"],
            }
            for name, arm in result["arms"].items()
        },
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
