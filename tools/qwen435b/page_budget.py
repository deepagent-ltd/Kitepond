#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run vLLM's Qwen4 KV planner from checkpoint metadata, without weights."""

import argparse
import json
import math
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from kitepond.checkpoints import CheckpointKind, inspect_checkpoint
from kitepond.models.qwen435b import DCP4_HOT_ROWS
from vllm.config.kv_transfer import KVTransferConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import get_kv_connector_cache_layout
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models import ModelRegistry
from vllm.models.qwen4_exp.common.qsa_indexer import QSACompressedKeyCache, QSARawKeyCache
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block,
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_capacity,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseResidentManager,
    MambaManager,
)
from vllm.v1.hisparse.binding import resolve_hisparse_specs
from vllm.v1.hisparse.layout import get_hisparse_steady_state_concurrency
from vllm.v1.hisparse.runtime import (
    _MIN_STAGED_PREFILL_KV_ROWS,
    build_hisparse_prefill_staging_plan,
)
from vllm.v1.kv_cache_interface import HiSparsePageSpec, MambaAttentionBackendEnum
from vllm.v1.worker.utils import customize_layer_config
from vllm.utils.math_utils import cdiv

GIB = 1 << 30
DEFAULT_BATCH_TOKENS = 8192


def layer_configs(cfg, model_cls):
    from vllm.models.qwen4_exp.nvidia.qsa import (
        Qwen4ExpQSAAttention,
        Qwen4ExpQSABackend,
        Qwen4ExpQSAHiSparseBackend,
    )

    text = cfg.model_config.hf_text_config
    cache = cfg.cache_config
    gdn, ple = model_cls.get_mamba_specs_from_config(cfg)

    def state_layer(spec, kind):
        def get_config(vllm_config):
            cache = vllm_config.cache_config
            return MambaManager.layer_config(
                replace(spec, block_size=cache.mamba_block_size,
                        page_size_padded=cache.mamba_page_size_padded, mamba_type=kind),
                enable_prefix_caching=cache.enable_prefix_caching,
                num_speculative_blocks=vllm_config.num_speculative_tokens,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=cache.mamba_block_size,
            )
        return SimpleNamespace(get_kv_cache_config=get_config)

    gdn_layer = state_layer(gdn, MambaAttentionBackendEnum.GDN_ATTN)
    ple_layer = state_layer(ple, MambaAttentionBackendEnum.SHORT_CONV)
    ratio = text.indexer_compress_ratio
    attn = SimpleNamespace(
        num_kv_heads=cfg.model_config.get_num_kv_heads(cfg.parallel_config),
        head_dim=text.head_dim,
        kv_cache_torch_dtype=torch.uint8,
        kv_cache_dtype="nvfp4",
        indexer=SimpleNamespace(output_width=text.indexer_budget + ratio - 1),
        impl=SimpleNamespace(is_nvfp4=True, cache_head_size=text.head_dim * 9 // 16),
    )
    backend = (
        Qwen4ExpQSAHiSparseBackend
        if cfg.attention_config.hisparse_config
        else Qwen4ExpQSABackend
    )
    backends = {backend}
    layers = {}
    attn_layers = {}
    for i, kind in enumerate([*text.layer_types, "full_attention"]):
        name = "mtp.layer" if i == len(text.layer_types) else f"layers.{i}"
        if kind == "linear_attention":
            attn_layers[f"{name}.gdn"] = gdn_layer
            layers[f"{name}.gdn"] = gdn_layer.get_kv_cache_config(cfg)
        else:
            target = f"{name}.attn"
            attn_layers[target] = SimpleNamespace(get_attn_backend=lambda: backend)
            layers[target] = customize_layer_config(
                backend, Qwen4ExpQSAAttention.get_kv_cache_config(attn, cfg), target
            )
            raw = QSARawKeyCache(
                head_size=text.indexer_head_dim, dtype=torch.bfloat16, compress_ratio=ratio,
                prefix=f"{name}.raw", cache_rope_positions=cfg.model_config.uses_mrope,
                cache_config=cache, vllm_config=cfg,
            )
            index = QSACompressedKeyCache(
                head_size=text.indexer_head_dim, dtype=torch.float8_e4m3fn,
                compress_ratio=ratio, prefix=f"{name}.index",
                cache_config=cache, vllm_config=cfg,
            )
            for indexer in (raw, index):
                attn_layers[indexer.prefix] = indexer
                indexer_backend = indexer.get_attn_backend()
                backends.add(indexer_backend)
                layers[indexer.prefix] = customize_layer_config(
                    indexer_backend, indexer.get_kv_cache_config(cfg), indexer.prefix
                )
        if i + 1 in text.ple_layer_ids:
            attn_layers[f"{name}.ple"] = ple_layer
            layers[f"{name}.ple"] = ple_layer.get_kv_cache_config(cfg)
    if cfg.attention_config.hisparse_config:
        layers = resolve_hisparse_specs(cfg, layers, attn_layers)
    return layers, backends


def trace_allocations(config, allocated, scheduler_block, hash_block):
    """Exercise the real cache managers with simulated worker completions."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
    from vllm.v1.request import Request, RequestStatus

    max_len = config.model_config.max_model_len
    num_hash_lookahead_tokens = config.num_hash_lookahead_tokens
    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(hash_block, sha256, num_hash_lookahead_tokens)
    manager = KVCacheManager(
        allocated, max_len, scheduler_block, hash_block,
        max_in_flight_tokens=config.max_in_flight_tokens,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        dcp_world_size=config.parallel_config.decode_context_parallel_size,
        enable_mamba_shared_prefix_checkpoint=config.cache_config.enable_mamba_shared_prefix_checkpoint,
    )
    hisparse = None
    if config.attention_config.hisparse_config is not None:
        hisparse = get_hisparse_coordinator(
            manager, num_reprefillable_tokens=config.num_reprefillable_tokens,
            import_step_tokens=1 + config.num_speculative_tokens + config.num_lookahead_tokens,
        )
    if hisparse is not None:
        for resident in hisparse.resident_managers:
            group = allocated.kv_cache_groups[resident.kv_cache_group_id]
            assert resident.max_admission_blocks_per_request == (
                group.max_allocated_blocks_per_request(config)
            )
    # Reuse the pinned scheduler's split policy. Its prefill chunk grid,
    # reusable prefix and common block boundary can all be different.
    partial_hits = hash_block < scheduler_block and manager.coordinator.enable_partial_hash_hits
    split_config = SimpleNamespace(
        vllm_config=config,
        cache_config=config.cache_config,
        scheduler_config=config.scheduler_config,
        block_size=scheduler_block,
        hash_block_size=hash_block,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        max_num_scheduled_tokens=config.scheduler_config.max_num_batched_tokens,
        mamba_partial_cache_hit=partial_hits,
        mamba_shared_prefix_checkpoint=partial_hits and manager.mamba_shared_prefix_checkpoint,
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=config.cache_config.mamba_block_size,
    )
    groups = [g.layer_names[0] for g in allocated.kv_cache_groups]

    def drive(req_id, prompt_tokens, salt):
        request = Request(
            req_id, [935] * prompt_tokens,
            SamplingParams(max_tokens=max_len - prompt_tokens), None,
            block_hasher=block_hasher, cache_salt=salt,
        )
        hits, cached_tokens, junction = manager.get_computed_blocks(request)
        request.shared_prefix_boundary = junction
        prefill_peak = decode_peak = 0
        peak_by_group = [0] * len(groups)
        reclaimable_peak = 0
        spill_pages = 0
        block_copies = checkpoint_blocks = 0
        first = True
        while request.num_computed_tokens < max_len:
            start = request.num_computed_tokens + (cached_tokens if first else 0)
            is_prefill = start < prompt_tokens
            if is_prefill:
                step = min(prompt_tokens - start, config.scheduler_config.max_num_batched_tokens)
                step = Scheduler._mamba_block_aligned_split(
                    split_config, request, step, cached_tokens if first else 0
                )
            else:
                request.append_output_token_ids(936)
                step = 1
            assert step > 0
            manager.new_step_starts()
            result = manager.allocate_slots(
                request, step, num_new_computed_tokens=cached_tokens if first else 0,
                new_computed_blocks=hits if first and cached_tokens else None,
                num_lookahead_tokens=(
                    config.num_prefill_lookahead_tokens if is_prefill else config.num_lookahead_tokens
                ),
                full_sequence_must_fit=first,
                has_scheduled_reqs=False,
            )
            if result is None:
                raise RuntimeError(f"Offline KV allocator rejected {req_id} at token {start}")
            request.status = RequestStatus.RUNNING
            computed = start + step
            # Sample before the residency update releases clean pages. An
            # unpinned page stays readable but is already on the free queue.
            used = allocated.num_blocks - 1 - manager.block_pool.get_num_free_blocks()
            reclaimable = 0
            for i, cache in enumerate(manager.coordinator.single_type_managers):
                if isinstance(cache, HiSparseResidentManager):
                    blocks = cache.get_residency_row(req_id)
                    reclaimable += sum(not b.is_null and b.ref_cnt == 0 for b in blocks)
                else:
                    blocks = cache.req_to_blocks.get(req_id, ())
                pinned = sum(not b.is_null and b.ref_cnt > 0 for b in blocks)
                peak_by_group[i] = max(peak_by_group[i], pinned)
            reclaimable_peak = max(reclaimable_peak, reclaimable)
            if hisparse is not None:
                hisparse.advance_scheduled(((req_id, computed),))
            if is_prefill:
                prefill_peak = max(prefill_peak, used)
            else:
                decode_peak = max(decode_peak, used)
            if hisparse is not None:
                command = hisparse.build_offload_command()
                completed = {transfer.transfer_id: 1 for transfer in command.page_transfers}
                hisparse.update_spills(completed, completed)
                spill_pages += len(completed)
            # Mirror the scheduler's completion fence for detached Mamba
            # checkpoints and copy-on-write on partially hit index pages.
            copies, endpoints = manager.take_kv_cache_block_copies()
            _, checkpoints = manager.take_mamba_prefill_checkpoints()
            block_copies += len(copies)
            checkpoint_blocks += len(checkpoints)
            if endpoints or checkpoints:
                manager.block_pool.free_blocks(reversed(endpoints + checkpoints))
            request.num_computed_tokens = computed
            first = False
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        manager.free(request)
        assert manager.block_pool.get_num_free_blocks() == allocated.num_blocks - 1
        return {
            "prompt_tokens": prompt_tokens,
            "decode_tokens_simulated": max_len - prompt_tokens,
            "apc_hit_tokens": cached_tokens,
            "host_spill_pages_acknowledged": spill_pages,
            "gpu_block_copies_acknowledged": block_copies,
            "prefill_checkpoint_blocks_acknowledged": checkpoint_blocks,
            "gpu_prefill_peak_blocks": prefill_peak,
            "gpu_decode_peak_blocks": decode_peak,
            "gpu_reclaimable_resident_peak_blocks": reclaimable_peak,
            "group_peak_blocks": dict(zip(groups, peak_by_group, strict=True)),
        }

    last_boundary = (max_len - 1) // scheduler_block * scheduler_block
    return {
        "cold_1m": drive("cold", max(max_len - 192, 1), "paired-bench"),
        "apc_1m": drive("replay", max(max_len - 192, 1), "paired-bench"),
        "decode_crossing_boundary": drive("boundary", max(last_boundary - 32, 1), "cross-boundary"),
    }


def plan(opts):
    batch_tokens = getattr(opts, "max_num_batched_tokens", DEFAULT_BATCH_TOKENS)
    attention = {"indexer_kv_dtype": "fp8"}
    connector = None
    if opts.host:
        if opts.tp == 4:
            attention["hisparse_config"] = {"device_buffer_size": DCP4_HOT_ROWS}
        connector = {
            "kv_connector": "HiSparseConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": opts.host_pool_gib},
        }
    if opts.pd_role:
        mooncake = {
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer" if opts.pd_role == "prefill" else "kv_consumer",
        }
        if connector is None:
            connector = mooncake
        else:
            connector = {
                "kv_connector": "MultiConnector", "kv_role": "kv_both",
                "kv_connector_extra_config": {"connectors": [mooncake, connector]},
            }
    transfer = KVTransferConfig(**connector) if connector is not None else None
    config = EngineArgs(
        model=str(opts.model), trust_remote_code=True, dtype="bfloat16",
        quantization="modelopt_mixed", tensor_parallel_size=opts.tp,
        decode_context_parallel_size=opts.tp,
        max_model_len=opts.max_model_len,
        max_num_seqs=opts.sequences, max_num_batched_tokens=batch_tokens,
        kv_cache_dtype="nvfp4", enable_prefix_caching=True,
        attention_config=attention, kv_transfer_config=transfer,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "max_prefill_cudagraph_capture_tokens": batch_tokens,
            "max_decode_cudagraph_capture_requests": opts.sequences,
        },
        speculative_config={
            "method": "mtp", "num_speculative_tokens": 3,
            "index_share_for_mtp_iteration": True, "draft_lm_head_quantization": "nvfp4",
        },
    ).create_engine_config()
    with set_current_vllm_config(config):
        model_cls, _ = ModelRegistry.resolve_model_cls(
            config.model_config.architecture, model_config=config.model_config
        )
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend

        current_platform._align_hybrid_block_size(config, Qwen4ExpQSABackend)
        layers, backends = layer_configs(config, model_cls)
        supported_layouts = [layout.name for layout in get_supported_kv_cache_layouts(backends)]
        layout = resolve_kv_cache_layout(config, [supported_layouts] * opts.tp, layers.values())
        # DP1/PP1 gives every worker the same layer geometry and local budget.
        workers = [layers] * opts.tp
        budgets = [int(opts.pool_gib * GIB)] * opts.tp
        groups = get_global_kv_cache_groups(config, workers)
        allocated = get_kv_cache_configs(config, workers, budgets, groups)[0]
        groups = allocated.kv_cache_groups
        stride = _pool_bytes_per_block(config, groups)
        (allocated_bytes,) = {t.size for t in allocated.kv_cache_tensors if not t.host_resident}
        assert allocated_bytes == stride * allocated.num_blocks
        config.cache_config.block_size = min(g.block_size for g in groups if g.prefix_cacheable)
        scheduler_block, hash_block = resolve_kv_cache_block_sizes(allocated, config)
        prefix_alignment = resolve_cache_hit_alignment_tokens(
            allocated, config, scheduler_block, hash_block
        )
        capacity_tokens, capacity_requests = get_kv_cache_capacity(config, allocated)
        if opts.trace_allocations:
            allocated.hash_block_size = hash_block
            allocated.cache_hit_alignment_tokens = prefix_alignment
            trace = trace_allocations(config, allocated, scheduler_block, hash_block)
        else:
            trace = None
    per_group = []
    for group in groups:
        pages = group.max_allocated_blocks_per_request(config)
        used = group.page_size_bytes * pages
        per_group.append({
            "role": str(group.role), "manager": group.manager_cls.__name__,
            "layers": len(group.layer_names), "first": group.layer_names[0],
            "host": group.host_resident, "page_tokens": group.block_size,
            "dcp_sharded": group.dcp_sharded,
            "pages_per_request": pages, "page_bytes": group.page_size_bytes,
            "payload_bytes": sum(
                spec.page_size_bytes
                if isinstance(spec, HiSparsePageSpec) else spec.real_page_size_bytes
                for spec in group.kv_cache_specs.values()
            ) * pages,
            "charged_bytes": used if group.host_resident else stride * pages,
        })
    staging_bytes = 0
    staging_metadata_bytes = 0
    resident_gather_copy_bytes = 0
    if opts.host:
        source_group, = [group for group in groups if group.host_resident]
        block = source_group.block_size
        context = cdiv(config.model_config.max_model_len, opts.tp)
        pages = cdiv(context, block)
        page_table = torch.arange(1, pages + 1, dtype=torch.int32).view(1, -1)
        staging_plan = build_hisparse_prefill_staging_plan(
            page_table, torch.tensor([context]), block, pages, first_request=0
        )
        # Mirror the metadata shapes for a single staged prefill request.
        staging_plan.ensure_gpu_sources(page_table, torch.tensor([0]), block)
        assert staging_plan.gpu_row_ids is not None
        staging_metadata_bytes = sum(
            tensor.untyped_storage().nbytes()
            for tensor in (staging_plan.block_table, staging_plan.row_ids,
                           staging_plan.dst_rows, staging_plan.miss_mask,
                           staging_plan.gpu_row_ids)
        )
        staged_rows = max(
            staging_plan.row_ids.numel(), cdiv(_MIN_STAGED_PREFILL_KV_ROWS, block) * block
        )
        staging_bytes = staged_rows * max(
            spec.page_size_bytes // spec.block_size
            for spec in source_group.kv_cache_specs.values()
        )
        nvfp4_ops = import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton")
        if not hasattr(nvfp4_ops, "gather_nvfp4_resident_rows"):
            resident_gather_copy_bytes = staging_bytes
    gpu_request_bytes = sum(g["charged_bytes"] for g in per_group if not g["host"])
    host_request_bytes = sum(g["charged_bytes"] for g in per_group if g["host"])
    host_pool_bytes = sum(tensor.size for tensor in allocated.kv_cache_tensors if tensor.host_resident)
    gpu_context_bytes = (
        gpu_request_bytes + staging_bytes + staging_metadata_bytes + resident_gather_copy_bytes
    )
    return {
        "tensor_parallel_size": opts.tp,
        "decode_context_parallel_size": opts.tp,
        "pd_role": opts.pd_role,
        "kv_connector": transfer.kv_connector if transfer is not None else None,
        "connector_preferred_layout": get_kv_connector_cache_layout(config),
        "max_model_len": opts.max_model_len,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "max_in_flight_tokens": config.max_in_flight_tokens,
        "kv_heads_per_rank": config.model_config.get_num_kv_heads(config.parallel_config),
        "tp_total_gpu_pool_bytes": allocated_bytes * opts.tp,
        "tp_total_gpu_request_plus_prefill_staging_bytes": gpu_context_bytes * opts.tp,
        "host_pool_bytes_per_rank": host_pool_bytes,
        "tp_total_host_pool_bytes": host_pool_bytes * opts.tp,
        "tp_total_host_request_bytes": host_request_bytes * opts.tp,
        "mode": "hisparse" if opts.host else "gpu",
        "layout": layout.name, "attention_page_tokens": config.cache_config.block_size,
        "gdn_page_tokens": config.cache_config.mamba_block_size,
        "gpu_pool_block_bytes": stride, "gpu_pool_blocks": allocated.num_blocks,
        "gpu_pool_bytes": allocated_bytes,
        "gpu_pool_capacity_tokens": allocated_bytes * opts.max_model_len // gpu_request_bytes,
        "combined_capacity_tokens": capacity_tokens,
        "combined_capacity_requests": capacity_requests,
        "scheduler_block_tokens": scheduler_block,
        "prefix_hash_block_tokens": hash_block,
        "prefix_hit_alignment_tokens": prefix_alignment,
        "gpu_request_bytes": gpu_request_bytes,
        "one_request_full_prefix_staging_payload_bytes": staging_bytes,
        "one_request_full_prefix_staging_metadata_bytes": staging_metadata_bytes,
        "one_request_full_prefix_resident_gather_copy_bytes": resident_gather_copy_bytes,
        "gpu_request_plus_prefill_staging_bytes": gpu_context_bytes,
        "host_request_bytes": host_request_bytes,
        "gpu_request_page_slack_bytes": sum(
            g["charged_bytes"] - g["payload_bytes"] for g in per_group if not g["host"]
        ),
        "groups": per_group,
        "scheduler_allocation_trace": trace,
        "graph": {
            "mode": config.compilation_config.cudagraph_mode.name,
            "prefill_max_tokens": config.compilation_config.max_prefill_cudagraph_capture_tokens,
            "decode_max_requests": config.compilation_config.max_decode_cudagraph_capture_requests,
        },
        "hisparse_steady_state_concurrency": (
            get_hisparse_steady_state_concurrency(config, allocated) if opts.host else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--pd-role", choices=("prefill", "decode"),
        help="Plan one TP4/DCP4 Mooncake engine. Use --host to add HiSparse.",
    )
    parser.add_argument("--max-model-len", type=int, default=1048576)
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=DEFAULT_BATCH_TOKENS,
        help="Match the engine's prefill batch limit for resident pages and writeback.",
    )
    parser.add_argument("--host", action="store_true")
    parser.add_argument("--sequences", type=int, default=16)
    parser.add_argument("--pool-gib", type=float, default=41.29, help="GPU KV budget per rank.")
    parser.add_argument("--host-pool-gib", type=float, default=16)
    parser.add_argument("--trace-allocations", action="store_true")
    opts = parser.parse_args()
    if opts.pd_role and opts.tp != 4:
        parser.error("--pd-role requires --tp 4")
    if not 1 <= opts.max_model_len <= 1048576:
        parser.error("max model length must be in 1..1048576")
    if opts.max_num_batched_tokens < opts.sequences:
        parser.error("--max-num-batched-tokens must cover at least one token per sequence")
    if opts.trace_allocations and opts.max_model_len < 2:
        parser.error("allocation tracing needs room for at least one prompt and one output token")
    if opts.sequences < 1 or any(
        not math.isfinite(value) or value <= 0
        for value in (opts.pool_gib, opts.host_pool_gib)
    ):
        parser.error("sequence count and pool budgets must be positive")
    if inspect_checkpoint(opts.model).kind is not CheckpointKind.QWEN4_35B_NVFP4:
        parser.error("expected the Qwen4-35B-A3B-NVFP4 checkpoint")
    print(json.dumps(plan(opts), indent=2))


if __name__ == "__main__":
    main()
