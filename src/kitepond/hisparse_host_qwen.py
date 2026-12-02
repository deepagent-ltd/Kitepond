# SPDX-License-Identifier: Apache-2.0
"""Validate Qwen QSA pages and provide rank-local native HiSparse backing."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .checkpoints import QWEN38_FLASH_ARCHITECTURE
from .hisparse_host import _acquire_rank_backing
from .models.qwen38flash.cache import (
    QSA_DRAFT_LAYERS,
    QSA_HEAD_DIM,
    QSA_LAYERS,
    QSA_ROW_BYTES,
    QSA_TOPK_WIDTH,
    QSA_TARGET_LAYERS,
    QwenQSACacheLayout,
)
from .models.qwen38flash.capability import QwenParallelLayout

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

POLICY_ENV = "KITEPOND_HISPARSE_QWEN_HOST_POOL_POLICY"

_MODEL_GEOMETRY = {
    "model_type": "qwen4_exp_text",
    "num_hidden_layers": 48,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": QSA_HEAD_DIM,
    "max_position_embeddings": 262144,
    "indexer_budget": 2048,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_kv_heads": 1,
    "mtp_num_hidden_layers": QSA_DRAFT_LAYERS,
}


def _parallel_layout(config: VllmConfig) -> QwenParallelLayout:
    model = config.model_config
    parallel = config.parallel_config
    if model is None or model.architecture != QWEN38_FLASH_ARCHITECTURE:
        raise ValueError("Qwen HiSparse host backing requires Qwen4ExpForConditionalGeneration")
    text = model.hf_text_config
    if (
        any(getattr(text, name, None) != value for name, value in _MODEL_GEOMETRY.items())
        or str(getattr(text, "dtype", "")).removeprefix("torch.") != "bfloat16"
    ):
        raise ValueError("Qwen HiSparse host backing found an unsupported model geometry")
    expected_layers = tuple(["linear_attention"] * 3 + ["full_attention"]) * 12
    if tuple(text.layer_types) != expected_layers:
        raise ValueError("Qwen HiSparse host backing requires 36 GDN and 12 target QSA layers")
    if (
        config.cache_config.cache_dtype != "fp8"
        or config.cache_config.enable_prefix_caching is not True
        or config.attention_config.indexer_kv_dtype != "fp8"
        or config.attention_config.hisparse_config is None
        or config.speculative_config is None
        or config.speculative_config.num_speculative_tokens != 3
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.cp_kv_cache_interleave_size != 1
    ):
        raise ValueError("Qwen HiSparse requires FP8 main/indexer KV, APC, MTP3 and PP1/PCP1")
    return QwenParallelLayout(
        parallel.tensor_parallel_size,
        parallel.data_parallel_size,
        parallel.decode_context_parallel_size,
    )


def _owner_rank(config: VllmConfig) -> int:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dcp_group, get_tp_group
    from vllm.platforms import current_platform

    layout = _parallel_layout(config)
    capability = current_platform.get_device_capability()
    if capability is None or (capability.major, capability.minor) != (12, 0):
        raise ValueError("Qwen HiSparse host backing requires SM120")
    if not dist.is_initialized():
        raise ValueError("Qwen HiSparse host backing requires initialized workers")

    dp_rank = config.parallel_config.data_parallel_index
    if dp_rank is None:
        dp_rank = 0
    if type(dp_rank) is not int or not 0 <= dp_rank < layout.dp_size:
        raise ValueError("Qwen HiSparse host backing has an invalid DP owner")
    tp, dcp = get_tp_group(), get_dcp_group()
    global_rank = dist.get_rank()
    if (
        tp.world_size != layout.tp_size
        or dcp.world_size != layout.dcp_size
        or len(tp.ranks) != layout.tp_size
        or len(set(tp.ranks)) != layout.tp_size
        or len(dcp.ranks) != layout.dcp_size
        or len(set(dcp.ranks)) != layout.dcp_size
        or global_rank not in tp.ranks
        or global_rank not in dcp.ranks
        or not set(dcp.ranks) <= set(tp.ranks)
    ):
        raise ValueError("Qwen HiSparse host backing has inconsistent TP/DCP groups")
    tp_rank = tp.ranks.index(global_rank)
    group_tp_ranks = [tp.ranks.index(rank) for rank in dcp.ranks]
    owners = [layout.owner(tp_rank=rank, dp_rank=dp_rank) for rank in group_tp_ranks]
    owner = layout.owner(tp_rank=tp_rank, dp_rank=dp_rank)
    if (
        tp.rank_in_group != tp_rank
        or dcp.rank_in_group != dcp.ranks.index(global_rank)
        or any(member.kv_head != owner.kv_head for member in owners)
        or [member.dcp_rank for member in owners] != list(range(layout.dcp_size))
        or owner.dcp_rank != dcp.rank_in_group
    ):
        raise ValueError("Qwen HiSparse DCP groups must contain one KV head in rank order")
    return owner.worker_rank


def _is_draft_layer(name: str, spec) -> bool:
    marker = getattr(spec, "is_draft", None)
    if marker is not None:
        return marker is True
    return name.startswith("mtp.") or ".mtp." in name


def _validate_source(
    config: VllmConfig, cache: KVCacheConfig, size: int
) -> QwenQSACacheLayout:
    import torch
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVQuantMode,
        SparseCacheRole,
    )

    parallel = _parallel_layout(config)
    if cache.hisparse_shared_host_pool or len(cache.host_group_ids) != 1:
        raise ValueError("Qwen HiSparse requires one rank-local host source group")
    (source_id,) = cache.host_group_ids
    source_group = cache.kv_cache_groups[source_id]
    specs = source_group.kv_cache_specs
    if not isinstance(specs, dict) or len(specs) != QSA_LAYERS:
        raise ValueError("Qwen HiSparse source must contain 12 target and one draft QSA layers")
    names = source_group.layer_names
    draft_count = sum(_is_draft_layer(name, specs[name]) for name in names)
    if (
        len(names) != QSA_LAYERS
        or set(names) != set(specs)
        or draft_count != QSA_DRAFT_LAYERS
        or len(names) - draft_count != QSA_TARGET_LAYERS
        or not source_group.host_resident
        or source_group.dcp_sharded != (parallel.dcp_size > 1)
    ):
        raise ValueError("Qwen HiSparse source has incorrect target/draft or DCP ownership")

    pages = cache.hisparse_host_num_blocks
    stride = cache.hisparse_host_block_stride
    if config.cache_config.block_size != source_group.block_size:
        raise ValueError("Qwen HiSparse scheduler and source block sizes disagree")
    layout = QwenQSACacheLayout(
        block_size=source_group.block_size,
        num_blocks=pages,
        dcp_size=parallel.dcp_size,
        interleave_size=config.parallel_config.cp_kv_cache_interleave_size,
    )
    expected_dcp = parallel.dcp_size > 1
    for spec in specs.values():
        if (
            type(spec) is not AttentionSpec
            or spec.block_size != layout.block_size
            or spec.dcp_sharded != expected_dcp
            or spec.cache_role != SparseCacheRole.SPARSE
            or spec.num_kv_heads != 1
            or spec.num_heads != 1
            or spec.num_head_slots not in (None, 1)
            or spec.head_size != QSA_HEAD_DIM
            or spec.head_size_v != QSA_HEAD_DIM
            or spec.dtype != torch.uint8
            or spec.kv_quant_mode != KVQuantMode.FP8_PER_TENSOR
            or spec.tokens_per_state != 1
            or spec.num_states != layout.block_size
            or spec.state_content_size_bytes != QSA_ROW_BYTES
            or spec.page_size_bytes != layout.page_payload_bytes
            or spec.topk_buffer_width != QSA_TOPK_WIDTH
            or spec.is_index_group_leader is not True
        ):
            raise ValueError("Qwen HiSparse source does not match the FP8 QSA AttentionSpec")

    host_tensors = [tensor for tensor in cache.kv_cache_tensors if tensor.host_resident]
    if (
        type(pages) is not int
        or pages <= 0
        or stride != layout.host_block_stride
        or source_group.page_size_bytes != layout.host_block_stride
        or type(size) is not int
        or size != layout.size_bytes
        or len(host_tensors) != 1
    ):
        raise ValueError("Qwen HiSparse host size or block stride is inconsistent")
    tensor = host_tensors[0]
    if (
        tensor.size != size
        or tensor.offset != 0
        or tensor.layers != names
        or tensor.block_stride != layout.page_payload_bytes
        or tensor.layer_stride != pages * layout.page_payload_bytes
    ):
        raise ValueError("Qwen HiSparse host tensor is not contiguous LBNHC storage")
    return layout


def acquire(
    config: VllmConfig, cache: KVCacheConfig, size: int
) -> tuple[torch.Tensor, Callable[[], None]]:
    """Return native host memory after checking exact QSA and rank ownership."""
    rank = _owner_rank(config)
    layout = _parallel_layout(config)
    _validate_source(config, cache, size)
    owner = f"QwenTP{layout.tp_size}DP{layout.dp_size}DCP{layout.dcp_size}"
    return _acquire_rank_backing(
        instance_id=config.instance_id,
        rank=rank,
        size=size,
        policy_env=POLICY_ENV,
        owner=owner,
    )
