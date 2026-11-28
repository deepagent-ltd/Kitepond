# SPDX-License-Identifier: Apache-2.0
"""Read a TP/DCP prefill rank's settled resident GLM K0 cache pages."""

from collections import Counter
from collections.abc import Mapping

import torch

from kitepond.core.readiness import ReadyReceipt
from kitepond.models.glm5next.cold_restore import ColdRestoreLayout, RestoreLayer
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)

from .glm_dcp_prefill_dp_decode import GlmDcpPrefillDpDecodeScope
from .glm_dp_prefill_views import _indexer_tile_rows, _native_byte_rows


def bind_resident_tp_prefill_tail_writers(runner) -> dict[str, torch.Tensor]:
    """Bind actual native writers during initialization, before CUDA graph capture."""
    context = runner.compilation_config.static_forward_context
    tails = {}
    for group in runner.kv_cache_config.kv_cache_groups:
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if isinstance(spec, CircularBufferSpec):
                tails[name] = context[name]
    if len(tails) != 12:
        raise ValueError("GLM resident TP prefill needs all native KPool writers")
    if any(
        getattr(layer, "kpool_write_positions", None) is not None
        or not callable(getattr(layer, "bind_kpool_write_positions", None))
        for layer in tails.values()
    ):
        raise ValueError("Resident TP prefill requires unbound native KPool writers")
    stamps = {}
    for name, layer in tails.items():
        cache = layer.kv_cache
        stamp = torch.full(
            (cache.shape[0], cache.shape[2]), -1, dtype=torch.int32, device=cache.device
        )
        layer.bind_kpool_write_positions(stamp)
        stamps[name] = stamp
    return stamps


def bind_resident_tp_prefill_k0(
    runner,
    scope: GlmDcpPrefillDpDecodeScope,
    receipt: ReadyReceipt,
    block_ids: tuple[tuple[int, ...], ...],
    kda_blocks: Mapping[str, int],
    tail_stamps: Mapping[str, torch.Tensor],
) -> ColdRestoreLayout:
    """Bind a retained rank only after its native post-write K0 proof."""
    identity, layout = scope.transfer, scope.layout
    transfer = runner.vllm_config.kv_transfer_config
    if (
        transfer is None
        or transfer.engine_id != identity.source_engine_id
        or transfer.kv_role not in ("kv_producer", "kv_both")
        or (
            receipt.attempt.request_id,
            receipt.attempt.transfer_id,
            receipt.attempt.epoch,
        )
        != (identity.request_id, identity.transfer_id, identity.epoch)
        or (receipt.target_valid_tokens, receipt.draft_valid_tokens)
        != (layout.target_valid_tokens, layout.draft_valid_tokens)
    ):
        raise ValueError("GLM K0 source differs from its resident TP4/DCP4 READY")
    return _bind_resident_tp_k0_layout(
        runner,
        layout,
        receipt.rank,
        block_ids,
        kda_blocks,
        tail_stamps,
    )


def bind_resident_tp_terminal_destination(
    runner,
    layout,
    rank: int,
    block_ids: tuple[tuple[int, ...], ...],
    tail_stamps: Mapping[str, torch.Tensor],
) -> ColdRestoreLayout:
    """Address retained, writable P pages before their first imported read."""
    transfer = runner.vllm_config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_role not in ("kv_consumer", "kv_both")
        or layout.committed_kda_slot != 0
        or layout.target_valid_tokens != layout.draft_valid_tokens
        or layout.boundary_status != "decode_ready"
    ):
        raise ValueError(
            "GLM resident TP return needs its native consumer and accepted slot"
        )
    return _bind_resident_tp_k0_layout(
        runner,
        layout,
        rank,
        block_ids,
        None,
        tail_stamps,
    )


def _bind_resident_tp_k0_layout(
    runner,
    layout,
    rank,
    block_ids,
    kda_blocks,
    tail_stamps,
) -> ColdRestoreLayout:
    config, cache = runner.vllm_config, runner.kv_cache_config
    parallel, tables = config.parallel_config, runner.block_tables
    if (
        (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
            parallel.cp_kv_cache_interleave_size,
            parallel.data_parallel_index,
        )
        != (4, 1, 1, 1, 4, 4, 0)
        or not parallel.enable_expert_parallel
        or config.num_speculative_tokens != 3
        or (tables.cp_rank, tables.cp_size, tables.cp_interleave) != (rank, 4, 4)
        or cache.host_group_ids
        or cache.kv_cache_layout not in (None, "BLHNC")
        or config.cache_config.get_resolved_kv_cache_layout().name != "BLHNC"
        or len(block_ids) != len(cache.kv_cache_groups)
    ):
        raise ValueError("GLM K0 cache differs from its resident TP4/DCP4 role")

    layers = []
    used_kda, used_tails = set(), set()
    context = runner.compilation_config.static_forward_context
    boundary = layout.target_valid_tokens
    tail_start = boundary - boundary % 4
    for group, blocks in zip(cache.kv_cache_groups, block_ids, strict=True):
        if group.host_resident or not group.enable_kv_transfer:
            raise ValueError("GLM resident TP prefill expected native device groups")
        for name in group.layer_names:
            layer = context[name]
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            model = "draft" if spec.is_draft or layer.is_draft_layer else "target"
            state = layer.kv_cache
            tile_rows = None
            if isinstance(spec, MambaSpec):
                if kda_blocks is None:
                    if len(blocks) != 4 or len(set(blocks)) != 4:
                        raise ValueError(
                            "GLM TP terminal destination needs four native KDA slots"
                        )
                    block = blocks[0]
                else:
                    block = kda_blocks.get(name)
                if (
                    model != "target"
                    or spec.mamba_type is not MambaAttentionBackendEnum.GDN_ATTN
                    or block is None
                    or block not in blocks
                    or not 0 < block < len(state[0])
                    or block >= len(state[1])
                ):
                    raise ValueError(
                        "GLM resident TP prefill lost its actual K0 KDA slot"
                    )
                used_kda.add(name)
                for role, tensor in zip(
                    (CacheRole.KDA_CONV, CacheRole.KDA_RECURRENT),
                    state,
                    strict=True,
                ):
                    layers.append(
                        RestoreLayer(CacheIdentity(name, role, model), tensor, (block,))
                    )
                continue
            if isinstance(spec, CircularBufferSpec):
                stamps = tail_stamps.get(name)
                if (
                    spec.block_size != 8
                    or spec.dcp_sharded
                    or len(blocks) != 1
                    or not 0 < blocks[0] < len(state)
                    or stamps is None
                    or stamps.shape != (len(state), 8)
                    or stamps.dtype != torch.int32
                    or stamps.device != state.device
                ):
                    raise ValueError(
                        "GLM resident TP prefill lost its native KPool ring"
                    )
                if kda_blocks is not None:
                    observed = stamps[blocks[0]].tolist()
                    if any(
                        observed[position % 8] != position
                        for position in range(tail_start, boundary)
                    ):
                        raise ValueError(
                            "GLM TP prefill KPool rows were not written at its READY frontier"
                        )
                used_tails.add(name)
                role = CacheRole.KPOOL_TAIL
            elif isinstance(spec, MLAAttentionSpec) and spec.dcp_sharded:
                if spec.cache_role is SparseCacheRole.SPARSE:
                    role = CacheRole.MLA
                elif spec.cache_role is SparseCacheRole.INDEXER:
                    role = CacheRole.INDEXER
                else:
                    raise ValueError(
                        "GLM resident TP prefill needs native MLA or Indexer"
                    )
                rows = _native_byte_rows(
                    runner.kv_caches_by_layer[name],
                    spec,
                    role,
                )
                if role is CacheRole.INDEXER:
                    tile_rows = _indexer_tile_rows(rows, state)
                state = rows
            else:
                raise ValueError(
                    "GLM resident TP prefill has an unqualified cache layer"
                )
            layers.append(
                RestoreLayer(CacheIdentity(name, role, model), state, blocks, tile_rows)
            )

    expected = {
        ("target", CacheRole.KDA_CONV): 34,
        ("target", CacheRole.KDA_RECURRENT): 34,
    }
    for role in (CacheRole.MLA, CacheRole.INDEXER, CacheRole.KPOOL_TAIL):
        expected["target", role] = 11
        expected["draft", role] = 1
    if (
        Counter(
            (layer.identity.model_role, layer.identity.cache_role) for layer in layers
        )
        != expected
        or (kda_blocks is not None and used_kda != kda_blocks.keys())
        or used_tails != tail_stamps.keys()
    ):
        raise ValueError("GLM resident TP source lost native target or draft state")
    return ColdRestoreLayout(layout, rank, layers)
