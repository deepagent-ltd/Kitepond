# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind one GLM DP4 prefill replica source layers directly from native cache views."""

from collections import Counter
from typing import Literal

import torch

from kitepond.models.glm5next.dp_prefill_source import DpPrefillLayer
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MLAAttentionSpec,
    MambaSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)

from .glm_native_views import _as_row_cache

P_APC_PHYSICAL_BLOCK_SIZE = 8960
P_APC_KDA_PAGE_BYTES = 4_587_520

_ATTENTION_ROLES = {CacheRole.MLA, CacheRole.INDEXER, CacheRole.KPOOL_TAIL}


def _native_byte_rows(tensor, spec, role) -> torch.Tensor:
    rows = spec.num_states
    width = 528 if role is CacheRole.MLA else 132
    if (
        spec.dtype != torch.uint8
        or spec.num_heads != 1
        or spec.state_content_size_bytes != width
        or rows <= 0
        or tensor.ndim not in (2, 3, 4)
        or tensor.ndim == 2 and tensor.shape[0] % rows
        or role is CacheRole.MLA
        and (spec.cache_dtype_str != "fp8_ds_mla" or spec.head_size != 512)
    ):
        raise ValueError("Mixed GLM P requires native compact byte rows")
    result = _as_row_cache(tensor, rows, width)
    if result.stride()[-2:] != (width, 1) or result.stride(0) < rows * width:
        raise ValueError("Mixed GLM P byte rows do not fit the registered page")
    return result


def _check_native_state_page(manager, state) -> None:
    first_byte = state.data_ptr() - manager.data_ptr()
    last_byte = first_byte + state.element_size() * (
        1 + sum((size - 1) * stride for size, stride in zip(
            state.shape[1:], state.stride()[1:], strict=True,
        ))
    )
    if (
        state.device != manager.device
        or state.untyped_storage().data_ptr() != manager.untyped_storage().data_ptr()
        or not manager.shape[0]
        or state.shape[0] != manager.shape[0]
        or state.stride(0) * state.element_size() != manager.stride(0) * manager.element_size()
        or not 0 <= first_byte < last_byte <= manager[0].numel() * manager.element_size()
    ):
        raise ValueError("Mixed GLM P state is outside its registered native page")


def _indexer_tile_rows(manager: torch.Tensor, kernel: torch.Tensor) -> int:
    """Verify the native Indexer layout before reading any key or scale bytes."""
    if kernel.ndim != 3 or kernel.shape[-2] <= 0:
        raise ValueError("Native GLM Indexer needs a non-empty kernel tile view")
    tile_rows = kernel.shape[-2]
    width = manager.shape[-1]
    tile_bytes = tile_rows * width
    manager_rows = manager.shape[2]
    tiles_per_block = manager_rows // tile_rows
    if (
        kernel.dtype != manager.dtype
        or kernel.device != manager.device
        or kernel.data_ptr() != manager.data_ptr()
        or kernel.shape[-1] != width
        or kernel.stride()[-2:] != (width, 1)
        or manager_rows % tile_rows
    ):
        raise ValueError("Native GLM Indexer kernel and manager views disagree")
    if tiles_per_block == 1:
        native_stride = manager.stride(0)
        native_blocks = manager.shape[0]
    else:
        if manager.stride(0) % tile_bytes:
            raise ValueError("Native GLM Indexer tiles do not align to manager pages")
        native_stride = tile_bytes
        tile_stride = manager.stride(0) // tile_bytes
        native_blocks = (manager.shape[0] - 1) * tile_stride + tiles_per_block
    if kernel.stride(0) != native_stride or kernel.shape[0] != native_blocks:
        raise ValueError("Native GLM Indexer tile stride does not describe manager pages")
    return tile_rows


def native_kda_block_at_boundary(
    spec: MambaSpec, blocks: tuple[int, ...], boundary: int,
) -> int:
    """Check the resident KDA page selected by the V2 runner at its frontier."""
    if type(boundary) is not int or boundary <= 0:
        raise ValueError("Mixed GLM KDA needs its accepted token boundary")
    mode = spec.mamba_cache_mode
    if mode == "none":
        slot = 0
    elif mode == "align":
        if (
            spec.num_speculative_blocks != 3
            or (spec.block_size != 256 and (
                spec.block_size != P_APC_PHYSICAL_BLOCK_SIZE
                or spec.page_size_padded != P_APC_KDA_PAGE_BYTES
            ))
        ):
            raise ValueError("Mixed GLM aligned KDA needs the Flash MTP3 checkpoint geometry")
        slot = (boundary - 1) // spec.block_size
    else:
        raise ValueError("Mixed GLM KDA has an unsupported native cache mode")
    if slot >= len(blocks) or type(blocks[slot]) is not int or blocks[slot] <= 0:
        raise ValueError("Mixed GLM KDA has no retained native page at its boundary")
    block = blocks[slot]
    if mode == "align" and blocks.count(block) != 1:
        raise ValueError("Mixed GLM aligned KDA page aliases another native slot")
    return block


def bind_dp_prefill_layers(
    runner,
    owner: int,
    block_ids: tuple[tuple[int, ...], ...],
    *,
    native_kda_boundary: int | None = None,
) -> tuple[DpPrefillLayer, ...]:
    """Bind the native tables retained by Mooncake after exact P readiness."""
    engine = runner.vllm_config
    parallel = engine.parallel_config
    if (
        type(owner) is not int
        or not 0 <= owner < 4
        or owner != parallel.data_parallel_index
        or (
            parallel.tensor_parallel_size,
            parallel.data_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        ) != (1, 4, 1, 1, 1)
        or not parallel.enable_expert_parallel
        or engine.num_speculative_tokens != 3
        or runner.block_tables.cp_size != 1
    ):
        raise ValueError("Mixed GLM source requires the live DP4/EP4 owner, TP1/MTP3")

    cache = runner.kv_cache_config
    if (
        cache.host_group_ids
        or cache.kv_cache_layout not in (None, "BLHNC")
        or type(block_ids) is not tuple
        or len(block_ids) != len(cache.kv_cache_groups)
    ):
        raise ValueError("Mixed GLM source needs the complete native P block tables")

    layers = []
    for group, blocks in zip(cache.kv_cache_groups, block_ids, strict=True):
        if group.host_resident or not group.enable_kv_transfer:
            raise ValueError("Mixed GLM P cache group is outside the resident wire profile")
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            layer = runner.compilation_config.static_forward_context[name]
            state = layer.kv_cache
            manager = runner.kv_caches_by_layer[name]
            tile_rows = None
            draft = spec.is_draft or getattr(layer, "is_draft_layer", False)
            model_role: Literal["target", "draft"] = "draft" if draft else "target"
            if isinstance(spec, MambaSpec):
                if draft or spec.mamba_type is not MambaAttentionBackendEnum.GDN_ATTN:
                    raise ValueError("Mixed GLM P expects native target KDA")
                conv, recurrent = state
                _check_native_state_page(manager, conv)
                _check_native_state_page(manager, recurrent)
                if conv.shape[1:] == (24576, 6):
                    conv = conv.transpose(1, 2)
                state_blocks = blocks
                if native_kda_boundary is not None and spec.mamba_cache_mode == "align":
                    # Both wire readers address the logical K0 slot. Keep the
                    # native allocation intact and rebind only its KDA view.
                    state_blocks = (
                        native_kda_block_at_boundary(spec, blocks, native_kda_boundary),
                    )
                for role, tensor in zip(
                    (CacheRole.KDA_CONV, CacheRole.KDA_RECURRENT),
                    (conv, recurrent), strict=True,
                ):
                    layers.append(
                        DpPrefillLayer(CacheIdentity(name, role, model_role), tensor, state_blocks)
                    )
                continue
            if isinstance(spec, CircularBufferSpec):
                if spec.block_size != 8 or spec.dcp_sharded:
                    raise ValueError("Mixed GLM source needs its replicated KPool tail")
                role = CacheRole.KPOOL_TAIL
                _check_native_state_page(manager, state)
            elif isinstance(spec, MLAAttentionSpec):
                # Flash's spec advertises DCP capability even at CP size 1.
                if spec.cache_role not in {SparseCacheRole.SPARSE, SparseCacheRole.INDEXER}:
                    raise ValueError("Mixed GLM source needs native MLA and Indexer")
                role = (
                    CacheRole.INDEXER if spec.cache_role is SparseCacheRole.INDEXER
                    else CacheRole.MLA
                )
                if spec.tokens_per_state != (4 if role is CacheRole.INDEXER else 1):
                    raise ValueError("Mixed GLM source compression differs")
                # Mooncake retains scheduler page IDs. A layer's compute
                # view may instead use subdivisions of those same pages.
                native_rows = _native_byte_rows(manager, spec, role)
                if role is CacheRole.INDEXER:
                    tile_rows = _indexer_tile_rows(native_rows, state)
                state = native_rows
            else:
                raise ValueError("Mixed GLM source has an unqualified native cache group")
            layers.append(
                DpPrefillLayer(
                    CacheIdentity(name, role, model_role), state, blocks,
                    indexer_tile_rows=tile_rows,
                )
            )

    counts = Counter((layer.identity.model_role, layer.identity.cache_role) for layer in layers)
    expected = {
        ("target", CacheRole.KDA_CONV): 34,
        ("target", CacheRole.KDA_RECURRENT): 34,
    }
    for role in _ATTENTION_ROLES:
        expected["target", role] = 11
        expected["draft", role] = 1
    if counts != expected:
        raise ValueError("Mixed GLM source omitted some of the target or draft native cache state")
    return tuple(layers)
