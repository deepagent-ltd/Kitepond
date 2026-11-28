# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read a bounded GLM P/D wire chunk from one TP1 prefill replica."""

from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch

from kitepond.backends.fsl2 import PartSpec
from kitepond.integrations.mooncake.window import MAX_CHUNK_BYTES

from .cold_restore import _INDEXER_KEY_BYTES, native_rank_manifest, native_rank_rows
from .import_recipe import ROW_WIDTHS, part_role, validate_part
from .layout import (
    CacheIdentity,
    CacheRole,
    Glm5NextPDLayout,
    copy_kpool_tail,
    slice_kda_conv,
    slice_kda_recurrent,
)

_FULL_STATE_FORMATS = {
    CacheRole.KDA_CONV: ((6, 24576), torch.bfloat16),
    CacheRole.KDA_RECURRENT: ((64, 128, 128), torch.float32),
    CacheRole.KPOOL_TAIL: ((2, 8, 128), torch.bfloat16),
}


@dataclass(frozen=True)
class DpPrefillLayer:
    """One already-fenced native P view with its live block order."""

    identity: CacheIdentity
    tensor: torch.Tensor
    block_ids: tuple[int, ...]
    indexer_tile_rows: int | None = None

    def __post_init__(self) -> None:
        role = self.identity.cache_role
        tensor = self.tensor
        if role in ROW_WIDTHS:
            # The initial bridge uses matching compact528 on P and D. Indexer
            # storage is FP8 keys and scales in separate contiguous arrays.
            width = 528 if role is CacheRole.MLA else 132
            if (
                tensor.dtype != torch.uint8
                or tensor.ndim != 4
                or tensor.shape[1] != 1
                or tensor.shape[2] <= 0
                or tensor.shape[3] != width
            ):
                raise ValueError("Mixed GLM handoff needs compact native P rows")
        else:
            shape, dtype = _FULL_STATE_FORMATS[role]
            if tensor.shape[1:] != shape or tensor.dtype != dtype:
                raise ValueError("Mixed GLM handoff needs full native P state")
        tile_rows = self.indexer_tile_rows
        if tile_rows is not None and (
            role is not CacheRole.INDEXER
            or type(tile_rows) is not int
            or tile_rows <= 0
            or tensor.shape[2] % tile_rows
        ):
            raise ValueError("Mixed GLM handoff received invalid native Indexer tiling")
        if type(self.block_ids) is not tuple or not self.block_ids or any(
            type(block) is not int or not 0 <= block < tensor.shape[0]
            for block in self.block_ids
        ):
            raise ValueError("Mixed GLM handoff received an invalid P block table")


def _indexer_tile_rows(
    layer: DpPrefillLayer, manager_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map a row in a manager block to a key and scale in one native tile."""
    tensor = layer.tensor
    rows_per_block = tensor.shape[2]
    tile_rows = layer.indexer_tile_rows or rows_per_block
    tiles_per_block = rows_per_block // tile_rows
    tiled = tensor.view(
        tensor.shape[0], tiles_per_block, tile_rows * tensor.shape[-1]
    )
    keys_end = tile_rows * _INDEXER_KEY_BYTES
    keys = tiled[..., :keys_end].unflatten(-1, (tile_rows, _INDEXER_KEY_BYTES))
    scales = tiled[..., keys_end:].unflatten(-1, (tile_rows, -1))
    tile = manager_rows // tile_rows
    row = manager_rows % tile_rows
    return keys, scales, tile, row


class DpPrefillSource:
    """Export a D rank's native wire recipe from one retained TP1 P lease."""

    def __init__(
        self,
        layout: Glm5NextPDLayout,
        producer_owner: int,
        rank: int,
        layers: Sequence[DpPrefillLayer],
    ) -> None:
        layout.require_decode_ready()
        if (
            type(producer_owner) is not int
            or producer_owner != layout.producer_owner
            or type(rank) is not int
            or not 0 <= rank < layout.dcp_size
            or not 0 < layout.target_valid_tokens <= 1048576
            or not layers
        ):
            raise ValueError("Mixed GLM handoff has an invalid P owner, D rank or boundary")
        self.layout = layout
        self.rank = rank
        self.layers = MappingProxyType({
            part_role(layer.identity): layer for layer in layers
        })
        if len(self.layers) != len(layers):
            raise ValueError("Mixed GLM handoff needs unique native cache identities")

    def manifest(self, *, part_bytes: int = MAX_CHUNK_BYTES) -> tuple[PartSpec, ...]:
        widths = (
            (layer.identity, layer.tensor.shape[-1]) for layer in self.layers.values()
        )
        return native_rank_manifest(self.layout, self.rank, widths, part_bytes)

    def _rank_rows(self, identity: CacheIdentity) -> int:
        return native_rank_rows(
            self.layout.valid_tokens(identity), identity.cache_role, self.rank
        )

    def read_chunk(self, part: PartSpec) -> torch.Tensor:
        identity = validate_part(part)
        layer = self.layers.get(part.role)
        if part.rank != self.rank or layer is None:
            raise ValueError("Mixed GLM handoff selected a wrong D rank or P cache identity")
        role = identity.cache_role
        if role in ROW_WIDTHS:
            result = self._read_rows(layer, part)
        else:
            result = self._read_state(layer)
        return result.contiguous().view(torch.uint8).flatten().cpu()

    def _row_addresses(
        self, layer: DpPrefillLayer, part: PartSpec,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tensor = layer.tensor
        rows_per_block = tensor.shape[2]
        start = part.index
        stop = start + part.shape[0]
        identity = layer.identity
        if stop > self._rank_rows(identity) or part.shape[1] != tensor.shape[-1]:
            raise ValueError("Mixed GLM handoff selected rows outside the valid frontier")
        local = torch.arange(start, stop, dtype=torch.int64, device=tensor.device)
        role = identity.cache_role
        if role is CacheRole.MLA:
            stripe = self.layout.interleave_size
            span = stripe * self.layout.dcp_size
            global_rows = (local // stripe) * span + stripe * self.rank + local % stripe
            first_row = (start // stripe) * span + stripe * self.rank + start % stripe
            last = stop - 1
            last_row = (last // stripe) * span + stripe * self.rank + last % stripe
        else:
            global_rows = local * self.layout.dcp_size + self.rank
            first_row = start * self.layout.dcp_size + self.rank
            last_row = (stop - 1) * self.layout.dcp_size + self.rank
        first_block = first_row // rows_per_block
        end_block = last_row // rows_per_block + 1
        blocks = layer.block_ids[first_block:end_block]
        if (
            len(blocks) != end_block - first_block
            or len(set(blocks)) != len(blocks)
            or 0 in blocks
        ):
            raise ValueError("Mixed GLM handoff needs unique initialized P source pages")
        table = torch.tensor(blocks, dtype=torch.int64, device=tensor.device)
        physical = table[global_rows // rows_per_block - first_block]
        return physical, global_rows % rows_per_block

    def _read_rows(self, layer: DpPrefillLayer, part: PartSpec) -> torch.Tensor:
        tensor = layer.tensor
        physical, rows = self._row_addresses(layer, part)
        if layer.identity.cache_role is CacheRole.INDEXER:
            keys, scales, tile, row = _indexer_tile_rows(layer, rows)
            return torch.cat((keys[physical, tile, row], scales[physical, tile, row]), dim=-1)
        return tensor[physical, 0, rows]

    def _read_state(self, layer: DpPrefillLayer) -> torch.Tensor:
        identity = layer.identity
        role = identity.cache_role
        if role is CacheRole.KDA_RECURRENT:
            slot = self.layout.committed_kda_slot
            select = slice_kda_recurrent
        else:
            slot = self.layout.conv_base_slot
            select = slice_kda_conv
        if slot >= len(layer.block_ids) or layer.block_ids[slot] <= 0:
            raise ValueError("Mixed GLM handoff has no initialized P state slot")
        source = layer.tensor[layer.block_ids[slot]]
        if role is CacheRole.KPOOL_TAIL:
            return copy_kpool_tail(
                source.transpose(0, 1), identity=identity, layout=self.layout
            )
        return select(
            source, identity=identity, layout=self.layout, dcp_rank=self.rank,
            source_committed_slot=slot,
        )
