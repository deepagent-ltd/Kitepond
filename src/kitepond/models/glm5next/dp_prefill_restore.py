# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply four native GLM terminal streams to one private DP prefill allocation."""

from collections.abc import Sequence
from threading import Lock

import torch

from kitepond.backends.fsl2 import PartSpec
from kitepond.integrations.mooncake.window import WINDOW_BYTES, WINDOW_CHUNKS

from .dp_prefill_source import DpPrefillLayer, DpPrefillSource, _indexer_tile_rows
from .layout import CacheRole, Glm5NextPDLayout


class DpPrefillRestore:
    """Restore into one retained P allocation before its scheduler may reuse it."""

    def __init__(
        self, layout: Glm5NextPDLayout, owner: int, layers: Sequence[DpPrefillLayer]
    ) -> None:
        if layout.committed_kda_slot != 0:
            raise ValueError("GLM mixed restore needs the native P K0 slot")
        self._plans = tuple(
            DpPrefillSource(layout, owner, rank, layers) for rank in range(layout.dcp_size)
        )
        self._parts = tuple(plan.manifest() for plan in self._plans)
        self._next = [0] * layout.dcp_size
        self._tails: set[str] = set()
        self._failed = False
        self._lock = Lock()

    def manifest(self, rank: int) -> tuple[PartSpec, ...]:
        if type(rank) is not int or not 0 <= rank < len(self._parts):
            raise ValueError("GLM mixed restore has no such native D rank")
        return self._parts[rank]

    def scatter_window(
        self, rank: int, parts: tuple[PartSpec, ...], payload: torch.Tensor
    ) -> int:
        """Scatter one validated rank window and prove its native storage readback."""
        expected = self.manifest(rank)
        with self._lock:
            if self._failed:
                raise RuntimeError("GLM mixed restore allocation has failed")
            start = self._next[rank]
            size = sum(part.nbytes for part in parts)
            if (
                not 0 < len(parts) <= WINDOW_CHUNKS
                or expected[start : start + len(parts)] != parts
                or payload.device.type != "cpu"
                or payload.dtype != torch.uint8
                or payload.ndim != 1
                or not payload.is_contiguous()
                or payload.storage_offset() % 4
                or not 0 < payload.numel() == size <= WINDOW_BYTES
            ):
                self._failed = True
                raise ValueError("GLM mixed restore lost its exact bounded rank window")
            try:
                with torch.no_grad():
                    offset = 0
                    for part in parts:
                        next_offset = offset + part.nbytes
                        self._write(rank, part, payload[offset:next_offset])
                        offset = next_offset
            except BaseException:
                # Already-written pages stay private until the caller settles
                # every active remote write and releases this allocation.
                self._failed = True
                raise
            self._next[rank] += len(parts)
        return size

    @property
    def complete(self) -> bool:
        """All stored bytes checked. The scheduler still owns publication."""
        with self._lock:
            return not self._failed and all(
                count == len(parts) for count, parts in zip(self._next, self._parts)
            )

    def _write(self, rank: int, part: PartSpec, raw: torch.Tensor) -> None:
        plan = self._plans[rank]
        layer = plan.layers[part.role]
        role = layer.identity.cache_role
        tensor = layer.tensor
        data = raw.view(tensor.dtype).reshape(part.shape).to(tensor.device)
        if role in (CacheRole.MLA, CacheRole.INDEXER):
            pages, rows = plan._row_addresses(layer, part)
            if role is CacheRole.MLA:
                tensor[pages, 0, rows] = data
            else:
                keys, scales, tile, row = _indexer_tile_rows(layer, rows)
                key_width = keys.shape[-1]
                keys[pages, tile, row] = data[:, :key_width]
                scales[pages, tile, row] = data[:, key_width:]
        else:
            block = layer.block_ids[0]
            if not block:
                raise ValueError("GLM mixed restore has no live P K0 block")
            if role is CacheRole.KDA_CONV:
                width = data.shape[1] // 3
                tensor[block].view(data.shape[0], 3, -1)[
                    :, :, rank * width : (rank + 1) * width
                ] = data.view(data.shape[0], 3, width)
            elif role is CacheRole.KDA_RECURRENT:
                heads = data.shape[0]
                tensor[block, rank * heads : (rank + 1) * heads] = data
            elif part.role not in self._tails:
                tensor[block] = data.transpose(0, 1)
                self._tails.add(part.role)

        if not torch.equal(plan.read_chunk(part), raw):
            raise ValueError(f"GLM mixed restore readback differs for {part.role}")
