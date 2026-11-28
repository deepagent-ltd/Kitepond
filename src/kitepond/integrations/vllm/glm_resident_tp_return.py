# SPDX-License-Identifier: Apache-2.0
"""Bind an admitted resident TP rank to one fenced DP terminal return."""

from collections.abc import Callable, Mapping
from typing import Literal

import torch

from kitepond.integrations.mooncake.live_receive import (
    RankWindowAttempt,
    ReverseRankWindowPeer,
    receive_rank_windows,
)
from kitepond.integrations.mooncake.named_control import GlmWindowControlScope
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest
from kitepond.models.glm5next.layout import CacheRole, Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan

from .glm_live_receive import _NativeGlmSink
from .glm_resident_tp_prefill import bind_resident_tp_terminal_destination


class GlmResidentTpTerminalDestination:
    """Native pages remain private until the scheduler owns all four receipts."""

    def __init__(
        self,
        runner,
        layout: Glm5NextPDLayout,
        control: GlmWindowControlScope,
        block_ids: tuple[tuple[int, ...], ...],
        tail_stamps: Mapping[str, torch.Tensor],
        *,
        request_id: str,
        transfer_id: str,
        engine_id: str,
        boot_id: str,
        local_tokens: int,
        local_prefix_sha256: str,
    ) -> None:
        transfer = runner.vllm_config.kv_transfer_config
        if (
            not control.reverse
            or control.decode_dp_owner != layout.producer_owner
            or control.source_boot_id != boot_id
            or transfer is None
            or transfer.engine_id != engine_id
            or not request_id
            or not transfer_id
            or len(local_prefix_sha256) != 64
            or any(c not in "0123456789abcdef" for c in local_prefix_sha256)
            or (local_tokens == 0 and local_prefix_sha256 != manifest_digest([]))
        ):
            raise ValueError("Resident TP destination changed its native reverse scope")
        cache = bind_resident_tp_terminal_destination(
            runner,
            layout,
            control.rank,
            block_ids,
            tail_stamps,
        )
        self.plan = GlmRankWindowPlan(cache, local_tokens)
        self._control = control
        self._transfer_id = transfer_id
        self._tail_stamps = tail_stamps
        self.sha256 = manifest_digest(
            {
                "layout": layout.to_metadata(),
                "transfer": transfer_id,
                "request": request_id,
                "engine": engine_id,
                "boot": boot_id,
                "rank": control.rank,
                "local_tokens": local_tokens,
                "local_prefix_sha256": local_prefix_sha256,
                "native_blocks": block_ids,
            }
        )

    def _seed_imported_tail(self) -> None:
        cache = self.plan.final
        boundary = cache.layout.target_valid_tokens
        for layer in cache.layers.values():
            if layer.identity.cache_role is CacheRole.KPOOL_TAIL:
                row = self._tail_stamps[layer.identity.layer_name][layer.block_ids[0]]
                row.fill_(-1)
                for position in range(boundary - boundary % 4, boundary):
                    row[position % 8] = position

    async def receive(
        self,
        attempt: RankWindowAttempt,
        pool: RegisteredWindowPool,
        peer: ReverseRankWindowPeer,
        observe: Callable[[Literal["loaded", "abort_settled"]], None],
        *,
        timeout: float,
        stream: torch.cuda.Stream | None = None,
        cow_event: torch.cuda.Event | None = None,
    ) -> None:
        self._control.check_attempt(attempt)
        layout = self.plan.final.layout
        if (attempt.request_id, attempt.transfer_id, attempt.epoch) != (
            layout.request_id,
            self._transfer_id,
            layout.epoch,
        ) or attempt.destination_sha256 != self.sha256:
            raise ValueError(
                "Resident TP import changed its admitted native destination"
            )
        sink = _NativeGlmSink(
            self.plan,
            stream,
            cow_event,
            self._seed_imported_tail,
            needs_cow=self.plan.local_tokens > 0,
        )
        await receive_rank_windows(
            attempt,
            self.plan.manifest(),
            pool,
            peer,
            sink,
            observe,
            timeout=timeout,
            reverse_peer=peer,
        )
