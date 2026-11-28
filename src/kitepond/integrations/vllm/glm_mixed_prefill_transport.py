# SPDX-License-Identifier: Apache-2.0
"""Use the native Mooncake receive loop for four admitted GLM terminal ranks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from kitepond.integrations.mooncake.live_receive import (
    AbortedRankWindows,
    FencedRankWindows,
    RankWindowAttempt,
    RankWindowSink,
    receive_rank_windows,
)
from kitepond.integrations.mooncake.named_control import (
    GlmWindowControlScope,
    connect_glm_window_peer,
)
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest

from .glm_mixed_prefill_state_restore import TerminalStatePlan
from .terminal_checkpoint import TerminalReadPermit


class _CopyTarget(Protocol):
    @property
    def complete(self) -> bool: ...

    def rank_sink(self, rank: int) -> RankWindowSink: ...


@dataclass(frozen=True)
class MixedPrefillCompletion:
    request_id: str
    reservation_sha256: str
    permit_sha256: str
    ranks: tuple[FencedRankWindows, ...]
    ready: bool

    def check(self, plan: TerminalStatePlan, permit: TerminalReadPermit) -> None:
        reservation = plan.reservation
        if (
            type(self.ranks) is not tuple
            or any(type(item) is not FencedRankWindows for item in self.ranks)
            or tuple(item.attempt for item in self.ranks) != plan.attempts
            or (self.request_id, self.reservation_sha256, self.permit_sha256)
            != (reservation.request_id, reservation.sha256, permit.sha256)
            or type(self.ready) is not bool
            or self.ready and any(item.outcome != "acked" for item in self.ranks)
        ):
            raise ValueError("Mixed P completion changed its native copy or permit")


async def receive_mixed_prefill_windows(
    native,
    *,
    plan: TerminalStatePlan,
    permit: TerminalReadPermit,
    records: tuple[tuple[dict, ...], ...],
    scopes: tuple[GlmWindowControlScope, ...],
    source_engine_id: str,
    source_bootstrap: str,
    pool: RegisteredWindowPool,
    copy: _CopyTarget,
    cancelled: Callable[[], bool],
    timeout: float,
) -> MixedPrefillCompletion:
    """Return only when four authenticated peers stop writing the allocation."""
    reservation = plan.reservation
    if (
        asyncio.get_running_loop() is not native.receiver_loop
        or type(timeout) not in (int, float)
        or not 0 < timeout <= 60
        or type(source_engine_id) is not str
        or not source_engine_id
        or len(scopes) != 4
        or len(records) != 4
        or tuple(attempt.rank for attempt in plan.attempts) != (0, 1, 2, 3)
        or any(
            type(scope) is not GlmWindowControlScope
            or scope.rank != attempt.rank
            or scope.prefill_dp_owner != reservation.owner
            or scope.source_boot_id != reservation.boot_id
            or not scope.reverse
            or not scope.matches_destination(native)
            or scope.decode_boot_id != attempt.source_boot_id
            or attempt.request_id != reservation.request_id
            or attempt.destination_sha256 != reservation.sha256
            or attempt.grant_sha256 != permit.sha256
            or attempt.manifest_sha256 != manifest_digest(rank_records)
            for attempt, scope, rank_records in zip(
                plan.attempts, scopes, records, strict=True,
            )
        )
    ):
        raise ValueError("Mixed P transport is outside its admitted native rank copy")

    completed: dict[int, FencedRankWindows] = {}
    first_fault = None
    for attempt, scope, rank_records in zip(plan.attempts, scopes, records, strict=True):
        sink = copy.rank_sink(attempt.rank)

        def observe(outcome: Literal["loaded", "abort_settled"]) -> None:
            # receive_rank_windows calls this after the actual matching peer ACK.
            if attempt.rank in completed or outcome not in ("loaded", "abort_settled"):
                raise ValueError("Mixed P rank posted duplicate or invalid settlement")
            completed[attempt.rank] = FencedRankWindows(
                attempt, "acked" if outcome == "loaded" else "abort_settled",
            )

        try:
            async with connect_glm_window_peer(
                native, source_engine_id, source_bootstrap, scope,
                discovery_timeout=timeout,
            ) as peer:
                if first_fault is not None or cancelled():
                    stopped = await asyncio.wait_for(peer.abort(attempt, pool.pool_id), timeout)
                    if type(stopped) is not AbortedRankWindows or stopped.attempt != attempt:
                        raise ValueError("Mixed P abort did not stop the admitted rank")
                    await asyncio.to_thread(sink.fence)
                    proof = FencedRankWindows(attempt, "abort_settled")
                    await asyncio.wait_for(peer.settle(proof), timeout)
                    observe("abort_settled")
                else:
                    await receive_rank_windows(
                        attempt, rank_records, pool, peer, sink, observe,
                        timeout=timeout, reverse_peer=peer,
                    )
        except Exception as error:
            if first_fault is None:
                first_fault = error

    if len(completed) != 4:
        raise RuntimeError("Mixed P retains pages while a native rank is unsettled") from first_fault
    if first_fault is None and not cancelled() and not copy.complete:
        raise RuntimeError("Mixed P should not publish an incomplete resident copy")
    receipt = MixedPrefillCompletion(
        reservation.request_id,
        reservation.sha256,
        permit.sha256,
        tuple(completed[rank] for rank in range(4)),
        first_fault is None and not cancelled() and copy.complete,
    )
    receipt.check(plan, permit)
    return receipt
