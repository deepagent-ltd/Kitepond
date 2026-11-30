# SPDX-License-Identifier: Apache-2.0
"""Use the native Mooncake receive loop for four admitted GLM terminal ranks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import Event, get_ident
from time import monotonic_ns
from typing import TYPE_CHECKING, Literal, Protocol

import torch

from kitepond.integrations.mooncake.live_receive import (
    AbortedRankWindows,
    FencedRankWindows,
    RankWindowAttempt,
    RankWindowSink,
    mooncake_receive_pool,
    receive_rank_windows,
)
from kitepond.integrations.mooncake.named_control import (
    GlmWindowControlScope,
    connect_glm_window_peer,
)
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest

from kitepond.models.glm5next.live_windows import rank_window_records

from .glm_mixed_prefill_lifetime import MixedPrefillLifetime, MixedPrefillOwnerLifetime
from .glm_mixed_prefill_state_restore import TerminalStatePlan
from .glm_mixed_return_state import MixedPrefillReservation
from .terminal_checkpoint import TerminalReadPermit

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from .glm_mixed_prefill_receive import _BoundPrefillRestore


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
            tuple(attempt.rank for attempt in plan.attempts) != (0, 1, 2, 3)
            or type(self.ranks) is not tuple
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
        or native.engine_id != reservation.engine_id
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
    ready = first_fault is None and not cancelled()
    if ready and not copy.complete:
        raise RuntimeError("Mixed P should not publish an incomplete resident copy")
    receipt = MixedPrefillCompletion(
        reservation.request_id,
        reservation.sha256,
        permit.sha256,
        tuple(completed[rank] for rank in range(4)),
        ready,
    )
    receipt.check(plan, permit)
    return receipt


@dataclass
class _Flight:
    bound: _BoundPrefillRestore
    cancel: Event
    pool: RegisteredWindowPool
    future: Future[MixedPrefillCompletion] | None = None


class NativeMixedPrefillTransport:
    """Owner-thread bookkeeping for actual resident copies and their scratch."""

    def __init__(
        self,
        native,
        lifetime: MixedPrefillOwnerLifetime,
        compute_stream: torch.cuda.Stream,
        scopes: tuple[GlmWindowControlScope, ...],
        source_bootstrap: str,
    ) -> None:
        role = lifetime.role
        if (
            not role.is_owner
            or native.engine_id != role.worker_engine_id
            or not native.receiver_loop.is_running()
            or not isinstance(compute_stream, torch.cuda.Stream)
            or tuple(scope.rank for scope in scopes) != (0, 1, 2, 3)
            or any(not scope.matches_source(native) or scope.reverse for scope in scopes)
        ):
            raise ValueError("Mixed P transport needs its live native owner and compute stream")
        self._native, self._lifetime = native, lifetime
        self._compute_stream = compute_stream
        self._reverse = tuple(replace(scope, reverse=True) for scope in scopes)
        self._source_bootstrap = source_bootstrap
        self._thread = get_ident()
        self._zero: dict[str, tuple[MixedPrefillReservation, torch.cuda.Event]] = {}
        self._flights: dict[str, _Flight] = {}

    def _check_thread(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError("Mixed P transport must be called by its owner thread")

    def observe_after_native_zero(self, output: SchedulerOutput) -> MixedPrefillLifetime | None:
        """Called at the native connector step after the runner zeroes pages."""
        self._check_thread()
        step = self._lifetime.observe(output)
        if step is None:
            return
        for reservation in step.cancelling:
            self._zero.pop(reservation.request_id, None)
            self.cancel(reservation)
        for reservation in step.initializing:
            event = torch.cuda.Event()
            event.record(self._compute_stream)
            self._zero[reservation.request_id] = reservation, event
        return step

    def submit(self, bound: _BoundPrefillRestore, timeout: float) -> None:
        """Start exactly one previously initialized native destination."""
        self._check_thread()
        reservation = bound.plan.reservation
        req_id = reservation.request_id
        flight = self._flights.get(req_id)
        if flight is not None:
            if (flight.bound.plan, flight.bound.permit) != (bound.plan, bound.permit):
                raise ValueError("Mixed P already owns another active destination")
            return
        zero = self._zero.get(req_id)
        if (zero is None or zero[0] != reservation
            or type(timeout) not in (int, float) or not 0 < timeout <= 60):
            raise ValueError("Mixed P transfer has no exact native zero event")
        cancel = Event()

        def stop_requested() -> bool:
            return (
                cancel.is_set()
                or self._lifetime.cancellation_pending(reservation)
                or monotonic_ns() >= bound.deadline_monotonic_ns
            )

        copy_stream = torch.cuda.Stream(device=self._compute_stream.device)
        pool = mooncake_receive_pool(self._native.engine, 2)
        try:
            copy = bound.begin(self._lifetime, copy_stream, zero[1], stop_requested)
        except BaseException:
            pool.close()
            raise
        records = tuple(
            rank_window_records(tuple(("final", part) for part in copy.rank_sink(rank).parts))
            for rank in range(4)
        )
        flight = _Flight(bound, cancel, pool)
        self._flights[req_id] = flight
        del self._zero[req_id]

        async def run() -> MixedPrefillCompletion:
            receipt = await receive_mixed_prefill_windows(
                self._native,
                plan=bound.plan, permit=bound.permit, records=records,
                scopes=self._reverse, source_engine_id=self._lifetime.role.d_engine_id,
                source_bootstrap=self._source_bootstrap, pool=pool, copy=copy,
                cancelled=stop_requested,
                timeout=timeout,
            )
            pool.close()
            return receipt

        flight.future = asyncio.run_coroutine_threadsafe(run(), self._native.receiver_loop)

    def cancel(self, reservation: MixedPrefillReservation) -> bool:
        """Stop admitting new writes without cancelling or releasing in-flight DMA."""
        self._check_thread()
        flight = self._flights.get(reservation.request_id)
        if flight is None:
            return False
        if flight.bound.plan.reservation != reservation:
            raise ValueError("Mixed P cancellation changed its live destination")
        first = not flight.cancel.is_set()
        flight.cancel.set()
        return first

    def seal_unopened(self, reservation: MixedPrefillReservation) -> None:
        """Close only when the transport never opened a scratch window."""
        self._check_thread()
        req_id = reservation.request_id
        if req_id in self._flights:
            raise ValueError("Mixed P transfer has already opened its native write")
        zero = self._zero.get(req_id)
        if zero is not None and zero[0] != reservation:
            raise ValueError("Mixed P cancel changed its initialized native destination")
        self._lifetime.retire_unopened(reservation)
        self._zero.pop(req_id, None)

    def poll(self, reservation: MixedPrefillReservation) -> MixedPrefillCompletion | None:
        self._check_thread()
        flight = self._flights.get(reservation.request_id)
        if flight is None:
            return None
        if flight.bound.plan.reservation != reservation:
            raise ValueError("Mixed P poll changed its live destination")
        future = flight.future
        return future.result() if future is not None and future.done() else None

    def retire(self, reservation: MixedPrefillReservation, accepted: MixedPrefillCompletion) -> bool:
        """Drop ownership only on the scheduler's exact fenced-result acknowledgment."""
        self._check_thread()
        if reservation.request_id not in self._flights:
            return False
        if self.poll(reservation) != accepted or type(accepted) is not MixedPrefillCompletion:
            raise ValueError("Mixed P retirement lacks the incoming completion acknowledgment")
        self._lifetime.retire_settled(reservation)
        del self._flights[reservation.request_id]
        return True
