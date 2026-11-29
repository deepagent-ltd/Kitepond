# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use one fenced native DP source lease for four Mooncake DCP writers."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch

from kitepond.core.readiness import ReadyAttempt
from kitepond.integrations.mooncake.live_receive import (
    NativeRankWindowWriter,
    RankWindowAttempt,
    mooncake_receive_pool,
)
from kitepond.integrations.mooncake.named_control import GlmWindowControlHandler
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest
from kitepond.models.glm5next.dp_prefill_source import DpPrefillLayer, DpPrefillSource
from kitepond.models.glm5next.layout import CacheRole, Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    SendBlockMeta,
)

from .glm_dp_prefill_views import bind_dp_prefill_layers
from .glm_k0_runtime import GlmK0ResidentFence


def _native_prefill_sender(worker, mixed_bidirectional: bool) -> bool:
    if worker.is_kv_consumer:
        return False
    if mixed_bidirectional:
        return (
            not worker.is_kv_producer
            and getattr(worker, "sender_loop", None) is not None
            and getattr(worker, "receiver_loop", None) is not None
        )
    return worker.is_kv_producer


def _lookup_native_send(worker, ready: ReadyAttempt) -> SendBlockMeta:
    if asyncio.get_running_loop() is not worker.sender_loop:
        raise RuntimeError("Mixed GLM P source must use its native sender loop")
    send = worker.reqs_need_send.get(ready.transfer_id)
    if (
        type(send) is not SendBlockMeta
        or (send.p_req_id, send.transfer_id) != (ready.request_id, ready.transfer_id)
    ):
        raise ValueError("Mixed GLM P has no matching native sender allocation")
    return send


def _require_unborrowed_send(worker, ready: ReadyAttempt, send: SendBlockMeta) -> None:
    if (
        _lookup_native_send(worker, ready) is not send
        or not send.ready.is_set()
        or send.sending
        or send.sent
        or not isfinite(send.expire_time)
        or perf_counter() >= send.expire_time
    ):
        raise ValueError("Mixed GLM P native sender allocation is unavailable")


@dataclass(frozen=True)
class _NativeSendLoan:
    worker: object
    ready: ReadyAttempt
    send: SendBlockMeta

    def retain(self) -> None:
        _require_unborrowed_send(self.worker, self.ready, self.send)
        self.send.sending += 1

    def release(self, _committed: bool) -> None:
        if (
            _lookup_native_send(self.worker, self.ready) is not self.send
            or self.send.sending != 1
        ):
            raise RuntimeError("Mixed GLM P lost its retained native sender loan")
        self.send.sending -= 1
        del self.worker.reqs_need_send[self.ready.transfer_id]
        self.worker.finished_sending_reqs.add(self.send.p_req_id)


class GlmDpPrefillHandoff:
    """One request on the native producer sender loop after its write fence."""

    def __init__(
        self,
        ready: ReadyAttempt,
        layout: Glm5NextPDLayout,
        *,
        owner: int,
        source_boot_id: str,
        decode_host: str,
        layers: Sequence[DpPrefillLayer],
        engine,
        pool: RegisteredWindowPool,
        release_native: Callable[[bool], None],
        timeout: float,
    ) -> None:
        if (
            (ready.request_id, ready.epoch) != (layout.request_id, layout.epoch)
            or not source_boot_id
            or not decode_host
            or not callable(release_native)
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Invalid mixed GLM native lease and admission")
        self._plans = {
            rank: GlmRankWindowPlan(DpPrefillSource(layout, owner, rank, layers), 0)
            for rank in range(layout.dcp_size)
        }
        self._ready = ready
        self._boot = source_boot_id
        self._host = decode_host
        self._engine = engine
        self._pool = pool
        self._release_native = release_native
        self._timeout = timeout
        self._loop = asyncio.get_running_loop()
        self._writers: dict[int, NativeRankWindowWriter] = {}
        self._settled: dict[int, bool] = {}
        self._released = False
        self._retiring = False
        self._expiration: asyncio.Task[None] | None = None

    @classmethod
    async def from_fenced_send(
        cls,
        ready: ReadyAttempt,
        layout: Glm5NextPDLayout,
        *,
        runner,
        worker,
        source_boot_id: str,
        decode_host: str,
        pool: RegisteredWindowPool,
        wait_final_write: Callable[[str], GlmK0ResidentFence],
        timeout: float,
        mixed_bidirectional: bool = False,
    ) -> GlmDpPrefillHandoff:
        """Retain producer blocks after the caller proves the final model write."""
        if (
            asyncio.get_running_loop() is not worker.sender_loop
            or worker.tp_size != 1
            or worker.tp_rank != 0
            or not _native_prefill_sender(worker, mixed_bidirectional)
            or not callable(wait_final_write)
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Mixed GLM P requires its native resident sender")
        send = _lookup_native_send(worker, ready)
        await asyncio.wait_for(send.ready.wait(), timeout)
        _require_unborrowed_send(worker, ready, send)

        cache = runner.kv_cache_config
        group_ids = cache.transfer_group_ids
        if len(send.local_block_ids) != len(group_ids):
            raise ValueError("Mixed GLM P native sender lost its transfer groups")
        by_group = dict(zip(group_ids, send.local_block_ids, strict=True))
        blocks = tuple(
            tuple(by_group.get(group, ()))
            for group in range(len(cache.kv_cache_groups))
        )
        fence = wait_final_write(ready.request_id)
        if (
            type(fence) is not GlmK0ResidentFence
            or type(fence.event) is not torch.cuda.Event
            or fence.event.device != runner.device
            or not fence.event.cuda_event
        ):
            raise TypeError("Mixed GLM P needs its completed native prefill fence")
        final = fence.chunk
        if (
            final.route.ticket.attempt != ready
            or not final.final
            or final.end != layout.target_valid_tokens
        ):
            raise ValueError(
                "Mixed GLM P final writer differs from the admitted boundary"
            )
        if perf_counter() >= send.expire_time:
            raise TimeoutError("Mixed GLM P final write missed the sender lease")
        layers = bind_dp_prefill_layers(
            runner, worker.dp_rank, blocks,
            native_kda_boundary=final.end if mixed_bidirectional else None,
        )

        # K0 must transfer the physical GDN slot observed by the model, for
        # both convolution and recurrent state, before the source lease is held.
        observed = dict(fence.kda_blocks)
        kda_layers = set()
        for layer in layers:
            identity = layer.identity
            if identity.cache_role not in (CacheRole.KDA_CONV, CacheRole.KDA_RECURRENT):
                continue
            kda_layers.add(identity.layer_name)
            slot = (
                layout.conv_base_slot
                if identity.cache_role == CacheRole.KDA_CONV
                else layout.committed_kda_slot
            )
            if (
                slot >= len(layer.block_ids)
                or observed.get(identity.layer_name) != layer.block_ids[slot]
            ):
                raise ValueError("Mixed GLM P fence differs from retained KDA blocks")
        if observed.keys() != kda_layers or len(observed) != len(fence.kda_blocks):
            raise ValueError("Mixed GLM P fence lacks a unique KDA witness per layer")

        loan = _NativeSendLoan(worker, ready, send)
        handoff = cls(
            ready,
            layout,
            owner=worker.dp_rank,
            source_boot_id=source_boot_id,
            decode_host=decode_host,
            layers=layers,
            engine=worker.engine,
            pool=pool,
            release_native=loan.release,
            timeout=timeout,
        )
        loan.retain()
        handoff._expiration = asyncio.create_task(handoff._expire(send))
        return handoff

    async def _expire(self, send: SendBlockMeta) -> None:
        while (remaining := send.expire_time - perf_counter()) > 0:
            await asyncio.sleep(remaining)
        self._retiring = True
        try:
            for rank in self._plans:
                if rank in self._settled:
                    continue
                writer = self._writers.get(rank)
                if writer is None:
                    self._settle(rank, False)
                else:
                    # The writer lock is held through DMA. An uncertain write
                    # keeps the native loan pinned for diagnosis.
                    await writer.abandon()
        except (RuntimeError, ValueError) as error:
            self._loop.call_exception_handler(
                {
                    "message": "Mixed GLM P cannot expire an unsettled native loan",
                    "exception": error,
                }
            )

    def _current(self, attempt: RankWindowAttempt) -> bool:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("Mixed GLM source belongs to its native sender loop")
        ready = self._ready
        return (
            (
                attempt.request_id,
                attempt.transfer_id,
                attempt.epoch,
                attempt.grant_sha256,
                attempt.source_boot_id,
            )
            == (
                ready.request_id,
                ready.transfer_id,
                ready.epoch,
                ready.lease_sha256,
                self._boot,
            )
            and attempt.mla_rank_digests is None
            and attempt.rank in self._plans
        )

    def lookup(self, attempt: RankWindowAttempt) -> NativeRankWindowWriter | None:
        if not self._current(attempt):
            return None
        writer = self._writers.get(attempt.rank)
        return writer if writer is not None and writer.attempt == attempt else None

    async def open_writer(
        self, attempt: RankWindowAttempt, destination: tuple[str, int, str]
    ) -> NativeRankWindowWriter | None:
        if not self._current(attempt) or destination[0] != self._host:
            return None
        rank = attempt.rank
        if rank in self._writers:
            existing = self.lookup(attempt)
            if existing is not None and existing.session.destination == destination:
                return existing
            return None
        if self._released or self._retiring or rank in self._settled:
            return None
        plan = self._plans[rank]
        manifest = plan.manifest()
        if manifest_digest(manifest) != attempt.manifest_sha256:
            return None

        def release_rank() -> None:
            self._settle(rank, writer.session.committed)

        writer = NativeRankWindowWriter(
            attempt,
            manifest,
            self._engine,
            self._pool,
            destination=destination,
            pack=plan.pack,
            release_source=release_rank,
            timeout=self._timeout,
        )
        self._writers[rank] = writer
        return writer

    async def cancel_unopened(
        self, attempt: RankWindowAttempt, destination: tuple[str, int, str]
    ) -> bool:
        if (
            not self._current(attempt)
            or destination[0] != self._host
            or attempt.rank in self._writers
            or manifest_digest(self._plans[attempt.rank].manifest())
            != attempt.manifest_sha256
        ):
            return False
        self._settle(attempt.rank, False)
        return True

    def _settle(self, rank: int, committed: bool) -> None:
        if type(rank) is not int or rank not in self._plans or type(committed) is not bool:
            raise ValueError("Mixed GLM settlement has an unknown rank or disposition")
        if self._settled.setdefault(rank, committed) != committed:
            raise ValueError("Mixed GLM rank changed its settlement")
        if not self._released and self._settled.keys() == self._plans.keys():
            # A rank's COMMIT finishes reading native P bytes. D has its own
            # import fence and must publish READY independently.
            self._release_native(all(self._settled.values()))
            self._released = True
            expiration = self._expiration
            if expiration is not None and expiration is not asyncio.current_task():
                expiration.cancel()


@dataclass
class _FencedSource:
    fence: GlmK0ResidentFence
    layout: Glm5NextPDLayout
    published: float
    lock: asyncio.Lock
    handoff: GlmDpPrefillHandoff | None = None


class GlmDpPrefillSources:
    """Keep one registered source and one native loan shared by four D ranks."""

    def __init__(
        self, worker, scopes, decode_host: str, *, timeout: float,
        mixed_bidirectional: bool = False,
    ) -> None:
        if (
            tuple(scope.rank for scope in scopes) != (0, 1, 2, 3)
            or len({scope.source_boot_id for scope in scopes}) != 1
            or len({scope.decode_boot_id for scope in scopes}) != 1
            or any(
                scope.prefill_dp_owner != worker.dp_rank
                or not scope.matches_source(worker)
                or not scope.forward_abort
                for scope in scopes
            )
            or not _native_prefill_sender(worker, mixed_bidirectional)
            or not decode_host
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Mixed P needs its actual DP owner and four D scopes")
        self._worker = worker
        self._mixed_bidirectional = mixed_bidirectional
        self._source_boot = scopes[0].source_boot_id
        self._decode_boot = scopes[0].decode_boot_id
        self._decode_host = decode_host
        self._timeout = timeout
        self._runner = None
        self._runtime = None
        self._pool = mooncake_receive_pool(worker.engine, 1)
        self._proofs: dict[str, _FencedSource] = {}
        self._lock = threading.Lock()
        try:
            self._handlers = tuple(
                GlmWindowControlHandler(
                    worker,
                    scope,
                    self.lookup,
                    admit_source=self.open_writer,
                    cancel_unopened=self.cancel_unopened,
                    reject_native_requests=True,
                )
                for scope in scopes
            )
        except BaseException:
            self._pool.close()
            raise

    def bind_runner(self, runner, runtime) -> None:
        if self._runner is not None or runner.kitepond_k0 is not runtime:
            raise ValueError("Mixed P native runner changed after startup")
        if (
            runner.vllm_config.parallel_config.data_parallel_index
            != self._worker.dp_rank
        ):
            raise ValueError("Mixed P runner has another actual DP owner")
        self._runner, self._runtime = runner, runtime

    def collect(self) -> None:
        runtime = self._runtime
        if runtime is None:
            raise ValueError("Mixed P source has no active native model runner")
        collected = {}
        for fence in runtime.collect_resident_fences():
            chunk = fence.chunk
            route = chunk.route
            ready = route.ticket.attempt
            if (
                not chunk.final
                or route.grant.boot_id != self._decode_boot
                or ready.transfer_id in collected
                or ready.request_id != chunk.request_id
            ):
                raise ValueError("Mixed P source fence changed its D lease")
            layout = Glm5NextPDLayout(
                ready.request_id,
                runtime.model_sha256,
                runtime.config_sha256,
                self._worker.dp_rank,
                ready.epoch,
                chunk.end,
                chunk.end,
                0,
                "decode_ready",
            )
            collected[ready.transfer_id] = _FencedSource(
                fence, layout, perf_counter(), asyncio.Lock()
            )
        with self._lock:
            if self._proofs.keys() & collected.keys():
                raise ValueError("Mixed P cannot publish a source twice")
            self._proofs.update(collected)

    def completed_boundary(self, ready: ReadyAttempt) -> int | None:
        if type(ready) is not ReadyAttempt:
            return None
        with self._lock:
            state = self._proofs.get(ready.transfer_id)
        if state is None or state.fence.chunk.route.ticket.attempt != ready:
            return None
        return state.fence.chunk.end

    def _lookup(self, attempt: RankWindowAttempt) -> _FencedSource | None:
        if asyncio.get_running_loop() is not self._worker.sender_loop:
            raise RuntimeError("Mixed P source belongs to its native sender loop")
        ready = ReadyAttempt(
            attempt.request_id, attempt.transfer_id, attempt.epoch, attempt.grant_sha256
        )
        with self._lock:
            state = self._proofs.get(ready.transfer_id)
        if (
            state is None
            or attempt.source_boot_id != self._source_boot
            or attempt.mla_rank_digests is not None
            or state.fence.chunk.route.ticket.attempt != ready
        ):
            return None
        return state

    def lookup(self, attempt: RankWindowAttempt) -> NativeRankWindowWriter | None:
        state = self._lookup(attempt)
        if state is None or state.handoff is None:
            return None
        return state.handoff.lookup(attempt)

    async def _handoff(self, attempt, destination):
        state = self._lookup(attempt)
        if state is None or destination[0] != self._decode_host:
            return None
        async with state.lock:
            if state.handoff is None:
                state.handoff = await GlmDpPrefillHandoff.from_fenced_send(
                    state.fence.chunk.route.ticket.attempt,
                    state.layout,
                    runner=self._runner,
                    worker=self._worker,
                    source_boot_id=self._source_boot,
                    decode_host=self._decode_host,
                    pool=self._pool,
                    wait_final_write=lambda _: state.fence,
                    timeout=self._timeout,
                    mixed_bidirectional=self._mixed_bidirectional,
                )
            return state.handoff

    async def open_writer(self, attempt, destination) -> NativeRankWindowWriter | None:
        handoff = await self._handoff(attempt, destination)
        return (
            None if handoff is None else await handoff.open_writer(attempt, destination)
        )

    async def cancel_unopened(self, attempt, destination) -> bool:
        handoff = await self._handoff(attempt, destination)
        return handoff is not None and await handoff.cancel_unopened(
            attempt, destination
        )

    async def discard_retired(self) -> None:
        if asyncio.get_running_loop() is not self._worker.sender_loop:
            raise RuntimeError("Mixed P source belongs to its native sender loop")
        current = self._worker.reqs_need_send
        cutoff = perf_counter() - self._timeout
        with self._lock:
            stale = (
                transfer
                for transfer, state in self._proofs.items()
                if transfer not in current
                and not state.lock.locked()
                and (state.handoff is not None or state.published < cutoff)
            )
            for transfer in tuple(stale):
                del self._proofs[transfer]

    def has_fences(self) -> bool:
        with self._lock:
            return bool(self._proofs)

    def close(self) -> None:
        self._pool.close()
