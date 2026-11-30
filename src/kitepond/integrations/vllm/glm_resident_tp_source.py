# SPDX-License-Identifier: Apache-2.0
"""Bind a fenced resident TP prefill rank to its native Mooncake sender loan."""

import asyncio
from dataclasses import dataclass
from functools import partial
from math import isfinite
from time import monotonic_ns, perf_counter

from kitepond.core.readiness import ReadyAttempt, ReadyReceipt
from kitepond.integrations.mooncake.live_receive import (
    NativeRankWindowWriter,
    mooncake_receive_pool,
)
from kitepond.integrations.mooncake.named_control import GlmWindowControlHandler
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.models.glm5next.layout import CacheRole
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    SendBlockMeta,
)

from .glm_k0_runtime import GlmK0PrefillRuntime, GlmK0ResidentFence
from .glm_mixed_forward_control import GlmResidentRankReady
from .glm_resident_tp_prefill import (
    bind_resident_tp_prefill_k0,
    bind_resident_tp_prefill_tail_writers,
)


def _read_forward_chunk(layout, part):
    raw = layout.read_chunk(part)
    identity = layout.layers[part.role].identity
    if identity.cache_role is not CacheRole.KPOOL_TAIL:
        return raw

    # The SM120 compressor starts at the current four-token pool. Other
    # rows in the eight-slot ring can retain bytes from a previous request.
    boundary = layout.layout.valid_tokens(identity)
    pending = boundary % 4
    first = (boundary - pending) % 8
    wire = raw.clone().view(8, -1)
    wire[:first].zero_()
    wire[first + pending :].zero_()
    return wire.flatten()


@dataclass
class _Source:
    proof: GlmResidentRankReady
    plan: GlmRankWindowPlan
    send: SendBlockMeta
    writer: NativeRankWindowWriter | None = None
    expiry: asyncio.Task | None = None


class GlmResidentTpPrefillSource:
    """One worker, one retained native loan, one exact P-to-D named route."""

    def __init__(self, worker, route, decode_host: str, timeout: float):
        if (
            worker.sender_loop is None
            or not route.forward_abort
            or route.reverse
            or route.decode_dp_owner is None
            or not route.matches_source(worker)
            or not decode_host
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Resident TP P source needs its live native sender rank")
        self.worker, self.route = worker, route
        self._host, self._timeout = decode_host, timeout
        self.runner = None
        self._captured: GlmK0ResidentFence | None = None
        self._active: _Source | None = None
        self._retired: _Source | None = None
        self._pool = mooncake_receive_pool(worker.engine, 1)
        try:
            self._handler = GlmWindowControlHandler(
                worker,
                route,
                self.lookup,
                admit_source=self.open_writer,
                cancel_unopened=self.cancel_unopened,
                reject_native_requests=True,
            )
        except BaseException:
            self._pool.close()
            raise

    def bind_runner(self, runner):
        """Bind initialized cache storage before CUDA graph capture."""
        runtime = runner.kitepond_k0
        if (
            self.runner is not None
            or not isinstance(runtime, GlmK0PrefillRuntime)
            or self.worker.engine_id != runner.vllm_config.kv_transfer_config.engine_id
            or runner.block_tables.cp_rank != self.route.rank
        ):
            raise ValueError("Resident TP P source changed its native runner")
        self._tail_stamps = bind_resident_tp_prefill_tail_writers(runner)
        self._runtime = runtime
        self.runner = runner

    def _require_sender(self):
        if asyncio.get_running_loop() is not self.worker.sender_loop:
            raise RuntimeError("Resident TP P source belongs to its native sender loop")

    def capture_native_fences(self) -> None:
        """Save the synchronized K0 result before native request cleanup."""
        if self.runner is None:
            raise ValueError("Resident TP P cache views were not initialized")
        completed = self._runtime.collect_resident_fences()
        if completed:
            if len(completed) != 1 or self._captured is not None:
                raise ValueError("Resident TP P already owns an unfinished source")
            self._captured = completed[0]

    async def prepare_live(self, scope) -> GlmResidentRankReady | None:
        self._require_sender()
        captured = self._captured
        transfer = scope.transfer
        if self._active is not None or self._retired is not None:
            for source in (self._active, self._retired):
                if (
                    source is not None
                    and source.proof.receipt.attempt.transfer_id == transfer.transfer_id
                ):
                    if source.plan.final.layout != scope.layout:
                        raise ValueError(
                            "Resident TP P changed its previously prepared scope"
                        )
                    return source.proof if source is self._active else None
        if captured is None or captured.chunk.request_id != transfer.request_id:
            return None
        send = self.worker.reqs_need_send.get(transfer.transfer_id)
        if send is None or not send.ready.is_set():
            return None
        return await self.prepare(scope, captured)

    async def prepare(self, scope, fence: GlmK0ResidentFence) -> GlmResidentRankReady:
        """Create one source proof after the native writer and sender both completed."""
        self._require_sender()
        if self.runner is None or type(fence) is not GlmK0ResidentFence:
            raise ValueError("Resident TP P needs its native K0 write fence")
        transfer = scope.transfer
        route = self.route
        chunk = fence.chunk
        admission = chunk.route
        ready = admission.ticket.attempt
        if (
            self._active is not None
            or (
                transfer.source_engine_id,
                transfer.source_boot_id,
                scope.decode_boot_id,
                scope.decode_dp_owner,
            )
            != (
                self.worker.engine_id,
                route.source_boot_id,
                route.decode_boot_id,
                route.decode_dp_owner,
            )
            or (admission.grant.engine_id, admission.grant.boot_id)
            != (scope.decode_engine_id, scope.decode_boot_id)
            or (ready.request_id, ready.transfer_id, ready.epoch)
            != (transfer.request_id, transfer.transfer_id, transfer.epoch)
            or ready.lease_sha256 != admission.grant.sha256
            # A warmed route may publish only after its fenced one-row K0 step.
            or (
                admission.imported_tokens
                and (
                    self.runner.vllm_config.kv_transfer_config.kv_role != "kv_both"
                    or admission.imported_tokens != chunk.start
                    or chunk.end != chunk.start + 1
                )
            )
            or admission.grant.prefix_tokens
            or (transfer.model_fingerprint, transfer.config_fingerprint)
            != (self._runtime.model_sha256, self._runtime.config_sha256)
            or not chunk.final
            or chunk.end != scope.layout.target_valid_tokens
            or monotonic_ns() >= transfer.deadline_monotonic_ns
        ):
            raise ValueError("Resident TP P fence does not match its native deployment")
        # Recheck the runtime's synchronized target, draft, and GDN selection.
        observed = self._captured or self._runtime.resident_fence(transfer.request_id)
        if observed != fence:
            raise ValueError(
                "Resident TP P source does not have the native K0 write fence"
            )
        native = self.worker.reqs_need_send
        send = native.get(transfer.transfer_id)
        if type(send) is not SendBlockMeta:
            raise ValueError("Resident TP P source has no retained native allocation")
        await asyncio.wait_for(send.ready.wait(), self._timeout)
        if (
            native.get(transfer.transfer_id) is not send
            or (send.p_req_id, send.transfer_id)
            != (ready.request_id, ready.transfer_id)
            or send.sending
            or send.sent
            or not isfinite(send.expire_time)
            or perf_counter() >= send.expire_time
        ):
            raise ValueError("Resident TP P native Mooncake loan already retired")
        cache = self.runner.kv_cache_config
        if tuple(cache.transfer_group_ids) != tuple(
            range(len(cache.kv_cache_groups))
        ) or len(send.local_block_ids) != len(cache.kv_cache_groups):
            raise ValueError("Resident TP P Mooncake loan lost native transfer groups")
        pages = tuple(map(tuple, send.local_block_ids))
        region = manifest_digest(
            (
                self.worker.engine_id,
                route.source_boot_id,
                route.rank,
                ready.lease_sha256,
                pages,
            )
        )
        receipt = ReadyReceipt(
            ready, route.rank, region, chunk.end, chunk.end, monotonic_ns()
        )
        if len(dict(fence.kda_blocks)) != len(fence.kda_blocks):
            raise ValueError(
                "Resident TP P fence contains duplicate native KDA selectors"
            )
        layout = bind_resident_tp_prefill_k0(
            self.runner,
            scope,
            receipt,
            pages,
            dict(fence.kda_blocks),
            self._tail_stamps,
        )
        plan = GlmRankWindowPlan(layout, 0)
        proof = GlmResidentRankReady.from_fenced_source(
            route,
            scope,
            receipt,
            manifest_digest(plan.manifest()),
            admission.prompt_sha256,
        )
        send.sending += 1
        source = self._active = _Source(proof, plan, send)
        source.expiry = asyncio.create_task(self._expire(source))
        return proof

    async def _expire(self, source):
        await asyncio.sleep(max(0, source.send.expire_time - perf_counter()))
        if source.writer is None:
            self._release(source)
        else:
            # Retain the loan if the native DMA has no safe disposition.
            try:
                await source.writer.abandon()
            except RuntimeError as error:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "Resident TP P source could not drain its expired Mooncake loan",
                        "exception": error,
                    }
                )

    def _matches(self, source, attempt):
        return source is not None and not (
            attempt.rank != self.route.rank
            or attempt.source_boot_id != self.route.source_boot_id
            or attempt.mla_rank_digests is not None
            or attempt.manifest_sha256 != source.proof.manifest_sha256
            or ReadyAttempt(
                attempt.request_id,
                attempt.transfer_id,
                attempt.epoch,
                attempt.grant_sha256,
            )
            != source.proof.receipt.attempt
        )

    def lookup(self, attempt):
        self._require_sender()
        for source in (self._active, self._retired):
            if (
                self._matches(source, attempt)
                and source.writer is not None
                and source.writer.attempt == attempt
            ):
                return source.writer
        return None

    async def open_writer(self, attempt, destination):
        self._require_sender()
        source = self._active
        if not self._matches(source, attempt) or destination[0] != self._host:
            return None
        if source.writer is not None:
            return self.lookup(attempt)
        if perf_counter() >= source.send.expire_time:
            return None

        def pack(window, payload):
            send = source.send
            if (
                self.worker.reqs_need_send.get(send.transfer_id) is not send
                or send.sending != 1
                or perf_counter() >= send.expire_time
            ):
                raise ValueError(
                    "Resident TP P cannot read an expired native sender loan"
                )
            return source.plan.pack(
                window,
                payload,
                read_final=partial(_read_forward_chunk, source.plan.final),
            )

        source.writer = NativeRankWindowWriter(
            attempt,
            source.plan.manifest(),
            self.worker.engine,
            self._pool,
            destination=destination,
            pack=pack,
            release_source=lambda: self._release(source),
            timeout=self._timeout,
        )
        return source.writer

    async def cancel_unopened(self, attempt, destination) -> bool:
        self._require_sender()
        if destination[0] != self._host:
            return False
        if self._matches(self._active, attempt) and self._active.writer is None:
            self._release(self._active)
            return True
        return self._matches(self._retired, attempt) and self._retired.writer is None

    async def retire_offer(self, ready: ReadyAttempt) -> bool:
        """An authenticated owning controller cancels before any D window opens."""
        self._require_sender()
        source = self._active
        if (
            source is None
            and self._captured is not None
            and self._captured.chunk.route.ticket.attempt == ready
        ):
            self._captured = None
            native = self.worker.reqs_need_send
            send = native.get(ready.transfer_id)
            if (
                type(send) is SendBlockMeta
                and send.ready.is_set()
                and send.p_req_id == ready.request_id
                and not send.sending
                and not send.sent
            ):
                del native[ready.transfer_id]
                self.worker.finished_sending_reqs.add(send.p_req_id)
            return True
        if (
            source is None
            or source.proof.receipt.attempt != ready
            or source.writer is not None
        ):
            return False
        self._release(source)
        return True

    def _release(self, source):
        send = source.send
        native = self.worker.reqs_need_send
        if (
            self._active is not source
            or native.get(send.transfer_id) is not send
            or send.sending != 1
        ):
            raise ValueError("Resident TP P source lost its native sender loan")
        send.sending -= 1
        del native[send.transfer_id]
        self.worker.finished_sending_reqs.add(send.p_req_id)
        self._active = None
        self._retired = source
        self._captured = None
        if source.expiry is not None and asyncio.current_task() is not source.expiry:
            source.expiry.cancel()

    def close(self):
        if self._active is not None:
            raise RuntimeError("Resident TP P still owns a native sender loan")
        self._pool.close()
