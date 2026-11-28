# SPDX-License-Identifier: Apache-2.0
"""Read a DP terminal into the actual native resident TP ranks and fence CUDA."""

import asyncio
from dataclasses import dataclass
from time import monotonic_ns

import torch

from kitepond.integrations.mooncake.live_receive import (
    RankWindowAttempt,
    mooncake_receive_pool,
)
from kitepond.integrations.mooncake.named_control import connect_glm_window_peer
from kitepond.models.glm5next.layout import Glm5NextPDLayout

from .checkpoint import CheckpointReadReceipt
from .glm_k0_routes import GlmK0Route
from .glm_resident_tp_prefill import bind_resident_tp_terminal_destination
from .glm_resident_tp_return import GlmResidentTpTerminalDestination
from .glm_tp_return_pages import GlmResidentTpPrefix, copy_native_tp_prefix
from .glm_tp_return_wire import (
    GlmMixedTerminalOffer,
    GlmMixedTerminalRead,
    reverse_routes,
)


@dataclass(frozen=True)
class GlmResidentTpReturnReservation:
    request_id: str
    source: GlmMixedTerminalOffer
    block_ids: tuple[tuple[int, ...], ...]
    retained: GlmResidentTpPrefix | None
    route: GlmK0Route

    def __post_init__(self):
        grant = self.route.grant
        lease = self.source.lease
        if (
            grant.request_id != self.request_id
            or self.route.imported_tokens != lease.requested_common_tokens
            or (grant.engine_id, grant.boot_id)
            != (lease.identity.source_engine_id, lease.identity.source_boot_id)
            or grant.epoch != lease.identity.epoch + 1
            or grant.transfer_id == lease.identity.transfer_id
        ):
            raise ValueError("Mixed P return has a foreign native K0 route")

    @property
    def local_tokens(self):
        return (
            0 if self.retained is None else self.retained.identity.target_valid_tokens
        )

    @property
    def layout(self):
        identity = self.source.lease.identity
        boundary = self.source.lease.requested_common_tokens
        return Glm5NextPDLayout(
            identity.request_id,
            identity.model_fingerprint,
            identity.config_fingerprint,
            2,
            identity.epoch,
            boundary,
            boundary,
            0,
            "decode_ready",
        )


async def reverse_peer_ready(worker, engine_id, bootstrap, route):
    try:
        async with connect_glm_window_peer(
            worker,
            engine_id,
            bootstrap,
            route,
            discovery_timeout=2,
        ):
            return True
    except TimeoutError:
        return False
    except ValueError as error:
        if str(error) != "Mooncake named control peer is absent from bootstrap":
            raise
        return False


async def receive_until_cancel(receive, cancel):
    """Stay on the owning loop so an outer worker future awaits native abort fences."""
    started = asyncio.Event()

    async def run():
        started.set()
        return await receive

    transfer = asyncio.create_task(run())
    signal = asyncio.create_task(cancel.wait())
    try:
        await started.wait()
        await asyncio.wait((transfer, signal), return_when=asyncio.FIRST_COMPLETED)
        if signal.done() and not transfer.done():
            transfer.cancel()
        return await transfer
    finally:
        if not transfer.done():
            transfer.cancel()
        signal.cancel()
        await asyncio.gather(transfer, signal, return_exceptions=True)


class GlmResidentTpReturnWorker:
    def __init__(self, worker, relay, bootstrap, runner, stamps):
        self.worker, self.relay, self.bootstrap = worker, relay, bootstrap
        self.runner, self.stamps = runner, stamps
        self.rank = worker.tp_rank
        self.route = reverse_routes(relay)[self.rank]
        self._prepared = None
        self._active = None
        self._retired = None
        self._published_route: GlmK0Route | None = None
        self._warm_step_started = False

    def prepare(self, reservation: GlmResidentTpReturnReservation):
        if type(reservation) is not GlmResidentTpReturnReservation:
            raise ValueError("Mixed P needs an exact native reverse reservation")
        if self._retired is not None and self._retired[0] == reservation:
            raise ValueError(
                "Mixed P cannot prepare an already retired native reservation"
            )
        if self._prepared is not None:
            if self._prepared[0] != reservation:
                raise ValueError(
                    "Mixed P already holds another native reverse reservation"
                )
            return self.rank, self._prepared[1].sha256
        lease = reservation.source.lease
        ident = lease.identity
        if (ident.source_engine_id, ident.source_boot_id) != (
            self.relay.decode_engine_id,
            self.route.decode_boot_id,
        ) or monotonic_ns() >= ident.deadline_monotonic_ns:
            raise ValueError("Mixed P native reservation has a foreign D lease")
        prefix = reservation.retained
        prefix_sha = (
            reservation.source.prefix_4096_sha256
            if prefix is not None
            else self._empty_prefix()
        )
        if prefix is not None and (
            prefix.prefix_sha256 != prefix_sha
            or prefix.identity.epoch != ident.epoch
            or prefix.expires_ns <= monotonic_ns()
        ):
            raise ValueError("Mixed P native COW has a different retained prefix lease")
        ready = asyncio.run_coroutine_threadsafe(
            reverse_peer_ready(
                self.worker, self.relay.decode_engine_id, self.bootstrap, self.route
            ),
            self.worker.receiver_loop,
        ).result(timeout=3)
        if not ready:
            return None
        dest = GlmResidentTpTerminalDestination(
            self.runner,
            reservation.layout,
            self.route,
            reservation.block_ids,
            self.stamps,
            request_id=reservation.request_id,
            transfer_id=ident.transfer_id,
            engine_id=self.relay.prefill_engine_id,
            boot_id=self.route.source_boot_id,
            local_tokens=reservation.local_tokens,
            local_prefix_sha256=prefix_sha,
        )
        self._prepared = reservation, dest
        return self.rank, dest.sha256

    @staticmethod
    def _empty_prefix():
        from kitepond.integrations.mooncake.window import manifest_digest

        return manifest_digest([])

    def start(self, reservation, read, attempts):
        if (
            self._prepared is None
            or self._prepared[0] != reservation
            or self._active is not None
        ):
            raise ValueError("Mixed P native receive is outside its held reservation")
        if (
            type(read) is not GlmMixedTerminalRead
            or type(attempts) is not tuple
            or len(attempts) != 4
            or not all(type(attempt) is RankWindowAttempt for attempt in attempts)
            or tuple(attempt.rank for attempt in attempts) != (0, 1, 2, 3)
            or read.permit.lease_sha256 != reservation.source.lease.sha256
            or read.local_tokens != reservation.local_tokens
            or read.destinations[self.rank] != self._prepared[1].sha256
            or monotonic_ns() >= reservation.source.lease.identity.deadline_monotonic_ns
        ):
            raise ValueError("Mixed P worker received a different native rank permit")
        attempt = attempts[self.rank]
        if (
            attempt.destination_sha256 != read.destinations[self.rank]
            or attempt.grant_sha256 != read.permit.sha256
        ):
            raise ValueError("Mixed P worker has a foreign native writer grant")
        pool = mooncake_receive_pool(self.worker.engine, 2)
        cancel = asyncio.Event()

        async def receive():
            stream = torch.cuda.Stream(device=self.runner.device)
            dest = self._prepared[1]
            fence = None
            cow_bytes = 0
            try:
                if reservation.retained is not None:
                    prefix = reservation.retained
                    source = bind_resident_tp_terminal_destination(
                        self.runner,
                        prefix.identity,
                        self.rank,
                        prefix.block_ids,
                        self.stamps,
                    )
                    with torch.cuda.stream(stream):
                        cow_bytes = copy_native_tp_prefix(source, dest.plan.final)
                        fence = torch.cuda.Event()
                        fence.record(stream)
                outcomes = []
                async with connect_glm_window_peer(
                    self.worker,
                    self.relay.decode_engine_id,
                    self.bootstrap,
                    self.route,
                ) as peer:
                    try:
                        await receive_until_cancel(
                            dest.receive(
                                attempt,
                                pool,
                                peer,
                                outcomes.append,
                                timeout=self.relay.timeout,
                                stream=stream,
                                cow_event=fence,
                            ),
                            cancel,
                        )
                    except (Exception, asyncio.CancelledError):
                        if outcomes != ["abort_settled"]:
                            raise
                if outcomes not in (["loaded"], ["abort_settled"]):
                    raise ValueError("Mixed TP P rank has no native receipt")
                wire_bytes = sum(item["nbytes"] for item in dest.plan.manifest())
                return (
                    CheckpointReadReceipt(
                        read.permit.sha256,
                        self.rank,
                        "acked" if outcomes == ["loaded"] else "abort_settled",
                        0,
                    ),
                    cow_bytes,
                    wire_bytes if outcomes == ["loaded"] else 0,
                )
            finally:
                pool.close()

        operation = receive()
        try:
            future = asyncio.run_coroutine_threadsafe(
                operation, self.worker.receiver_loop
            )
        except BaseException:
            operation.close()
            pool.close()
            raise
        self._active = reservation, future, pool, cancel

    def cancel(self, reservation):
        if self._active is None or self._active[0] != reservation:
            raise ValueError("Mixed P cancel does not match its live native transfer")
        _, future, _, signal = self._active
        if not future.done():
            self.worker.receiver_loop.call_soon_threadsafe(signal.set)

    def poll(self, reservation):
        if self._active is None or self._active[0] != reservation:
            raise ValueError("Mixed P worker polls a foreign native destination")
        future = self._active[1]
        return future.result() if future.done() else None

    def retire(self, reservation, publish: bool = False):
        if (
            type(reservation) is not GlmResidentTpReturnReservation
            or type(publish) is not bool
        ):
            raise TypeError(
                "Mixed P retirement requires the original native reservation"
            )
        if self._prepared is None and self._active is None:
            if self._retired is not None and self._retired[0] == reservation:
                if self._retired[1] != publish:
                    raise ValueError(
                        "Mixed P changed the settled native retirement disposition"
                    )
                return True
            if publish:
                raise ValueError("Mixed P cannot publish a never-prepared native rank")
            # This worker never advertised its prepared destination. No
            # start is possible without the scheduler's four-rank permit.
            self._retired = reservation, False
            return True
        if (
            type(publish) is not bool
            or self._prepared is None
            or self._prepared[0] != reservation
        ):
            raise ValueError(
                "Mixed P worker retirement does not match its prepared reservation"
            )
        future = None if self._active is None else self._active[1]
        if future is not None and (not future.done() or future.exception() is not None):
            raise RuntimeError(
                "Mixed P cannot release a native destination before its fence"
            )
        if publish:
            receipt = None if future is None else future.result()[0]
            if (
                type(receipt) is not CheckpointReadReceipt
                or receipt.local_rank != self.rank
                or receipt.status != "acked"
                or self._published_route is not None
            ):
                raise ValueError("Mixed P warm route has no completed native write")
            # The receive returns acked only after scattering, readback and
            # synchronizing the rank's CUDA fence. Keep that witness for K0.
            self._published_route = reservation.route
        self._prepared = self._active = None
        self._retired = reservation, publish
        return True

    def before_native_step(self, metadata):
        route = self._published_route
        if route is not None and route.grant.request_id in metadata.retired:
            self._published_route = None
            self._warm_step_started = False
        for chunk in metadata.chunks:
            route = chunk.route
            if not route.imported_tokens or chunk.start != route.imported_tokens:
                continue
            if route != self._published_route or self._warm_step_started:
                raise ValueError("Mixed P warm input has no fenced native route")
            self._warm_step_started = True

    def verify_warm_import(self, route: GlmK0Route):
        if route != self._published_route or not self._warm_step_started:
            raise ValueError("Mixed P K0 warm route was not verified before execution")
        self._published_route = None
        self._warm_step_started = False
