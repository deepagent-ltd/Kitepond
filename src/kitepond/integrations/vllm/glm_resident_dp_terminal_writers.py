# SPDX-License-Identifier: Apache-2.0
"""Private reverse source for four TP lanes of one resident DP terminal owner."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from ipaddress import IPv4Address
from time import monotonic_ns

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.live_receive import (
    FencedRankWindows,
    NativeRankWindowWriter,
    RankWindowAttempt,
    mooncake_receive_pool,
)
from kitepond.integrations.mooncake.named_control import (
    GlmWindowControlHandler,
    GlmWindowControlScope,
)
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest
from kitepond.models.glm5next.dp_prefill_source import DpPrefillSource
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorWorker,
)

from .checkpoint import CheckpointReadReceipt
from .terminal_checkpoint import (
    StockTerminalCheckpointScheduler,
    TerminalPinLease,
    TerminalReadPermit,
)

_RANKS = tuple(range(4))


@dataclass(frozen=True)
class ResidentDpTerminalRead:
    permit: TerminalReadPermit
    destinations: tuple[str, ...]

    def __post_init__(self):
        if (type(self.permit) is not TerminalReadPermit
            or type(self.destinations) is not tuple or len(self.destinations) != 4
            or len(set(self.destinations)) != 4 or not all(_digest(x) for x in self.destinations)):
            raise ValueError("Resident DP terminal needs four distinct native destinations")


@dataclass(frozen=True)
class ResidentDpTerminalMaterial:
    """Retained local plans derived from the native accepted frame on the DP worker."""

    lease: TerminalPinLease
    plans: tuple[GlmRankWindowPlan, ...]
    checkpoint_json: bytes = field(repr=False)
    wait_ready: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if (type(self.lease) is not TerminalPinLease or type(self.plans) is not tuple
            or len(self.plans) != 4 or type(self.checkpoint_json) is not bytes
            or (self.wait_ready is not None and not callable(self.wait_ready))
            or any(type(plan) is not GlmRankWindowPlan
                   or not isinstance(plan.final, DpPrefillSource) for plan in self.plans)):
            raise ValueError("Resident terminal requires four accepted native plans")
        expected = {name: group.block_ids for group in self.lease.groups for name in group.layer_names}
        names = sum(len(group.layer_names) for group in self.lease.groups)
        shared = self.plans[0].final.layers
        if (not expected or len(expected) != names or any(g.location != "device" for g in self.lease.groups)
            or len({(plan.local_tokens, plan.final.layout) for plan in self.plans}) != 1
            or tuple(plan.final.rank for plan in self.plans) != _RANKS
            or any(set(plan.final.layers) != set(shared)
                   or any(plan.final.layers[key] is not shared[key] for key in shared)
                   or plan.checkpoint is not None for plan in self.plans)
            or {layer.identity.layer_name for layer in shared.values()} != expected.keys()
            or any(layer.block_ids != expected[layer.identity.layer_name] for layer in shared.values())):
            raise ValueError("All TP plans must share the same real device-only owner views")
        layout = self.plans[0].final.layout
        identity = self.lease.identity
        if (layout.request_id, layout.model_fingerprint, layout.config_fingerprint, layout.epoch,
            layout.target_valid_tokens) != (identity.request_id, identity.model_fingerprint,
            identity.config_fingerprint, identity.epoch, self.lease.requested_common_tokens):
            raise ValueError("Resident DP material differs from its accepted native lease")
        self.verify_checkpoint_document()

    def verify_checkpoint_document(self) -> str:
        """Verify the original historical checkpoint shape, without echoing a digest."""
        try:
            body = json.loads(self.checkpoint_json)
        except (UnicodeError, ValueError) as error:
            raise ValueError("Resident DP terminal checkpoint document is malformed") from error
        plan = self.plans[0]
        if (
            type(body) is not dict
            or body.keys() != {"lease", "forward", "layout", "accepted_native_row", "local_tokens",
                               "local_prefix_sha256", "rank_manifests"}
            or body["lease"] != self.lease.sha256
            or body["layout"] != plan.final.layout.to_metadata()
            or body["local_tokens"] != plan.local_tokens
            or type(body["accepted_native_row"]) is not int or body["accepted_native_row"] < 0
            or not _digest(body["local_prefix_sha256"])
            or type(body["forward"]) is not dict
            or body["rank_manifests"] != [list(p.manifest()) for p in self.plans]
        ):
            raise ValueError("Resident DP terminal checkpoint changed its native rank plans")
        return manifest_digest(body)


@dataclass(frozen=True)
class ResidentDpTerminalRetirement:
    read: ResidentDpTerminalRead
    attempts: tuple[RankWindowAttempt, ...]
    dispositions: tuple[FencedRankWindows, ...]


@dataclass(frozen=True)
class ResidentDpUnopenedRead:
    read: ResidentDpTerminalRead
    lease_sha256: str
    source_engine: str
    source_boot: str
    dp_owner: int


@dataclass
class _Read:
    material: ResidentDpTerminalMaterial
    read: ResidentDpTerminalRead
    attempts: tuple[RankWindowAttempt, ...]
    pool: RegisteredWindowPool
    writers: dict[int, NativeRankWindowWriter] = field(default_factory=dict)
    proofs: dict[int, FencedRankWindows] = field(default_factory=dict)
    closing: bool = False


class _Handler(GlmWindowControlHandler):
    def __init__(self, parent, scope):
        self._parent = parent
        super().__init__(parent.worker, scope, parent.lookup,
                         admit_source=parent.open_writer, settled=parent.record)

    async def dispatch(self, packet):
        attempt, operation, _, _ = self.scope.open(b"fetcher", packet)
        active = self._parent.require_active(attempt)
        if operation == "fetch" and active.closing:
            raise ValueError("Resident DP terminal is draining; new fetches are closed")
        return await super().dispatch(packet)


class ResidentDpTerminalWriters:
    """Install all four listeners on the selected real Mooncake Worker sender loop."""

    def __init__(self, worker, routes, *, prefill_host: str):
        routes = tuple(routes)
        # Native kv_both workers own a sender loop without setting is_kv_producer.
        if (not isinstance(worker, MooncakeConnectorWorker) or worker.is_kv_consumer
            or getattr(worker, "sender_loop", None) is None or worker.side_channel_port
            or len(routes) != 4
            or any(type(route) is not GlmWindowControlScope for route in routes)
            or tuple(route.rank for route in routes) != _RANKS
            or any(not route.reverse or route.forward_abort or route.decode_dp_owner is None
                   or not route.matches_source(worker) for route in routes)
            or len({(route.source_boot_id, route.decode_boot_id, route.decode_dp_owner) for route in routes}) != 1
            or len({route.key for route in routes}) != 4
            or any(route.namespace in worker._named_control_handlers for route in routes)):
            raise ValueError("Reverse terminal needs the selected native DP4/TP1 owner and four scopes")
        self._host = str(IPv4Address(prefill_host))
        self.worker, self.routes = worker, routes
        self._active: _Read | None = None
        self._retired: ResidentDpTerminalRetirement | None = None
        self._withdrawn: dict[str, tuple[int, ResidentDpUnopenedRead]] = {}
        self._handlers = tuple(_Handler(self, route) for route in routes)

    def _loop(self):
        if asyncio.get_running_loop() is not self.worker.sender_loop:
            raise RuntimeError("Resident DP terminal belongs to the original Mooncake sender loop")

    async def begin(self, material: ResidentDpTerminalMaterial, read: ResidentDpTerminalRead):
        self._loop()
        if self._active is not None:
            raise BufferError("Resident DP terminal already has an active read")
        if type(material) is not ResidentDpTerminalMaterial or type(read) is not ResidentDpTerminalRead:
            raise ValueError("Expected accepted native DP terminal material and typed permit")
        lease, permit = material.lease, read.permit
        identity = lease.identity
        if ((identity.source_engine_id, identity.source_boot_id) !=
                (self.worker.engine_id, self.routes[0].decode_boot_id)
            or lease.sha256 in self._withdrawn
            or permit.lease_sha256 != lease.sha256 or permit.manifest_sha256 != material.verify_checkpoint_document()
            or material.plans[0].final.layout.producer_owner != self.worker.dp_rank
            or (self._retired is not None and self._retired.read.permit.sha256 == permit.sha256)
            or monotonic_ns() >= identity.deadline_monotonic_ns):
            raise ValueError("Resident DP material is stale or belongs to another native owner")
        if material.wait_ready is not None:
            material.wait_ready()
        if monotonic_ns() >= identity.deadline_monotonic_ns:
            raise ValueError("Resident DP source expired before its producer event")
        attempts = tuple(RankWindowAttempt(
            identity.request_id, identity.transfer_id, identity.epoch, rank, identity.source_boot_id,
            permit.sha256, digest, manifest_digest(plan.manifest())
        ) for rank, (digest, plan) in enumerate(zip(read.destinations, material.plans, strict=True)))
        for scope, attempt in zip(self.routes, attempts, strict=True):
            scope.check_attempt(attempt)
        self._active = _Read(material, read, attempts, mooncake_receive_pool(self.worker.engine, 2))
        return attempts

    async def withdraw_unopened(self, lease, read) -> ResidentDpUnopenedRead:
        """Close one authorized permit before any native rank could fetch."""
        self._loop()
        if type(lease) is not TerminalPinLease or type(read) is not ResidentDpTerminalRead:
            raise TypeError("Expected exact original native lease and read")
        if (
            self._active is not None
            or (self._retired is not None and self._retired.read.permit == read.permit)
            or read.permit.lease_sha256 != lease.sha256
            or (lease.identity.source_engine_id, lease.identity.source_boot_id)
            != (self.worker.engine_id, self.routes[0].decode_boot_id)
        ):
            raise ValueError("Resident DP cannot withdraw a published or foreign source")
        prior = self._withdrawn.get(lease.sha256)
        now = monotonic_ns()
        self._withdrawn = {key: value for key, value in self._withdrawn.items()
                           if value[0] > now or key == lease.sha256}
        result = ResidentDpUnopenedRead(
            read, lease.sha256, self.worker.engine_id, self.routes[0].decode_boot_id,
            self.worker.dp_rank,
        )
        if prior is not None and prior[1] != result:
            raise ValueError("Resident DP withdrawal changed the original permit")
        self._withdrawn[lease.sha256] = (lease.identity.deadline_monotonic_ns, result)
        return result

    def require_active(self, attempt):
        self._loop()
        active = self._active
        if active is None or active.attempts[attempt.rank] != attempt:
            raise ValueError("Resident DP terminal named handler lacks the exact active permit")
        return active

    def lookup(self, attempt):
        return self.require_active(attempt).writers.get(attempt.rank)

    async def open_writer(self, attempt, destination):
        active = self.require_active(attempt)
        if destination[0] != self._host:
            return None
        plan = active.material.plans[attempt.rank]

        def pack(window, payload):
            if monotonic_ns() >= active.material.lease.identity.deadline_monotonic_ns:
                raise TimeoutError("Resident DP terminal read permit expired")
            return plan.pack(window, payload)

        writer = NativeRankWindowWriter(
            attempt, plan.manifest(), self.worker.engine, active.pool,
            destination=destination, pack=pack, release_source=lambda: None, timeout=5.0)
        active.writers[attempt.rank] = writer
        return writer

    async def record(self, proof):
        if type(proof) is not FencedRankWindows:
            raise ValueError("Expected native terminal writer fence")
        active = self.require_active(proof.attempt)
        rank = proof.attempt.rank
        writer = active.writers.get(rank)
        previous = active.proofs.get(rank)
        if writer is None or writer._fenced_settlement != proof or (previous is not None and previous != proof):
            raise ValueError("Resident DP terminal lane lacks its native writer disposition")
        active.proofs[rank] = proof

    def _find(self, read):
        self._loop()
        if self._active is None or self._active.read != read:
            raise ValueError("Resident DP terminal changed its original native read")
        return self._active

    async def stop(self, read):
        self._find(read).closing = True

    async def proofs(self, read):
        self._loop()
        if self._retired is not None and self._retired.read == read:
            return self._retired.dispositions
        active = self._find(read)
        return tuple(active.proofs[rank] for rank in _RANKS if rank in active.proofs)

    async def retire(self, read, expected):
        self._loop()
        actual = await self.proofs(read)
        if len(actual) != 4 or expected != actual:
            raise ValueError("Resident DP terminal may retire only with all four native writer fences")
        if self._retired is not None and self._retired.read == read:
            return self._retired
        active = self._find(read)
        active.pool.close()
        self._active = None
        self._retired = ResidentDpTerminalRetirement(read, active.attempts, actual)
        return self._retired


class ResidentDpTerminalOwner:
    """Own the exact allocator and validate each completed lane before freeing it."""

    def __init__(
        self, scheduler: StockTerminalCheckpointScheduler, *, source_boot_id: str, dp_owner: int,
        verify_checkpoint: Callable, clock: Callable[[], int] = monotonic_ns,
    ):
        if not isinstance(scheduler, StockTerminalCheckpointScheduler) or not callable(verify_checkpoint):
            raise TypeError("Expected actual resident GLM terminal scheduler and verifier")
        self._receipts: dict[tuple[str, int], CheckpointReadReceipt] = {}
        self.owner = scheduler.bind_terminal_checkpoints(
            source_boot_id=source_boot_id, resident_dp_owner=dp_owner,
            verify_checkpoint=verify_checkpoint, verify_settlement=self._verify, clock=clock)

        self._route = (scheduler.vllm_config.kv_transfer_config.engine_id, source_boot_id, dp_owner)

    def _verify(self, permit, receipt):
        if self._receipts.get((permit.sha256, receipt.local_rank)) != receipt:
            raise ValueError("Resident DP allocator lacks its exact writer disposition")

    def settle_unopened(self, lease, *, read, worker_proof):
        """Release only after the elected worker seals its never-opened permit."""
        hold = self.owner._require_live(lease)
        if (
            type(read) is not ResidentDpTerminalRead
            or type(worker_proof) is not ResidentDpUnopenedRead
            or hold.permit is not read.permit
            or hold.settlements
            or worker_proof.read != read
            or worker_proof.lease_sha256 != lease.sha256
            or (worker_proof.source_engine, worker_proof.source_boot, worker_proof.dp_owner)
            != self._route
        ):
            raise ValueError("Resident DP cannot release without the original unopened worker proof")
        self.owner._release(hold)
        return True

    def settle(self, lease, *, read, attempts, worker_retirement):
        self.owner._require_owner()
        if (type(worker_retirement) is not ResidentDpTerminalRetirement
            or worker_retirement.read != read or worker_retirement.attempts != attempts):
            raise ValueError("Resident DP allocator needs the elected worker's retirement RPC reply")
        proofs = worker_retirement.dispositions
        permit = read.permit
        identity = lease.identity
        if (type(attempts) is not tuple or type(proofs) is not tuple
            or len(attempts) != 4 or len(proofs) != 4
            or any(type(proof) is not FencedRankWindows for proof in proofs)
            or tuple(proof.attempt for proof in proofs) != attempts
            or permit.lease_sha256 != lease.sha256
            or tuple(attempt.rank for attempt in attempts) != _RANKS
            or any((attempt.request_id, attempt.transfer_id, attempt.epoch, attempt.source_boot_id,
                    attempt.grant_sha256, attempt.destination_sha256) != (
                        identity.request_id, identity.transfer_id, identity.epoch, identity.source_boot_id,
                        permit.sha256, destination)
                   for attempt, destination in zip(attempts, read.destinations, strict=True))):
            raise ValueError("Resident DP allocator requires four individually retired native lanes")
        self._receipts = {(permit.sha256, proof.attempt.rank): CheckpointReadReceipt(
            permit.sha256, proof.attempt.rank, proof.outcome, 0) for proof in proofs}
        try:
            for rank in _RANKS:
                released = self.owner.settle(lease, permit, self._receipts[(permit.sha256, rank)])
            return released
        finally:
            self._receipts.clear()
