# SPDX-License-Identifier: Apache-2.0
"""Native scheduler ownership for resident TP prefill continuation."""

from dataclasses import dataclass
from time import monotonic_ns

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.models.glm5next.fingerprint import config_fingerprint
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from .checkpoint import CheckpointReadReceipt
from .glm_tp_return_native import GlmResidentTpReturnReservation
from .glm_tp_return_pages import NativeTpPrefixHold
from .glm_tp_return_wire import (
    GlmMixedTerminalOffer,
    GlmMixedTerminalRead,
    open_origin,
    release_body,
)

PREPARE_RETURN = "kitepond_prepare_mixed_tp_return"
START_RETURN = "kitepond_start_mixed_tp_return"
POLL_RETURN = "kitepond_poll_mixed_tp_return"
RETIRE_RETURN = "kitepond_retire_mixed_tp_return"
CANCEL_RETURN = "kitepond_cancel_mixed_tp_return"
RETURN_WORKER_METHODS = (
    PREPARE_RETURN,
    START_RETURN,
    POLL_RETURN,
    RETIRE_RETURN,
    CANCEL_RETURN,
)


@dataclass
class _Pending:
    command: object
    source: GlmMixedTerminalOffer
    use_prefix: bool
    request: Request | None = None
    observed: tuple[tuple[int, ...], ...] | None = None
    reservation: GlmResidentTpReturnReservation | None = None
    rank_destinations: tuple[str, ...] | None = None
    read: GlmMixedTerminalRead | None = None
    attempts: tuple[RankWindowAttempt, ...] | None = None
    prepare_started: bool = False
    receipts: tuple | None = None
    published: bool = False
    cancelling: bool = False


class GlmNativeTpReturnOwner:
    """Keep native P pages parked until four writes and the D release have settled."""

    def __init__(self, scheduler, profile):
        self.scheduler, self.profile = scheduler, profile
        self.pending: _Pending | None = None
        self.prefix: NativeTpPrefixHold | None = None
        self.ledger: dict | None = None
        self._seen_sources: dict[str, int] = {}

    def retain_forward_prefix(self, active):
        if active.offer is None or active.scope.layout.target_valid_tokens != 4096:
            return
        if self.prefix is not None:
            self.prefix.release()
        self.prefix = NativeTpPrefixHold(
            self.scheduler.kv_cache_manager,
            active.request.request_id,
            active.scope.layout,
            manifest_digest(active.request.all_token_ids[:4096]),
            active.scope.transfer.deadline_monotonic_ns,
        )

    def arm(self, command, source, *, use_prefix: bool):
        if type(use_prefix) is not bool or type(source) is not GlmMixedTerminalOffer:
            raise ValueError("Mixed P needs an accepted terminal offer")
        identity = source.lease.identity
        local_config = self.scheduler.vllm_config.model_config.hf_text_config
        now = monotonic_ns()
        self._seen_sources = {
            key: deadline
            for key, deadline in self._seen_sources.items()
            if deadline > now
        }
        if (
            self.pending is not None
            or self.scheduler._active is not None
            or source.lease.sha256 in self._seen_sources
            or len(self._seen_sources) >= 128
            or (identity.source_engine_id, identity.source_boot_id)
            != (self.profile.relay.decode_engine_id, self.profile.relay.identity[3])
            or identity.model_fingerprint != self.profile.model_sha256
            or identity.config_fingerprint != config_fingerprint(local_config.to_dict())
            or source.lease.requested_common_tokens != 4099
            or source.lease.visible_tokens != source.lease.requested_common_tokens + 1
            or command.original_tokens != 4101
            or command.epoch != identity.epoch + 1
            or command.transfer_id == identity.transfer_id
            or monotonic_ns() >= identity.deadline_monotonic_ns
            or (
                use_prefix
                and (
                    self.prefix is None
                    or self.prefix.prefix.prefix_sha256 != source.prefix_4096_sha256
                    or self.prefix.prefix.identity.epoch != identity.epoch
                    or self.prefix.prefix.expires_ns <= monotonic_ns()
                )
            )
        ):
            raise ValueError(
                "Mixed P cannot arm the accepted D return or retained prefix"
            )
        self.pending = _Pending(command, source, use_prefix)

    def attach(self, command, request) -> int:
        pending = self.pending
        if command.original_tokens == 4097:
            if pending is not None:
                raise ValueError("Mixed P still owns a terminal return")
            return 0
        if pending is None or pending.command != command or pending.request is not None:
            raise ValueError("Mixed P warm request has no enrolled native terminal")
        lease = pending.source.lease
        boundary = lease.requested_common_tokens
        if (
            manifest_digest(request.all_token_ids[:boundary]) != lease.prefix_sha256
            or request.all_token_ids[boundary] != lease.next_token_id
            or lease.identity.deadline_monotonic_ns <= monotonic_ns()
        ):
            raise ValueError(
                "Mixed P warm request differs from the accepted token boundary"
            )
        pending.request = request
        return boundary

    def owns_unpublished(self, request):
        return (
            self.pending is not None
            and self.pending.request is request
            and not self.pending.published
        )

    def matched(self, request, computed):
        if not self.owns_unpublished(request):
            return None
        if computed:
            raise ValueError("Mixed P native destination should be privately allocated")
        return self.pending.source.lease.requested_common_tokens

    def _private_blocks(self, blocks):
        config = self.scheduler.kv_cache_manager.kv_cache_config
        if config.host_group_ids or len(blocks.blocks) != len(config.kv_cache_groups):
            raise ValueError("Mixed P needs exclusive device-only native groups")
        result = []
        for group, pages in zip(config.kv_cache_groups, blocks.blocks, strict=True):
            local = [page.block_id for page in pages if not page.is_null]
            if (
                not group.enable_kv_transfer
                or not local
                or len(set(local)) != len(local)
                or any(page.ref_cnt != 1 for page in pages if not page.is_null)
            ):
                raise ValueError("Mixed P return cannot write shared native pages")
            result.append(tuple(page.block_id for page in pages))
        return tuple(result)

    def on_allocation(self, request, blocks, external_tokens):
        pending = self.pending
        if not self.owns_unpublished(request) or external_tokens != self.matched(
            request, 0
        ):
            raise ValueError("Mixed P native reservation changed its external frontier")
        result = self._private_blocks(blocks)
        if pending.observed is not None and pending.observed != result:
            raise ValueError("Mixed P allocator moved its native writable pages")
        pending.observed = result

    def observe_schedule(self, plan):
        pending = self.pending
        if (
            pending is None
            or pending.request is None
            or pending.reservation is not None
        ):
            return
        request = pending.request
        if (
            request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
            or pending.observed is None
        ):
            return
        if request.request_id in plan.num_scheduled_tokens or not self._live_pages():
            raise ValueError(
                "Mixed P scheduler moved an unpublished native destination"
            )
        retained = self.prefix.prefix if pending.use_prefix else None
        pending.reservation = GlmResidentTpReturnReservation(
            request.request_id,
            pending.source,
            pending.observed,
            retained,
            self.scheduler.connector._routes.require(request),
        )

    def prepare(self):
        pending = self.pending
        if pending is None or pending.reservation is None:
            return None
        if pending.rank_destinations is None:
            pending.prepare_started = True
            ranks = self.scheduler._rpc(
                PREPARE_RETURN, timeout=5, args=(pending.reservation,)
            )
            if len(ranks) != 4:
                raise ValueError("Mixed P prepare lost its four native DCP ranks")
            if any(rank is None for rank in ranks):
                return None
            if (
                sorted(rank for rank, _ in ranks) != list(range(4))
                or len({k for _, k in ranks}) != 4
                or any(not _digest(k) for _, k in ranks)
            ):
                raise ValueError("Mixed P prepare has the wrong native DCP ranks")
            pending.rank_destinations = tuple(key for _, key in sorted(ranks))
        return pending.reservation, pending.rank_destinations

    def start(self, read, attempts):
        pending = self.pending
        if (
            pending is None
            or pending.read is not None
            or not self._live_pages()
            or type(read) is not GlmMixedTerminalRead
            or read.destinations != pending.rank_destinations
            or read.permit.lease_sha256 != pending.source.lease.sha256
            or read.permit.manifest_sha256
            != (
                pending.source.delta_sha256
                if pending.use_prefix
                else pending.source.full_sha256
            )
            or read.local_tokens != pending.reservation.local_tokens
            or monotonic_ns()
            >= min(
                pending.source.lease.identity.deadline_monotonic_ns,
                pending.command.deadline_monotonic_ns,
            )
        ):
            raise ValueError(
                "Mixed P cannot submit another native owner's reserved pages"
            )
        prior = pending.source.lease.identity
        if (
            type(attempts) is not tuple
            or len(attempts) != 4
            or any(type(attempt) is not RankWindowAttempt for attempt in attempts)
            or tuple((item.rank, item.destination_sha256) for item in attempts)
            != tuple(enumerate(read.destinations))
            or any(
                (
                    item.request_id,
                    item.transfer_id,
                    item.epoch,
                    item.source_boot_id,
                    item.grant_sha256,
                )
                != (
                    prior.request_id,
                    prior.transfer_id,
                    prior.epoch,
                    prior.source_boot_id,
                    read.permit.sha256,
                )
                for item in attempts
            )
            or read.local_prefix_sha256
            != (
                pending.source.prefix_4096_sha256
                if pending.use_prefix
                else manifest_digest([])
            )
        ):
            raise ValueError("Mixed P start changed its exact four D writer grants")
        pending.read, pending.attempts = read, attempts
        self._seen_sources[pending.source.lease.sha256] = (
            pending.source.lease.identity.deadline_monotonic_ns
        )
        self.scheduler._rpc(
            START_RETURN, timeout=5, args=(pending.reservation, read, attempts)
        )

    def cancel(self, request_id):
        pending = self.pending
        if (
            pending is None
            or pending.request is None
            or pending.request.request_id != request_id
            or pending.published
        ):
            raise ValueError("Mixed P cancel must identify its active native receive")
        if pending.read is None:
            request = pending.request
            if not request.is_finished():
                self.scheduler.finish_requests(
                    request.request_id, RequestStatus.FINISHED_ABORTED
                )
            return {"cancelled": True, "awaiting_fence": False}
        if not pending.cancelling:
            self.scheduler._rpc(CANCEL_RETURN, timeout=5, args=(pending.reservation,))
            pending.cancelling = True
        request = pending.request
        if not request.is_finished():
            self.scheduler.finish_requests(
                request.request_id, RequestStatus.FINISHED_ABORTED
            )
        return {"cancelled": True, "awaiting_fence": True}

    def _live_pages(self):
        pending = self.pending
        manager = self.scheduler.kv_cache_manager
        return pending.observed == self._private_blocks(
            manager.get_blocks(pending.request.request_id)
        )

    def poll(self):
        pending = self.pending
        if pending is None or pending.read is None:
            return None
        if pending.receipts is None:
            rows = self.scheduler._rpc(
                POLL_RETURN, timeout=5, args=(pending.reservation,)
            )
            if len(rows) != 4:
                raise ValueError("Mixed P poll requires four native DCP ranks")
            if any(row is None for row in rows):
                return None
            rows = sorted(rows, key=lambda row: row[0].local_rank)
            if tuple(row[0].local_rank for row in rows) != (0, 1, 2, 3) or any(
                type(row[0]) is not CheckpointReadReceipt
                or row[0].lease_sha256 != pending.read.permit.sha256
                or type(row[1]) is not int
                or row[1] < 0
                or type(row[2]) is not int
                or row[2] < 0
                or (row[0].status == "acked") != (row[2] > 0)
                or (pending.read.local_tokens == 0 and row[1] != 0)
                for row in rows
            ):
                raise ValueError("Mixed P poll changed its native worker receipt")
            pending.receipts = tuple(rows)
        return pending.receipts

    def publish(self, proof):
        pending = self.pending
        if pending is None or pending.published or not self._live_pages():
            raise ValueError(
                "Mixed P cannot publish a foreign or retired native destination"
            )
        body = open_origin(self.profile.relay, "release", proof)
        receipts = self.poll()
        if receipts is None:
            return False
        writes_succeeded = all(receipt.status == "acked" for receipt, _, _ in receipts)
        expected = release_body(
            pending.source.lease,
            pending.read,
            pending.attempts,
            tuple(receipt.status for receipt, _, _ in receipts),
        )
        if body != expected:
            raise ValueError("Mixed P publication lacks its D native fence")
        request = pending.request
        loaded = (
            writes_succeeded
            and not request.is_finished()
            and not pending.cancelling
            and monotonic_ns()
            < min(
                pending.source.lease.identity.deadline_monotonic_ns,
                pending.command.deadline_monotonic_ns,
            )
        )
        done = self.scheduler._rpc(
            RETIRE_RETURN, timeout=5, args=(pending.reservation, loaded)
        )
        if (
            type(done) is not list
            or len(done) != 4
            or any(value is not True for value in done)
        ):
            raise ValueError(
                "Mixed P cannot release until its four native workers retire"
            )
        if self.prefix is not None:
            self.prefix.release()
            self.prefix = None
        pending.published = True
        self.ledger = {
            "request": request.request_id,
            "imported": pending.source.lease.requested_common_tokens,
            "local_tokens": pending.read.local_tokens,
            "cow_bytes": sum(row[1] for row in receipts),
            "wire_bytes": sum(row[2] for row in receipts),
            "first_native_read": None,
            "loaded": loaded,
        }
        if loaded or request.is_finished():
            self.scheduler._publish_native_return(
                KVConnectorOutput(finished_recving={request.request_id})
            )
        # A live failed receive remains parked until update_from_output can
        # return its error to the native client and release the fenced pages.
        return loaded

    def normalize_first_k0_step(self, plan):
        """P computes one new prompt row. Native decode placeholders have no KV authority."""
        pending = self.pending
        if (
            pending is None
            or not pending.published
            or pending.request is None
            or not plan.scheduled_spec_decode_tokens
        ):
            return
        key = pending.request.request_id
        boundary = pending.source.lease.requested_common_tokens
        if (
            self.ledger["first_native_read"] is not None
            or len(plan.scheduled_new_reqs) != 1
            or plan.scheduled_new_reqs[0].req_id != key
            or plan.scheduled_new_reqs[0].num_computed_tokens != boundary
            or plan.num_scheduled_tokens != {key: 4}
            or plan.total_num_scheduled_tokens != 4
            or plan.scheduled_spec_decode_tokens != {key: [-1, -1, -1]}
            or plan.scheduled_encoder_inputs
        ):
            raise ValueError(
                "Mixed P only drops the first K0 step's native draft placeholders"
            )
        # This runs in build_connector_meta before vLLM advances computed
        # counters or dispatches worker rows. All native page holds stay valid.
        plan.num_scheduled_tokens[key] = 1
        plan.total_num_scheduled_tokens = 1
        plan.scheduled_spec_decode_tokens.clear()

    def observe_first_read(self, plan):
        pending = self.pending
        if pending is None or not pending.published or not self.ledger["loaded"]:
            return
        request, boundary = (
            pending.request,
            pending.source.lease.requested_common_tokens,
        )
        for state in plan.scheduled_new_reqs:
            if state.req_id == request.request_id:
                count = plan.num_scheduled_tokens.get(state.req_id, 0)
                if state.num_computed_tokens != boundary or count != 1:
                    raise ValueError(
                        "Mixed P first native warm step did not consume the imported frontier"
                    )
                self.ledger["first_native_read"] = (boundary, count)

    def expire_idle_prefix(self):
        if (
            self.pending is None
            and self.prefix is not None
            and self.prefix.prefix.expires_ns <= monotonic_ns()
        ):
            self.prefix.release()
            self.prefix = None

    def retire_request(self, request):
        pending = self.pending
        if pending is not None and pending.request is request:
            if pending.read is not None and not pending.published:
                raise ValueError(
                    "Mixed P cannot free a live transfer before native publication"
                )
            if pending.prepare_started and pending.read is None:
                done = self.scheduler._rpc(
                    RETIRE_RETURN, timeout=5, args=(pending.reservation,)
                )
                if (
                    type(done) is not list
                    or len(done) != 4
                    or any(value is not True for value in done)
                ):
                    raise ValueError(
                        "Mixed P cannot drop a partially prepared native destination"
                    )
            self.pending = None
