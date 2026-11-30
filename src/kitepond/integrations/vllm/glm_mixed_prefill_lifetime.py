# SPDX-License-Identifier: Apache-2.0
"""Carry resident P reservation lifetimes through native scheduler metadata."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorMetadata,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from kitepond.core.readiness import ReadyAttempt, _digest

from .glm_k0_routes import GlmK0Metadata
from .glm_mixed_return_state import MixedPrefillReservation
from .terminal_checkpoint import TerminalCacheGroup, TerminalPinLease, TerminalReadPermit

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .glm_mixed_prefill_entry import MixedPrefillRole


_METADATA = "kitepond_mixed_prefill_lifetime"


def reserve_mixed_prefill(
    role: MixedPrefillRole,
    request: Request,
    lease: TerminalPinLease,
    attempt: ReadyAttempt,
    blocks: KVCacheBlocks,
    cache: KVCacheConfig,
) -> MixedPrefillReservation:
    """Bind the actual waiting request and its privately retained device pages."""
    if type(request) is not Request or type(lease) is not TerminalPinLease or type(blocks) is not KVCacheBlocks:
        raise ValueError("Mixed P reservation needs its native lease and block handles")
    source = lease.identity
    boundary = lease.requested_common_tokens
    params = request.kv_transfer_params or {}
    prompt_boundary = request.num_prompt_tokens - int(params.get("_p_side_truncated") is not True)
    if (
        not role.is_owner
        or request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
        or (source.source_engine_id, source.source_boot_id) != (role.d_engine_id, role.d_boot_id)
        or source.deadline_monotonic_ns <= monotonic_ns()
        or type(attempt) is not ReadyAttempt
        or (attempt.request_id, attempt.transfer_id, attempt.epoch)
        != (request.request_id, (request.kv_transfer_params or {}).get("transfer_id"), source.epoch + 1)
        or request.request_id == source.request_id
        or attempt.transfer_id == source.transfer_id
        or not 0 < boundary < prompt_boundary
        or len(blocks.blocks) != len(cache.kv_cache_groups)
    ):
        raise ValueError("Mixed P reservation changed its native waiting request or source")
    groups = []
    for group_id in cache.transfer_group_ids:
        group = cache.kv_cache_groups[group_id]
        pages = blocks.blocks[group_id]
        live = [page.block_id for page in pages if not page.is_null]
        if (
            group.host_resident or not live or len(live) != len(set(live))
            or any(not 0 <= page.block_id < cache.num_blocks for page in pages)
            or any(page.ref_cnt != 1 for page in pages if not page.is_null)
        ):
            raise ValueError("Mixed P reservation requires private native device pages")
        groups.append(TerminalCacheGroup(group_id, "device", tuple(group.layer_names),
                                         tuple(page.block_id for page in pages)))
    if not groups:
        raise ValueError("Mixed P reservation lacks native transfer groups")
    return MixedPrefillReservation(
        request.request_id, role.worker_engine_id, role.p_boot_id, role.prefill_dp_owner,
        lease.sha256, boundary, tuple(groups), attempt,
    )


def reserve_parked_mixed_prefill(
    scheduler: Scheduler, request_id: str, lease: TerminalPinLease, attempt: ReadyAttempt,
) -> MixedPrefillReservation:
    """Read the exact allocation behind a live native parked P request."""
    from .glm_mixed_prefill_entry import MixedPrefillRole

    if not isinstance(scheduler, Scheduler) or type(lease) is not TerminalPinLease:
        raise ValueError("Mixed P requires the native scheduler and terminal lease")
    manager = scheduler.kv_cache_manager
    role = MixedPrefillRole.from_config(scheduler.vllm_config, scheduler_cache=scheduler.kv_cache_config)
    request = scheduler.requests.get(request_id)
    if (
        not role.is_owner
        or type(manager) is not KVCacheManager
        or request is None
        or (scheduler.cache_config.enable_prefix_caching and request.cache_local_prefix)
        or request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
        or request.num_computed_tokens != lease.requested_common_tokens
        or request_id in scheduler.deferred_loads
        or request_id in scheduler.finished_recving_kv_req_ids
        or request_id in scheduler.failed_recving_kv_req_ids
    ):
        raise ValueError("Mixed P has no unfinished native parked allocation")
    return reserve_mixed_prefill(
        role, request, lease, attempt, manager.get_blocks(request_id), manager.kv_cache_config,
    )


@dataclass(frozen=True)
class MixedPrefillLifetime:
    sequence: int
    initializing: tuple[MixedPrefillReservation, ...] = ()
    cancelling: tuple[MixedPrefillReservation, ...] = ()


def _validate_step(
    role: MixedPrefillRole, output: SchedulerOutput, step: MixedPrefillLifetime,
) -> None:
    if (
        not role.is_owner
        or type(output) is not SchedulerOutput
        or type(output.kv_connector_metadata) not in (MooncakeConnectorMetadata, GlmK0Metadata)
        or type(step) is not MixedPrefillLifetime
        or type(step.sequence) is not int or step.sequence <= 0
        or type(step.initializing) is not tuple or type(step.cancelling) is not tuple
        or not (step.initializing or step.cancelling)
    ):
        raise ValueError("Mixed P requires a native owner lifecycle step")
    reservations = (*step.initializing, *step.cancelling)
    for item in reservations:
        if (
            type(item) is not MixedPrefillReservation
            or (item.engine_id, item.boot_id, item.owner)
            != (role.worker_engine_id, role.p_boot_id, role.prefill_dp_owner)
            or not _digest(item.source_lease_sha256) or item.boundary <= 0 or not item.groups
            or type(item.forward_attempt) is not ReadyAttempt
            or item.forward_attempt.request_id != item.request_id
            or item.request_id in output.num_scheduled_tokens
        ):
            raise ValueError("Mixed P lifecycle step changed the owner, boot or unscheduled request")
    if (
        len({item.request_id for item in reservations}) != len(reservations)
        or any(item.request_id in output.finished_req_ids for item in step.initializing)
        or any(item.request_id not in output.finished_req_ids for item in step.cancelling)
    ):
        raise ValueError("Mixed P lifecycle conflicts with native scheduler request status")


def attach_mixed_prefill_lifetime(
    role: MixedPrefillRole, output: SchedulerOutput, step: MixedPrefillLifetime,
) -> None:
    """Extend native Mooncake metadata without replacing its own fields."""
    _validate_step(role, output, step)
    native = output.kv_connector_metadata
    if hasattr(native, _METADATA):
        raise ValueError("Mixed P native lifecycle was already attached")
    setattr(native, _METADATA, step)


@dataclass(frozen=True)
class _OwnerReservation:
    reservation: MixedPrefillReservation
    claimed: bool = False
    cancelled: bool = False


class MixedPrefillOwnerLifetime:
    """Metadata ownership only. The native KV writer fence is a separate capability."""

    def __init__(self, role: MixedPrefillRole, capacity: int, cache: KVCacheConfig) -> None:
        if not role.is_owner or type(capacity) is not int or capacity <= 0:
            raise ValueError("Mixed P lifecycle requires a bounded native owner")
        self.role = role
        self._capacity = capacity
        self._num_blocks = cache.num_blocks
        self._cache_groups = {
            index: tuple(cache.kv_cache_groups[index].layer_names)
            for index in cache.transfer_group_ids
        }
        self._sequence = 0
        self._held: dict[str, _OwnerReservation] = {}
        self._lock = Lock()

    def _device_blocks(self, reservation: MixedPrefillReservation) -> set[int]:
        groups = {group.group_id: group.layer_names for group in reservation.groups}
        if (
            len(groups) != len(reservation.groups) or groups != self._cache_groups
            or any(group.location != "device" or not any(group.block_ids)
                   for group in reservation.groups)
            or any(type(block) is not int or not 0 <= block < self._num_blocks
                   for group in reservation.groups for block in group.block_ids)
        ):
            raise ValueError("Mixed P native reservation changed its resident cache layout")
        # vLLM's BlockPool reserves block 0 as its null placeholder.
        return {block for group in reservation.groups for block in group.block_ids if block}

    def observe(self, output: SchedulerOutput) -> MixedPrefillLifetime | None:
        if type(output) is not SchedulerOutput:
            raise ValueError("Mixed P requires the stock scheduler result")
        step = getattr(output.kv_connector_metadata, _METADATA, None)
        if step is None:
            return
        _validate_step(self.role, output, step)
        with self._lock:
            if step.sequence != self._sequence + 1:
                raise ValueError("Mixed P native lifecycle step was stale or reordered")
            next_held = self._held.copy()
            for cancelled in step.cancelling:
                owned = next_held.get(cancelled.request_id)
                if owned is None or owned.reservation != cancelled or owned.cancelled:
                    raise ValueError("Mixed P cancellation changed the native reservation")
                if owned.claimed:
                    next_held[cancelled.request_id] = _OwnerReservation(cancelled, True, True)
                else:
                    del next_held[cancelled.request_id]
            retained = set()
            for item in next_held.values():
                retained.update(self._device_blocks(item.reservation))
            for reserved in step.initializing:
                pages = self._device_blocks(reserved)
                if pages & retained:
                    raise ValueError("Mixed P allocation reuses still-owned native pages")
                retained.update(pages)
                if reserved.request_id in next_held:
                    raise ValueError("Mixed P worker received a duplicate native reservation")
                next_held[reserved.request_id] = _OwnerReservation(reserved)
            if len(next_held) > self._capacity:
                raise ValueError("Mixed P native reservation capacity reached")
            self._held, self._sequence = next_held, step.sequence
        return step

    def claim_metadata(
        self, reservation: MixedPrefillReservation, permit: TerminalReadPermit,
    ) -> MixedPrefillReservation:
        """Consume metadata once without exposing or claiming actual device pages."""
        with self._lock:
            saved = self._held.get(reservation.request_id)
            if (
                saved is None or saved.reservation != reservation or saved.claimed or saved.cancelled
                or type(permit) is not TerminalReadPermit
                or permit.lease_sha256 != reservation.source_lease_sha256
                or not _digest(permit.manifest_sha256)
            ):
                raise ValueError("Mixed P metadata claim lacks the exact live reservation")
            self._held[reservation.request_id] = _OwnerReservation(reservation, True)
            return reservation

    def cancellation_pending(self, reservation: MixedPrefillReservation) -> bool:
        with self._lock:
            saved = self._held.get(reservation.request_id)
            return saved is not None and saved.reservation == reservation and saved.cancelled

    def retire_settled(self, reservation: MixedPrefillReservation) -> None:
        """Retire a claimed allocation after the native scheduler has acknowledged it."""
        with self._lock:
            saved = self._held.get(reservation.request_id)
            if saved is None or saved.reservation != reservation or not saved.claimed:
                raise ValueError("Mixed P cannot retire an unclaimed native reservation")
            del self._held[reservation.request_id]

    def retire_unopened(self, reservation: MixedPrefillReservation) -> None:
        with self._lock:
            saved = self._held.get(reservation.request_id)
            if saved is None:
                return
            if saved.reservation != reservation or saved.claimed:
                raise ValueError("Mixed P cannot release a started native writer")
            del self._held[reservation.request_id]
