# SPDX-License-Identifier: Apache-2.0
"""Bind the native DP owner pages for a qualified GLM terminal receive."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns

import torch

from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.models.glm5next.dp_prefill_restore import DpPrefillRestore
from kitepond.models.glm5next.layout import Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import rank_window_records

from .glm_dp_prefill_views import bind_dp_prefill_layers
from .glm_mixed_prefill_entry import MixedPrefillRole, verify_manager_views
from .glm_mixed_prefill_lifetime import MixedPrefillOwnerLifetime
from .glm_mixed_prefill_state_restore import (
    TerminalStatePlan,
    native_terminal_state_spans,
    plan_terminal_state_restore,
)
from .glm_mixed_return_state import MixedPrefillReservation
from .glm_terminal_manifest import GlmTerminalCheckpointVerifier, GlmTerminalManifest
from .terminal_checkpoint import TerminalPinLease, TerminalReadPermit


@dataclass(frozen=True)
class _BoundPrefillRestore:
    plan: TerminalStatePlan
    permit: TerminalReadPermit
    device: torch.device
    deadline_monotonic_ns: int
    _restore: DpPrefillRestore

    def begin(
        self,
        lifetime: MixedPrefillOwnerLifetime,
        copy_stream: torch.cuda.Stream,
        native_zero_done: torch.cuda.Event,
        stop_requested: Callable[[], bool],
    ) -> _PrefillCopy:
        """Start the one live copy after the native zero stream is recorded."""
        reservation = self.plan.reservation
        if (
            self.device.type != "cuda"
            or not isinstance(copy_stream, torch.cuda.Stream)
            or not isinstance(native_zero_done, torch.cuda.Event)
            or copy_stream.device != self.device
            or native_zero_done.device != self.device
            or type(lifetime) is not MixedPrefillOwnerLifetime
            or (lifetime.role.worker_engine_id, lifetime.role.p_boot_id, lifetime.role.dp_rank)
            != (reservation.engine_id, reservation.boot_id, reservation.owner)
        ):
            raise ValueError("Mixed P requires its live owner CUDA copy and zero fence")
        if monotonic_ns() >= self.deadline_monotonic_ns:
            raise ValueError("Mixed P source lease expired before the native copy began")
        copy_stream.wait_event(native_zero_done)
        lifetime.claim_metadata(reservation, self.permit)
        return _PrefillCopy(
            self._restore,
            copy_stream,
            stop_requested,
        )


class _PrefillCopy:
    def __init__(
        self,
        restore: DpPrefillRestore,
        stream: torch.cuda.Stream,
        cancelled: Callable[[], bool],
    ) -> None:
        self._restore, self._stream, self._cancelled = restore, stream, cancelled

    def rank_sink(self, rank: int) -> _PrefillRankSink:
        return _PrefillRankSink(
            self._restore, rank, self._restore.manifest(rank),
            self._stream, self._cancelled,
        )

    @property
    def complete(self) -> bool:
        return self._restore.complete


@dataclass(frozen=True)
class _PrefillRankSink:
    """The model scatter and local completion used by receive_rank_windows."""

    restore: DpPrefillRestore
    rank: int
    parts: tuple
    stream: torch.cuda.Stream
    cancelled: Callable[[], bool]

    def scatter(self, window, payload: torch.Tensor) -> int:
        if self.cancelled():
            raise RuntimeError("Mixed P has cancelled its destination")
        parts = self.parts[window.first_chunk : window.end_chunk]
        with torch.cuda.stream(self.stream):
            return self.restore.scatter_window(self.rank, parts, payload)

    def fence(self) -> None:
        complete = torch.cuda.Event()
        complete.record(self.stream)
        complete.synchronize()

    def finish(self) -> None:
        if self.cancelled():
            raise RuntimeError("Mixed P cancelled before its native readback")


def bind_native_mixed_prefill_restore(
    role: MixedPrefillRole,
    runner,
    connector,
    reservation: MixedPrefillReservation,
    lease: TerminalPinLease,
    permit: TerminalReadPermit,
    manifest: GlmTerminalManifest,
    verifier: GlmTerminalCheckpointVerifier,
) -> _BoundPrefillRestore:
    """Resolve one signed donor against the actual resident worker cache."""
    plan = plan_terminal_state_restore(
        role, reservation, runner.kv_cache_config, lease, permit, manifest, verifier,
    )
    return bind_native_mixed_prefill_admitted(role, runner, connector, plan, lease, permit, manifest)


def bind_native_mixed_prefill_admitted(
    role: MixedPrefillRole,
    runner,
    connector,
    plan: TerminalStatePlan,
    lease: TerminalPinLease,
    permit: TerminalReadPermit,
    manifest: GlmTerminalManifest,
) -> _BoundPrefillRestore:
    """Bind the exact grant carried on the private owner EngineCore RPC."""
    reservation = plan.reservation
    source = lease.identity
    if (
        role != MixedPrefillRole.from_config(runner.vllm_config)
        or not role.is_owner
        or (reservation.engine_id, reservation.boot_id, reservation.owner)
        != (role.worker_engine_id, role.p_boot_id, role.dp_rank)
        or (source.source_engine_id, source.source_boot_id) != (role.d_engine_id, role.d_boot_id)
        or reservation.source_lease_sha256 != lease.sha256
        or permit.lease_sha256 != lease.sha256
        or permit.manifest_sha256 != manifest.sha256
        or manifest.lease_sha256 != lease.sha256
        or reservation.boundary != lease.requested_common_tokens
        or reservation.forward_attempt.epoch != source.epoch + 1
        or monotonic_ns() >= source.deadline_monotonic_ns
    ):
        raise ValueError("Mixed P terminal restore belongs to another owner or boot")
    expected = tuple(
        RankWindowAttempt(
            reservation.request_id, source.transfer_id, source.epoch, rank, source.source_boot_id,
            permit.sha256, reservation.sha256,
            manifest_digest(rank_window_records(tuple(("final", part) for part in signed.checkpoint.plan.parts))),
        )
        for rank, signed in enumerate(manifest.ranks)
    )
    if len(expected) != 4 or plan.attempts != expected:
        raise ValueError("Mixed P owner RPC changed the verified rank plan")
    verify_manager_views(role, runner, connector)
    cache = runner.kv_cache_config
    if plan.spans != native_terminal_state_spans(cache, reservation, manifest):
        raise ValueError("Mixed P owner RPC changed its native terminal state spans")
    groups = {group.group_id: group.block_ids for group in reservation.groups}
    blocks = tuple(groups.get(index, ()) for index in range(len(cache.kv_cache_groups)))
    boundary = lease.requested_common_tokens
    layers = bind_dp_prefill_layers(
        runner, role.dp_rank, blocks, native_kda_boundary=boundary,
    )
    layout = Glm5NextPDLayout(
        reservation.request_id, source.model_fingerprint, source.config_fingerprint,
        reservation.owner, source.epoch, boundary, boundary, 0, "decode_ready",
    )
    restore = DpPrefillRestore(layout, role.dp_rank, layers)
    if {layer.tensor.device for layer in layers} != {runner.device} or any(
        restore.manifest(rank) != signed.checkpoint.plan.parts
        for rank, signed in enumerate(manifest.ranks)
    ):
        raise ValueError("Mixed P signed rank recipe differs from the actual resident views")
    return _BoundPrefillRestore(plan, permit, runner.device, source.deadline_monotonic_ns, restore)
