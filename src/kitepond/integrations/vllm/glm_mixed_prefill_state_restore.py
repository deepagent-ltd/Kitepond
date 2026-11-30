# SPDX-License-Identifier: Apache-2.0
"""Verifiable GLM terminal state coverage for the single native P owner."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import torch

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.live_receive import FencedRankWindows, RankWindowAttempt
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.models.glm5next.import_recipe import STATE_FORMATS, part_role, validate_part
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole
from kitepond.models.glm5next.live_windows import rank_window_records

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import CircularBufferSpec, MambaSpec, UniformTypeKVCacheSpecs

from .glm_dp_prefill_views import native_kda_block_at_boundary
from .glm_mixed_return_state import MixedPrefillReservation
from .glm_terminal_manifest import GlmTerminalCheckpointVerifier, GlmTerminalManifest
from .terminal_checkpoint import TerminalPinLease, TerminalReadPermit

if TYPE_CHECKING:
    from collections.abc import Callable

    from kitepond.backends.fsl2 import PartSpec
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .glm_mixed_prefill_entry import MixedPrefillRole


@dataclass(frozen=True)
class TerminalStateSpan:
    part: PartSpec
    group_id: int
    block_id: int
    page_shape: tuple[int, ...]


@dataclass(frozen=True)
class TerminalStatePlan:
    reservation: MixedPrefillReservation
    attempts: tuple[RankWindowAttempt, ...]
    spans: tuple[TerminalStateSpan, ...]


_MIXED_TARGET_KPOOL = frozenset(
    f"language_model.model.layers.{layer}.self_attn.indexer.tail_cache"
    for layer in range(3, 44, 4)
)
_MIXED_DRAFT_KPOOL = "model.layers.45.self_attn.indexer.tail_cache"


def _mixed_kpool_model_role(layer: str) -> str:
    # The EngineCore cache plan keeps a single representative spec for this
    # mixed CircularBufferSpec group. Use the qualified native layer identities.
    if layer in _MIXED_TARGET_KPOOL:
        return "target"
    if layer == _MIXED_DRAFT_KPOOL:
        return "draft"
    raise ValueError("Mixed P terminal destination has a foreign native KPool layer")


def _destinations(cache: KVCacheConfig, reservation: MixedPrefillReservation) -> dict:
    actual = {group.group_id: group for group in reservation.groups}
    if len(actual) != len(reservation.groups) or actual.keys() != set(cache.transfer_group_ids):
        raise ValueError("Mixed P terminal destinations lost the native device groups")
    destinations = {}
    for group_id, group in actual.items():
        state = cache.kv_cache_groups[group_id]
        if (group.location != "device" or state.host_resident
            or group.layer_names != tuple(state.layer_names)):
            raise ValueError("Mixed P terminal destination differs from its native layer group")
        for layer in group.layer_names:
            spec = state.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[layer]
            if isinstance(spec, MambaSpec):
                conv, recurrent = spec.shapes
                if (spec.mamba_type is not MambaAttentionBackendEnum.GDN_ATTN or spec.is_draft
                    or conv not in ((6, 24576), (24576, 6)) or recurrent != (64, 128, 128)
                    or spec.dtypes != (torch.bfloat16, torch.float32)):
                    raise ValueError("Mixed P terminal destination lost its exact native KDA geometry")
                targets = ((CacheRole.KDA_CONV, conv), (CacheRole.KDA_RECURRENT, recurrent))
                block_id = native_kda_block_at_boundary(
                    spec, group.block_ids, reservation.boundary,
                )
                model_role = "target"
            elif isinstance(spec, CircularBufferSpec):
                if (spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype, spec.dcp_sharded) != (
                    8, 2, 128, torch.bfloat16, False,
                ):
                    raise ValueError("Mixed P terminal destination lost its replicated KPool geometry")
                targets = ((CacheRole.KPOOL_TAIL, (2, 8, 128)),)
                block_id = group.block_ids[0] if group.block_ids else 0
                model_role = _mixed_kpool_model_role(layer)
            else:
                continue
            if not 0 < block_id < cache.num_blocks:
                raise ValueError("Mixed P terminal destination lacks its physical K0 slot")
            for kind, shape in targets:
                key = part_role(CacheIdentity(layer, kind, model_role))
                if key in destinations:
                    raise ValueError("Mixed P terminal destination role appears twice")
                destinations[key] = group_id, block_id, shape
    if not destinations:
        raise ValueError("Mixed P terminal restore has no native state views")
    return destinations


def plan_terminal_state_restore(
    role: MixedPrefillRole,
    reservation: MixedPrefillReservation,
    cache: KVCacheConfig,
    lease: TerminalPinLease,
    permit: TerminalReadPermit,
    manifest: GlmTerminalManifest,
    verifier: GlmTerminalCheckpointVerifier,
) -> TerminalStatePlan:
    if type(lease) is not TerminalPinLease or type(reservation) is not MixedPrefillReservation:
        raise ValueError("Mixed P terminal admission needs exact native reservation and lease types")
    origin = lease.identity
    if (
        not role.is_owner
        or (reservation.engine_id, reservation.boot_id, reservation.owner)
        != (role.worker_engine_id, role.p_boot_id, role.prefill_dp_owner)
        or (origin.source_engine_id, origin.source_boot_id) != (role.d_engine_id, role.d_boot_id)
        or (reservation.source_lease_sha256, reservation.boundary, reservation.forward_attempt.epoch)
        != (lease.sha256, lease.requested_common_tokens, origin.epoch + 1)
        or reservation.request_id != reservation.forward_attempt.request_id
        or type(permit) is not TerminalReadPermit or permit.lease_sha256 != lease.sha256
        or type(verifier) is not GlmTerminalCheckpointVerifier
        or permit.manifest_sha256 != verifier.verify(lease, manifest)
    ):
        raise ValueError("Mixed P terminal restore lacks the exact native owner and signed source")
    attempts = tuple(
        RankWindowAttempt(
            reservation.request_id, origin.transfer_id, origin.epoch,
            signed.checkpoint.rank, origin.source_boot_id, permit.sha256,
            reservation.sha256, manifest_digest(rank_window_records(
                tuple(("final", part) for part in signed.checkpoint.plan.parts)
            )),
        )
        for signed in manifest.ranks
    )
    return TerminalStatePlan(
        reservation, attempts, native_terminal_state_spans(cache, reservation, manifest),
    )


def native_terminal_state_spans(
    cache: KVCacheConfig,
    reservation: MixedPrefillReservation,
    manifest: GlmTerminalManifest,
) -> tuple[TerminalStateSpan, ...]:
    """Derive protected state pages from a verified donor and the local cache."""
    destinations = _destinations(cache, reservation)
    spans = []
    for signed in manifest.ranks:
        seen = set()
        for part in signed.checkpoint.plan.parts:
            identity = validate_part(part)
            if identity.cache_role not in STATE_FORMATS:
                continue
            if part.role in seen or part.role not in destinations:
                raise ValueError("Mixed P terminal payload has a repeated or foreign state span")
            seen.add(part.role)
            spans.append(TerminalStateSpan(part, *destinations[part.role]))
        if seen != destinations.keys():
            raise ValueError("Mixed P terminal payload has incomplete native state coverage")
    return tuple(spans)


@dataclass(frozen=True)
class TerminalStateWrite:
    span: TerminalStateSpan
    nbytes: int
    source_sha256: str


@dataclass(frozen=True)
class TerminalStatePage:
    group_id: int
    block_id: int
    data: torch.Tensor


def _read_rank(span: TerminalStateSpan, page: TerminalStatePage) -> torch.Tensor:
    identity = validate_part(span.part)
    kind = identity.cache_role
    shape, dtype = STATE_FORMATS[kind]
    rank = span.part.rank
    if (
        type(page) is not TerminalStatePage
        or (page.group_id, page.block_id) != (span.group_id, span.block_id)
        or not isinstance(page.data, torch.Tensor)
        or tuple(page.data.shape) != span.page_shape or page.data.dtype != dtype
    ):
        raise ValueError("Mixed P terminal readback used a foreign page, slot or geometry")
    data = page.data
    if kind is CacheRole.KDA_CONV:
        if data.shape[0] != shape[0]:
            data = data.transpose(0, 1)
        width = shape[1] // 3
        return data.reshape(shape[0], 3, -1)[:, :, rank * width : (rank + 1) * width].reshape(shape)
    if kind is CacheRole.KDA_RECURRENT:
        heads = shape[0]
        return data[rank * heads : (rank + 1) * heads]
    return data.transpose(0, 1)


class DeferredTerminalStateReadback:
    """Check state-only coverage after the receiver's recorded stream event."""

    def __init__(
        self,
        plan: TerminalStatePlan,
        writes: tuple[TerminalStateWrite, ...],
        receipts: tuple[FencedRankWindows, ...],
        receive_stream,
        *,
        make_event=None,
    ) -> None:
        if (
            type(plan) is not TerminalStatePlan or len(plan.attempts) != 4 or not plan.spans
            or {span.part.rank for span in plan.spans} != set(range(4))
            or len({(span.part.role, span.part.rank) for span in plan.spans}) != len(plan.spans)
            or tuple(item.attempt for item in receipts if type(item) is FencedRankWindows) != plan.attempts
            or len(receipts) != len(plan.attempts)
            or any(item.outcome != "acked" for item in receipts)
            or len(writes) != len(plan.spans)
            or any(type(item) is not TerminalStateWrite for item in writes)
            or {item.span for item in writes} != set(plan.spans)
            or any(item.nbytes != item.span.part.nbytes or not _digest(item.source_sha256) for item in writes)
        ):
            raise ValueError("Mixed P terminal write results are incomplete or changed the exact transfer")
        self._writes = writes
        self._event = (torch.cuda.Event if make_event is None else make_event)()
        self._event.record(receive_stream)

    def verify_completed(self, read_page: Callable[[TerminalStateSpan], TerminalStatePage]) -> bool:
        if not self._event.query():
            return False
        for write in self._writes:
            data = _read_rank(write.span, read_page(write.span)).detach().to("cpu").contiguous()
            raw = data.reshape(-1).view(torch.uint8).numpy().tobytes()
            if len(raw) != write.nbytes or sha256(raw).hexdigest() != write.source_sha256:
                raise ValueError("Mixed P terminal native post-write readback differs")
        return True
