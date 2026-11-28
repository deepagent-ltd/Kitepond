# SPDX-License-Identifier: Apache-2.0
"""Assemble one TP4/DCP4 GLM prefill into its reserved native DP decode replica."""

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit

import torch

from kitepond.backends.fsl2 import PartSpec
from kitepond.core.readiness import ReadyAttempt, ReadyReceipt
from kitepond.integrations.mooncake.live_receive import (
    RankWindowAttempt,
    receive_rank_windows,
)
from kitepond.integrations.mooncake.named_control import (
    GlmWindowControlScope,
    connect_glm_window_peer,
)
from kitepond.integrations.mooncake.window import (
    RegisteredWindowPool,
    TransferWindow,
    manifest_digest,
)
from kitepond.models.glm5next.dp_prefill_restore import DpPrefillRestore
from kitepond.models.glm5next.layout import Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import rank_window_records

from .glm_dp_prefill_views import bind_dp_prefill_layers
from .terminal_checkpoint import TerminalTransferIdentity


@dataclass(frozen=True)
class GlmDcpPrefillDpDecodeScope:
    """Exact TP prefill offer and the DP decode replica that may consume it."""

    transfer: TerminalTransferIdentity
    layout: Glm5NextPDLayout
    decode_engine_id: str
    decode_boot_id: str
    decode_dp_owner: int

    def __post_init__(self) -> None:
        self.layout.require_decode_ready()
        if (
            self.layout.producer_owner != 0
            or self.layout.committed_kda_slot != 0
            or (
                self.layout.request_id,
                self.layout.epoch,
                self.layout.model_fingerprint,
                self.layout.config_fingerprint,
            )
            != (
                self.transfer.request_id,
                self.transfer.epoch,
                self.transfer.model_fingerprint,
                self.transfer.config_fingerprint,
            )
            or not self.decode_engine_id
            or not self.decode_boot_id
            or type(self.decode_dp_owner) is not int
            or not 0 <= self.decode_dp_owner < 4
        ):
            raise ValueError(
                "GLM TP prefill offer does not match the DP decode reservation"
            )


def verify_native_prefill_ready(
    scope: GlmDcpPrefillDpDecodeScope,
    attempt: ReadyAttempt,
    receipts: tuple[ReadyReceipt, ...],
    enrolled_regions: Mapping[int, str],
) -> None:
    """Match the trusted collector's READY events to this exact transfer."""
    transfer, layout = scope.transfer, scope.layout
    ranks = {0, 1, 2, 3}
    if (
        (attempt.request_id, attempt.transfer_id, attempt.epoch)
        != (transfer.request_id, transfer.transfer_id, transfer.epoch)
        or enrolled_regions.keys() != ranks
        or len(receipts) != len(ranks)
        or {receipt.rank for receipt in receipts} != ranks
        or any(
            receipt.attempt != attempt
            or receipt.region_sha256 != enrolled_regions[receipt.rank]
            or (receipt.target_valid_tokens, receipt.draft_valid_tokens)
            != (layout.target_valid_tokens, layout.draft_valid_tokens)
            for receipt in receipts
        )
    ):
        raise ValueError("GLM TP prefill lacks its exact four native READY receipts")


@dataclass(frozen=True)
class GlmDcpPrefillReady:
    attempt: ReadyAttempt
    receipts: tuple[ReadyReceipt, ...]
    enrolled_regions: tuple[tuple[int, str], ...]
    manifest_sha256_by_rank: tuple[str, ...] | None = None

    def verify(self, scope: GlmDcpPrefillDpDecodeScope) -> None:
        regions = dict(self.enrolled_regions)
        if len(regions) != len(self.enrolled_regions):
            raise ValueError("GLM TP prefill enrolled a rank more than once")
        manifests = self.manifest_sha256_by_rank
        if manifests is not None and (
            len(manifests) != 4
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
                for value in manifests
            )
        ):
            raise ValueError("GLM TP prefill needs four signed rank manifests")
        verify_native_prefill_ready(scope, self.attempt, self.receipts, regions)


@dataclass(frozen=True)
class GlmDcpPrefillDpDecodeReservation:
    """A native D allocation tied to one live request and one source READY lease."""

    scope: GlmDcpPrefillDpDecodeScope
    ready: GlmDcpPrefillReady
    native_request_id: str
    block_ids: tuple[tuple[int, ...], ...]
    prompt_sha256: str
    nonce: str

    def verify_routes(
        self,
        controls: tuple[GlmWindowControlScope, ...],
        bootstrap_address: str,
        timeout: float,
    ) -> None:
        endpoint = urlsplit(bootstrap_address)
        if (
            len(controls) != 4
            or {control.rank for control in controls} != {0, 1, 2, 3}
            or any(
                control.reverse
                or not control.forward_abort
                or control.decode_dp_owner != self.scope.decode_dp_owner
                or (control.source_boot_id, control.decode_boot_id)
                != (self.scope.transfer.source_boot_id, self.scope.decode_boot_id)
                for control in controls
            )
            or endpoint.scheme != "http"
            or not endpoint.hostname
            or not endpoint.port
            or endpoint.username is not None
            or endpoint.path
            or endpoint.query
            or endpoint.fragment
            or type(timeout) not in (int, float)
            or not 0 < timeout <= 60
        ):
            raise ValueError("GLM DP decode requires its exact four TP Mooncake routes")

    @cached_property
    def destination_sha256(self) -> str:
        return manifest_digest(asdict(self))


@dataclass(frozen=True)
class GlmDcpPrefillSettlement:
    """An owner worker's report after all four local fences and source dispositions."""

    destination_sha256: str
    source_lease_sha256: str
    decode_boot_id: str
    decode_dp_owner: int
    outcomes: tuple[Literal["loaded", "abort_settled"], ...]

    def __post_init__(self) -> None:
        if len(self.outcomes) != 4 or any(
            outcome not in ("loaded", "abort_settled") for outcome in self.outcomes
        ):
            raise ValueError("GLM DP decode settlement needs all four fenced outcomes")

    @property
    def aborted(self) -> bool:
        return "abort_settled" in self.outcomes


class GlmDcpPrefillDpDecode:
    """Stage a single K0 handoff while the native decode scheduler owns the pages."""

    def __init__(
        self,
        scope: GlmDcpPrefillDpDecodeScope,
        runner,
        boot_id: str,
        block_ids: tuple[tuple[int, ...], ...],
    ) -> None:
        engine = runner.vllm_config.kv_transfer_config.engine_id
        if (engine, boot_id) != (scope.decode_engine_id, scope.decode_boot_id):
            raise ValueError("GLM transfer selected a foreign DP decode engine or boot")
        layers = bind_dp_prefill_layers(runner, scope.decode_dp_owner, block_ids)
        # The legacy scatter recipe uses its owner field for the unsharded
        # allocation. Keep this local binding out of the TP wire identity.
        replica_layout = replace(scope.layout, producer_owner=scope.decode_dp_owner)
        self._restore = DpPrefillRestore(replica_layout, scope.decode_dp_owner, layers)
        self._scope = scope
        self._device = layers[0].tensor.device
        self._lock = Lock()
        self._receiving_ranks: set[int] = set()
        self._loaded_ranks: set[int] = set()
        self._outcomes: dict[int, Literal["loaded", "abort_settled"]] = {}
        self._reservation: GlmDcpPrefillDpDecodeReservation | None = None
        self._destination_sha256 = manifest_digest(
            {
                "transfer": asdict(scope),
                "native_blocks": block_ids,
            }
        )

    @classmethod
    def from_reservation(
        cls, reservation: GlmDcpPrefillDpDecodeReservation, runner, boot_id: str
    ):
        """Use the scheduler-owned native pages and exact source READY, never a page override."""
        reservation.ready.verify(reservation.scope)
        receiver = cls(reservation.scope, runner, boot_id, reservation.block_ids)
        receiver._reservation = reservation
        receiver._destination_sha256 = reservation.destination_sha256
        return receiver

    def manifest(self, rank: int) -> tuple[PartSpec, ...]:
        return self._restore.manifest(rank)

    def scatter_window(
        self,
        scope: GlmDcpPrefillDpDecodeScope,
        rank: int,
        parts: tuple[PartSpec, ...],
        payload: torch.Tensor,
    ) -> int:
        if scope != self._scope:
            raise ValueError("GLM payload has a foreign DP decode reservation")
        with self._lock:
            if self._restore.complete:
                raise ValueError(
                    "GLM DP decode reservation was already completely assembled"
                )
            return self._restore.scatter_window(rank, parts, payload)

    def rank_attempt(
        self,
        native_control: GlmWindowControlScope,
        ready: ReadyAttempt,
        receipts: tuple[ReadyReceipt, ...],
        enrolled_regions: Mapping[int, str],
    ) -> RankWindowAttempt:
        scope, transfer = self._scope, self._scope.transfer
        if (
            native_control.reverse
            or not native_control.forward_abort
            or native_control.decode_dp_owner != scope.decode_dp_owner
            or (native_control.source_boot_id, native_control.decode_boot_id)
            != (transfer.source_boot_id, scope.decode_boot_id)
        ):
            raise ValueError(
                "Mooncake window has a foreign TP prefill or DP decode role"
            )
        verify_native_prefill_ready(scope, ready, receipts, enrolled_regions)
        reservation = self._reservation
        if reservation is not None and (
            reservation.ready.attempt != ready
            or reservation.ready.receipts != receipts
            or dict(reservation.ready.enrolled_regions) != enrolled_regions
        ):
            raise ValueError("Mooncake rank receive changed the reserved source READY")
        records = rank_window_records(
            tuple(("final", part) for part in self.manifest(native_control.rank))
        )
        manifest = manifest_digest(records)
        if reservation is not None:
            signed = reservation.ready.manifest_sha256_by_rank
            if signed is not None and signed[native_control.rank] != manifest:
                raise ValueError("GLM DP allocation differs from its signed P recipe")
        return RankWindowAttempt(
            transfer.request_id,
            transfer.transfer_id,
            transfer.epoch,
            native_control.rank,
            transfer.source_boot_id,
            ready.lease_sha256,
            self._destination_sha256,
            manifest,
        )

    async def receive_ready_rank(
        self,
        worker,
        native_control: GlmWindowControlScope,
        bootstrap_address: str,
        pool: RegisteredWindowPool,
        ready: ReadyAttempt,
        receipts: tuple[ReadyReceipt, ...],
        enrolled_regions: Mapping[int, str],
        *,
        stream: torch.cuda.Stream | None,
        observe: Callable[[Literal["loaded", "abort_settled"]], None],
        timeout: float,
    ) -> None:
        """Follow a four-rank READY through an authenticated native rank transfer."""
        attempt = self.rank_attempt(native_control, ready, receipts, enrolled_regions)
        if (stream is None) != (self._device.type != "cuda") or (
            stream is not None and stream.device != self._device
        ):
            raise ValueError(
                "Native GLM receive needs the destination's own CUDA stream"
            )
        if worker.engine_id != self._scope.decode_engine_id:
            raise ValueError("Mooncake worker belongs to a different GLM decode engine")
        with self._lock:
            if attempt.rank in self._receiving_ranks or self._restore.complete:
                raise ValueError("Mooncake receive rank was already started")
            self._receiving_ranks.add(attempt.rank)
        parts = self.manifest(attempt.rank)
        records = rank_window_records(tuple(("final", part) for part in parts))
        sink = _ResidentRankSink(self, self._scope, attempt.rank, parts, stream)

        def record_outcome(outcome):
            with self._lock:
                if attempt.rank in self._outcomes:
                    raise ValueError("Mooncake rank reported more than one disposition")
                self._outcomes[attempt.rank] = outcome
                if outcome == "loaded":
                    self._loaded_ranks.add(attempt.rank)
            observe(outcome)

        async with connect_glm_window_peer(
            worker,
            self._scope.transfer.source_engine_id,
            bootstrap_address,
            native_control,
            discovery_timeout=timeout,
        ) as peer:
            await receive_rank_windows(
                attempt,
                records,
                pool,
                peer,
                sink,
                record_outcome,
                timeout=timeout,
                forward_abort_peer=peer,
            )

    def settled_reservation(self) -> GlmDcpPrefillSettlement | None:
        """Return only an exact native allocation with four proved read/abort fences."""
        with self._lock:
            reservation = self._reservation
            if reservation is None or len(self._outcomes) != 4:
                return None
            if len(self._loaded_ranks) == 4 and not self._restore.complete:
                raise ValueError("GLM DP decode reported success before page restore")
            return GlmDcpPrefillSettlement(
                reservation.destination_sha256,
                reservation.ready.attempt.lease_sha256,
                reservation.scope.decode_boot_id,
                reservation.scope.decode_dp_owner,
                tuple(self._outcomes[rank] for rank in range(4)),
            )

    def admitted_source(self):
        """Use the worker's actual restore, not caller-supplied outcome strings."""
        settlement = self.settled_reservation()
        if settlement is None or settlement.aborted or not self.transport_settled:
            raise ValueError(
                "Resident DP terminal requires four completed native source lanes"
            )
        return self._reservation, settlement

    @property
    def transport_settled(self) -> bool:
        """All four actual source commits and their local fences have completed."""
        with self._lock:
            return self._loaded_ranks == {0, 1, 2, 3} and self._restore.complete

    @property
    def complete(self) -> bool:
        """All four streams were read back. Publication needs the caller's fence."""
        return self._restore.complete


@dataclass(frozen=True)
class _ResidentRankSink:
    receiver: GlmDcpPrefillDpDecode
    scope: GlmDcpPrefillDpDecodeScope
    rank: int
    parts: tuple[PartSpec, ...]
    stream: torch.cuda.Stream | None

    def scatter(self, window: TransferWindow, payload: torch.Tensor) -> int:
        with (
            torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        ):
            parts = self.parts[window.first_chunk : window.end_chunk]
            return self.receiver.scatter_window(self.scope, self.rank, parts, payload)

    def fence(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def finish(self) -> None:
        """The native scheduler still owns publication and KPool frontier seeding."""
