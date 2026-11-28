# SPDX-License-Identifier: Apache-2.0
"""Materialize only the elected DP owner's committed native terminal frontier."""

import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from time import monotonic_ns

import torch

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.models.glm5next.dp_prefill_source import DpPrefillSource
from kitepond.models.glm5next.import_recipe import ROW_WIDTHS, part_role
from kitepond.models.glm5next.layout import (
    CacheRole,
    Glm5NextPDLayout,
    copy_kpool_tail,
    slice_kda_conv,
    slice_kda_recurrent,
)
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from .glm_dcp_prefill_dp_decode import GlmDcpPrefillDpDecode
from .glm_dp4_mtp3_material import mtp3_kda_state_parts, mtp3_tail_rows
from .glm_dp_prefill_views import bind_dp_prefill_layers
from .glm_resident_dp_terminal_writers import ResidentDpTerminalMaterial
from .glm_terminal_manifest import _accepted_row


class _AcceptedRankSource(DpPrefillSource):
    def __init__(self, layout, owner, rank, layers, state):
        super().__init__(layout, owner, rank, layers)
        self._state = state

    def _read_state(self, layer):
        identity = layer.identity
        tensor = self._state[part_role(identity)]
        if identity.cache_role is CacheRole.KPOOL_TAIL:
            return copy_kpool_tail(
                tensor.transpose(0, 1), identity=identity, layout=self.layout
            )
        select = (
            slice_kda_conv
            if identity.cache_role is CacheRole.KDA_CONV
            else slice_kda_recurrent
        )
        return select(
            tensor,
            identity=identity,
            layout=self.layout,
            dcp_rank=self.rank,
            source_committed_slot=0,
        )


@dataclass(frozen=True)
class ResidentDpTerminalOffer:
    lease_sha256: str
    forward_destination_sha256: str
    full_sha256: str
    delta_sha256: str | None

    def __post_init__(self):
        if not all(
            _digest(value)
            for value in (
                self.lease_sha256,
                self.forward_destination_sha256,
                self.full_sha256,
            )
        ) or (self.delta_sha256 is not None and not _digest(self.delta_sha256)):
            raise ValueError(
                "Resident material offer lacks exact native manifest digests"
            )


class ResidentDpAcceptedSource:
    """Create a single accepted-source snapshot during the real terminal callback."""

    def __init__(self, runner, receiver, frame, *, clock=monotonic_ns):
        # Import here because the selected runner uses this assembly in its
        # only frame-consuming callback, after its sampler event has completed.
        from .glm_resident_dp_terminal_frames import ResidentDpAcceptedFrame

        if (
            type(receiver) is not GlmDcpPrefillDpDecode
            or type(frame) is not ResidentDpAcceptedFrame
        ):
            raise TypeError(
                "Resident DP source needs the admitted receiver and native accepted frame"
            )
        reservation, settlement = receiver.admitted_source()
        lease = frame.lease
        identity = lease.identity
        scope = reservation.scope
        forward = scope.transfer
        boundary = lease.requested_common_tokens
        transfer = runner.vllm_config.kv_transfer_config
        if (
            transfer is None
            or runner.vllm_config.cache_config.enable_prefix_caching is not False
            or transfer.engine_id != scope.decode_engine_id
            or (identity.source_engine_id, identity.source_boot_id)
            != (scope.decode_engine_id, scope.decode_boot_id)
            or identity.request_id != reservation.native_request_id
            or identity.transfer_id != f"{forward.transfer_id}.return"
            or (identity.epoch, identity.model_fingerprint, identity.config_fingerprint)
            != (forward.epoch, forward.model_fingerprint, forward.config_fingerprint)
            or identity.deadline_monotonic_ns != forward.deadline_monotonic_ns
            or frame.imported != scope.layout.target_valid_tokens
            or clock() >= identity.deadline_monotonic_ns
        ):
            raise ValueError(
                "Resident DP source differs from the exact committed native ingress"
            )

        config = runner.kv_cache_config
        if len(lease.groups) != len(config.kv_cache_groups) or any(
            group.group_id != index
            or group.location != "device"
            or group.layer_names != tuple(native.layer_names)
            or tuple(group.block_ids[: len(ingress)]) != ingress
            or not all(block > 0 for block in group.block_ids)
            for index, (group, native, ingress) in enumerate(
                zip(
                    lease.groups,
                    config.kv_cache_groups,
                    reservation.block_ids,
                    strict=True,
                )
            )
        ):
            raise ValueError("Resident DP terminal lost the original held device pages")

        tables = tuple(group.block_ids for group in lease.groups)
        layers = bind_dp_prefill_layers(runner, scope.decode_dp_owner, tables)
        kda_layers = {
            layer.identity.layer_name
            for layer in layers
            if layer.identity.cache_role is CacheRole.KDA_CONV
        }
        tails = {
            layer.identity.layer_name
            for layer in layers
            if layer.identity.cache_role is CacheRole.KPOOL_TAIL
        }
        stamps = {item.layer: item for item in frame.kpool_stamps or ()}
        if kda_layers != frame.rows.kda_selectors.keys() or tails != stamps.keys():
            raise ValueError(
                "Resident DP frame omitted accepted KDA or KPool native witnesses"
            )

        accepted_row = _accepted_row(lease, frame.rows)
        layouts = {
            name: group.kv_cache_spec.kv_cache_specs[name]
            if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
            else group.kv_cache_spec
            for group in config.kv_cache_groups
            for name in group.layer_names
        }

        is_cuda = layers[0].tensor.device.type == "cuda"
        stream = runner.main_stream if is_cuda else None
        try:
            with (
                torch.no_grad(),
                torch.cuda.stream(stream) if is_cuda else nullcontext(),
            ):
                state = {}
                for layer in layers:
                    role, name = layer.identity.cache_role, layer.identity.layer_name
                    if role in ROW_WIDTHS:
                        continue
                    block = layer.block_ids[0]
                    if role is CacheRole.KPOOL_TAIL:
                        stamp = stamps[name]
                        start = boundary - boundary % 4
                        expected = tuple(range(start, boundary))
                        if (
                            layer.block_ids != (stamp.block_id,)
                            or stamp.positions != expected
                        ):
                            raise ValueError(
                                "Resident DP material changed the native written tail"
                            )
                        value = torch.zeros_like(layer.tensor[block])
                        offset = start % 8
                        raw = mtp3_tail_rows(
                            layer.tensor, layouts[name], block, boundary
                        )
                        value[:, offset : offset + len(expected)].copy_(
                            raw.view(torch.bfloat16)
                        )
                    else:
                        packed, _ = mtp3_kda_state_parts(
                            runner.kv_caches_by_layer[name],
                            layouts[name],
                            layer.block_ids,
                            accepted_row=accepted_row,
                            selector=frame.rows.kda_selectors[name],
                        )
                        if role is CacheRole.KDA_CONV:
                            value = torch.zeros_like(layer.tensor[block])
                            value[:3].copy_(packed["conv"].view(torch.bfloat16))
                        else:
                            # Freeze this version of the accepted recurrent page.
                            # A later GPU graph cannot change these wire bytes.
                            value = (
                                packed["recurrent"]
                                .view(torch.float32)
                                .view_as(layer.tensor[block])
                                .clone()
                            )
                    state[part_role(layer.identity)] = value
                fence = torch.cuda.Event() if is_cuda else None
                if fence is not None:
                    fence.record(stream)
        except BaseException:
            # A validation failure on a later layer cannot let earlier
            # asynchronous accepted-state reads outlive the owner pin.
            if stream is not None:
                stream.synchronize()
            raise

        self.lease, self._fence, self._clock = lease, fence, clock
        self._tokens = frame.visible[:-1]
        self._accepted = accepted_row
        self._forward = {
            "scope": asdict(scope),
            "destination_sha256": settlement.destination_sha256,
            "source_lease_sha256": settlement.source_lease_sha256,
        }
        self._layout = Glm5NextPDLayout(
            identity.request_id,
            identity.model_fingerprint,
            identity.config_fingerprint,
            scope.decode_dp_owner,
            identity.epoch,
            boundary,
            boundary,
            0,
            "decode_ready",
        )
        self._sources = tuple(
            _AcceptedRankSource(
                self._layout, scope.decode_dp_owner, rank, layers, state
            )
            for rank in range(4)
        )

    def material(self, local_tokens: int) -> ResidentDpTerminalMaterial:
        if (
            type(local_tokens) is not int
            or local_tokens not in (0, 4096)
            or local_tokens >= self.lease.requested_common_tokens
            or self._clock() >= self.lease.identity.deadline_monotonic_ns
        ):
            raise ValueError(
                "Resident DP material is expired or its retained prefix is unsupported"
            )
        plans = tuple(
            GlmRankWindowPlan(source, local_tokens) for source in self._sources
        )
        doc = {
            "lease": self.lease.sha256,
            "forward": self._forward,
            "layout": self._layout.to_metadata(),
            "accepted_native_row": self._accepted,
            "local_tokens": local_tokens,
            "local_prefix_sha256": manifest_digest(self._tokens[:local_tokens]),
            "rank_manifests": [plan.manifest() for plan in plans],
        }
        return ResidentDpTerminalMaterial(
            self.lease,
            plans,
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode(),
            self._wait_fence,
        )

    def _wait_fence(self):
        if self._fence is not None:
            self._fence.synchronize()

    def offer(self) -> ResidentDpTerminalOffer:
        full = self.material(0)
        delta = (
            self.material(4096) if self.lease.requested_common_tokens > 4096 else None
        )
        return ResidentDpTerminalOffer(
            self.lease.sha256,
            self._forward["destination_sha256"],
            full.verify_checkpoint_document(),
            delta.verify_checkpoint_document() if delta is not None else None,
        )


class ResidentDpMaterialCustody:
    """Keep exactly one accepted owner allocation across sender-loop handoff."""

    def __init__(self, runner, receiver, writers, *, clock=monotonic_ns):
        from .glm_resident_dp_terminal_writers import ResidentDpTerminalWriters

        if (
            type(receiver) is not GlmDcpPrefillDpDecode
            or type(writers) is not ResidentDpTerminalWriters
        ):
            raise TypeError("Resident material needs native receive and writer owners")
        reservation, _ = receiver.admitted_source()
        scope = reservation.scope
        if (
            writers.worker.dp_rank != scope.decode_dp_owner
            or writers.worker.engine_id != scope.decode_engine_id
            or (writers.routes[0].source_boot_id, writers.routes[0].decode_boot_id)
            != (scope.transfer.source_boot_id, scope.decode_boot_id)
        ):
            raise ValueError("Resident material crossed the original native route")
        self._runner, self._receiver, self._writers, self._clock = (
            runner,
            receiver,
            writers,
            clock,
        )
        self._source = None
        self._opened = None
        self._offer = None
        self._withdrawal = None
        self._used = False

    def may_replace(self, successor) -> bool:
        if (
            type(successor) is not GlmDcpPrefillDpDecode
            or not self._used
            or self._source is not None
            or self._opened is not None
            or successor is self._receiver
        ):
            return False
        previous, _ = self._receiver.admitted_source()
        current, _ = successor.admitted_source()
        old, new = previous.scope.transfer, current.scope.transfer
        return current.destination_sha256 != previous.destination_sha256 and (
            new.request_id,
            new.transfer_id,
            new.epoch,
        ) != (old.request_id, old.transfer_id, old.epoch)

    def abandon_unaccepted(self) -> bool:
        # A forward owner whose decode request never sampled has no
        # asynchronous material copies to drain.
        if self._used or self._source is not None or self._opened is not None:
            return False
        self._used = True
        return True

    def capture(self, frame) -> ResidentDpTerminalOffer:
        if self._used:
            raise ValueError(
                "Resident source already consumed its native accepted epoch"
            )
        source = ResidentDpAcceptedSource(
            self._runner, self._receiver, frame, clock=self._clock
        )
        try:
            offer = source.offer()
        except BaseException:
            source._wait_fence()
            raise
        self._source = source
        self._offer = offer
        self._used = True
        return offer

    async def open(self, lease, read, *, local_tokens, local_prefix_sha256):
        from .glm_resident_dp_terminal_writers import ResidentDpTerminalRead

        self._writers._loop()
        source = self._source
        if (
            source is None
            or self._opened is not None
            or source.lease != lease
            or type(read) is not ResidentDpTerminalRead
        ):
            raise ValueError(
                "Resident material no longer belongs to the live native permit"
            )
        material = source.material(local_tokens)
        if (
            local_prefix_sha256
            != json.loads(material.checkpoint_json)["local_prefix_sha256"]
        ):
            raise ValueError("Resident material changed the retained native prefix")
        attempts = await self._writers.begin(material, read)
        self._opened = read
        return attempts

    async def discard_unopened(self, lease) -> bool:
        self._writers._loop()
        if (
            self._source is None
            or self._source.lease != lease
            or self._opened is not None
        ):
            return False
        self._source._wait_fence()
        self._source = None
        return True

    async def withdraw_unopened(self, lease, read):
        """Allow the native owner to retire a permit that never exposed windows."""
        from .glm_resident_dp_terminal_writers import ResidentDpTerminalRead

        self._writers._loop()
        if self._withdrawal is not None:
            if (
                self._withdrawal.lease_sha256 != lease.sha256
                or self._withdrawal.read != read
            ):
                raise ValueError("Resident DP withdrawal changed its original permit")
            return self._withdrawal
        if (
            self._source is None
            or self._source.lease != lease
            or self._opened is not None
            or type(read) is not ResidentDpTerminalRead
            or read.permit.manifest_sha256
            not in (self._offer.full_sha256, self._offer.delta_sha256)
        ):
            raise ValueError("Resident DP cannot withdraw that material source")
        self._source._wait_fence()
        result = await self._writers.withdraw_unopened(lease, read)
        self._withdrawal = result
        self._source = None
        return result

    async def retire(self, read, proofs):
        retired = await self._writers.retire(read, proofs)
        self._source = None
        self._opened = None
        return retired
