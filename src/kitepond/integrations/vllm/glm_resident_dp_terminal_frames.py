# SPDX-License-Identifier: Apache-2.0
"""Private synchronous capture on the one resident DP decode owner.

This boundary reads an accepted frame, not the cache pages. A returned
frame is not authority to export bytes or free a terminal allocator pin.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic_ns

import torch

from kitepond.integrations.mooncake.window import manifest_digest
from vllm.v1.worker.gpu_worker import Worker

from .glm_resident_dp_kpool import (
    NativeKpoolRows,
    ResidentKpoolWitness,
    ResidentTerminalMTP,
)
from .glm_resident_dp_terminal_material import (
    ResidentDpMaterialCustody,
    ResidentDpTerminalOffer,
)
from .glm_terminal_manifest import _accepted_row
from .glm_terminal_worker import GlmTerminalRunner, NativeTerminalRows
from .terminal_checkpoint import (
    StockTerminalCheckpointScheduler,
    TerminalPinLease,
    TerminalTransferIdentity,
)

PROFILE = "kitepond_glm_private_resident_dp_frames"
_TAKE = "kitepond_take_resident_dp_frame"
_ARM = "kitepond_arm_resident_dp_frame"
_DROP = "kitepond_drop_resident_dp_frame"
_MAX_BOUNDARY = 6656  # The bounded reverse lab envelope.


def _profile(config):
    raw = config.additional_config.get(PROFILE)
    if raw is None:
        return None
    p = config.parallel_config
    spec = config.speculative_config
    transfer = config.kv_transfer_config
    if (
        type(raw) is not dict
        or raw.keys() != {"owner", "boot_id"}
        or type(raw["owner"]) is not int
        or not 0 <= raw["owner"] < 4
        or type(raw["boot_id"]) is not str
        or not raw["boot_id"]
        or (
            p.tensor_parallel_size,
            p.data_parallel_size,
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        )
        != (1, 4, 1, 1, 1)
        or not p.enable_expert_parallel
        or config.scheduler_config.async_scheduling is not False
        or config.max_concurrent_batches != 1
        or spec is None
        or spec.method != "mtp"
        or spec.num_speculative_tokens != 3
        or transfer is None
        or not transfer.is_kv_consumer
    ):
        raise ValueError(
            "Resident DP terminal frames require a synchronous DP4/EP4 MTP3 consumer"
        )
    return raw, transfer.engine_id


def _selected(config):
    profile = _profile(config)
    return (
        profile is not None
        and config.parallel_config.data_parallel_index == profile[0]["owner"]
    )


def _check_identity(config, identity, imported, now):
    profile = _profile(config)
    if (
        profile is None
        or not _selected(config)
        or type(identity) is not TerminalTransferIdentity
        or (identity.source_boot_id, identity.source_engine_id)
        != (profile[0]["boot_id"], profile[1])
        or type(imported) is not int
        or not 0 < imported < _MAX_BOUNDARY
        or identity.deadline_monotonic_ns <= now
    ):
        raise ValueError(
            "Resident DP terminal frame has a foreign owner, boot or expired boundary"
        )


@dataclass(frozen=True)
class ResidentDpAcceptedFrame:
    lease: TerminalPinLease
    imported: int
    rows: NativeTerminalRows
    visible: tuple[int, ...]
    kpool_stamps: tuple[NativeKpoolRows, ...] | None = None
    material_offer: ResidentDpTerminalOffer | None = None

    def __post_init__(self):
        if (
            type(self.lease) is not TerminalPinLease
            or type(self.rows) is not NativeTerminalRows
            or type(self.imported) is not int
            or not 0
            < self.imported
            < self.lease.requested_common_tokens
            <= _MAX_BOUNDARY
            or type(self.visible) is not tuple
            or len(self.visible) != self.lease.visible_tokens
            or self.lease.visible_tokens != self.lease.requested_common_tokens + 1
            or not all(type(token) is int and token >= 0 for token in self.visible)
            or self.visible[-1] != self.lease.next_token_id
            or manifest_digest(self.visible[:-1]) != self.lease.prefix_sha256
            or not self.rows.kda_selectors
        ):
            raise ValueError(
                "Resident DP frame changed its accepted native prefix or selectors"
            )
        _accepted_row(self.lease, self.rows)
        if self.material_offer is not None and (
            type(self.material_offer) is not ResidentDpTerminalOffer
            or self.material_offer.lease_sha256 != self.lease.sha256
            or self.kpool_stamps is None
        ):
            raise ValueError("Resident DP frame has a foreign material offer")
        if self.kpool_stamps is not None and (
            type(self.kpool_stamps) is not tuple
            or len(self.kpool_stamps) != 12
            or any(type(row) is not NativeKpoolRows for row in self.kpool_stamps)
            or len({row.layer for row in self.kpool_stamps}) != 12
        ):
            raise ValueError("Resident DP frame omitted native KPool write witnesses")


class GlmSelectedDpTerminalRunner(GlmTerminalRunner):
    _topology_error = "Resident GLM capture requires the selected native DP owner"
    _supports_terminal_topology = staticmethod(_selected)
    _armed_frame: tuple[TerminalTransferIdentity, int] | None = None

    def _make_speculator(self):
        return ResidentTerminalMTP(
            self.vllm_config,
            self.device,
            self._observe_draft,
            self._needs_resident_draft_mask,
        )

    def _needs_resident_draft_mask(self):
        witness = getattr(self, "_resident_kpool", None)
        return self._active_batch and witness is not None and witness.can_capture

    def bind_resident_kpool(self):
        if hasattr(self, "_resident_kpool") or not isinstance(
            self.speculator, ResidentTerminalMTP
        ):
            raise RuntimeError(
                "Resident terminal requires an unbound graph-stable draft mask"
            )
        if self.extensible_kv_cache is not None:
            raise ValueError("Resident terminal needs fixed native KV tail addresses")
        self._resident_kpool = ResidentKpoolWitness(
            self, self.speculator.kpool_valid_query_rows
        )

    def bind_resident_material(self, receiver, writers, *, clock=monotonic_ns):
        previous = getattr(self, "_resident_material", None)
        if not hasattr(self, "_resident_kpool") or (
            previous is not None and not previous.may_replace(receiver)
        ):
            raise ValueError(
                "Resident material requires a fresh admitted native owner request"
            )
        self._resident_material = ResidentDpMaterialCustody(
            self, receiver, writers, clock=clock
        )

    def arm_resident_frame(self, identity, imported):
        _check_identity(self.vllm_config, identity, imported, monotonic_ns())
        if self._armed_frame is not None:
            raise BufferError(
                "Resident DP terminal worker already has an armed request"
            )
        witness = getattr(self, "_resident_kpool", None)
        if witness is not None:
            witness.begin(identity)
        self._armed_frame = (identity, imported)
        return True

    def drop_resident_frame(self, identity):
        if self._armed_frame is None or self._armed_frame[0] != identity:
            return False
        self._armed_frame = None
        witness = getattr(self, "_resident_kpool", None)
        if witness is not None:
            witness.drop(identity)
        self.drop_imported_frontier(identity.request_id)
        return True

    def execute_model(
        self,
        scheduler_output,
        intermediate_tensors=None,
        dummy_run=False,
        *args,
        **kwargs,
    ):
        witness = getattr(self, "_resident_kpool", None)
        if witness is not None and not dummy_run and self._armed_frame is not None:
            with torch.cuda.stream(self.main_stream):
                witness.before_step(scheduler_output)
        return super().execute_model(
            scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs
        )

    def sample_tokens(self, grammar_output):
        step = self.execute_model_state
        if self._armed_frame is not None and step is not None:
            identity, imported = self._armed_frame
            batch = step.input_batch
            key = identity.request_id
            if key in batch.req_ids and key not in self.frontier.requests:
                idx = batch.req_ids.index(key)
                _check_identity(self.vllm_config, identity, imported, monotonic_ns())
                if (
                    int(batch.num_computed_tokens_np[idx]) != imported
                    or int(batch.num_scheduled_tokens[idx]) not in (1, 4)
                    or int(batch.prefill_len_np[idx]) != imported + 1
                    or not batch.is_prefilling_np[idx]
                ):
                    raise ValueError(
                        "Resident DP frame did not start at its verified ingress"
                    )
                self.start_imported_frontier(
                    key, imported, int(batch.idx_mapping_np[idx])
                )
        try:
            return super().sample_tokens(grammar_output)
        finally:
            if self.speculator._kpool_rows_scoped:
                with torch.cuda.stream(self.main_stream):
                    self.speculator.reset_kpool_rows()

    def take_resident_frame(self, lease, imported):
        if self._armed_frame != (lease.identity, imported):
            raise ValueError("Resident DP worker has no matching armed frame")
        _check_identity(self.vllm_config, lease.identity, imported, monotonic_ns())
        try:
            rows, visible = self.read_terminal_observation(
                lease.identity.request_id, lease, imported
            )
            witness = getattr(self, "_resident_kpool", None)
            stamps = None if witness is None else witness.record_accepted(lease)
            frame = ResidentDpAcceptedFrame(
                lease, imported, rows, tuple(visible), stamps
            )
            material = getattr(self, "_resident_material", None)
            return (
                frame
                if material is None
                else replace(
                    frame,
                    material_offer=material.capture(frame),
                )
            )
        finally:
            self.drop_resident_frame(lease.identity)


class GlmSelectedDpTerminalWorker(Worker):
    """Role-local Worker factory and named methods for the private frame slice."""

    def _make_model_runner(self):
        if _selected(self.vllm_config):
            return GlmSelectedDpTerminalRunner(self.vllm_config, self.device)
        return super()._make_model_runner()

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        if isinstance(self.model_runner, GlmSelectedDpTerminalRunner):
            self.model_runner.bind_resident_kpool()

    def _resident_runner(self):
        if not isinstance(self.model_runner, GlmSelectedDpTerminalRunner):
            raise TypeError("Worker is not the selected resident terminal owner")
        return self.model_runner

    def kitepond_arm_resident_dp_frame(self, identity, imported):
        return self._resident_runner().arm_resident_frame(identity, imported)

    def kitepond_drop_resident_dp_frame(self, identity):
        return self._resident_runner().drop_resident_frame(identity)

    def kitepond_take_resident_dp_frame(self, lease, imported):
        return self._resident_runner().take_resident_frame(lease, imported)


class GlmResidentDpTerminalFrameScheduler(StockTerminalCheckpointScheduler):
    """Observe EngineCore's committed step before the runner slot can recycle."""

    def bind_resident_frame_capture(
        self,
        *,
        verify_ingress: Callable[[TerminalTransferIdentity], int],
        observe_frame: Callable[[ResidentDpAcceptedFrame], None],
        clock=monotonic_ns,
    ):
        if (
            not _selected(self.vllm_config)
            or self._terminal_checkpoints is None
            or hasattr(self, "_resident_frame_binding")
            or not callable(verify_ingress)
            or not callable(observe_frame)
        ):
            raise ValueError(
                "Resident DP frame capture requires the exact selected native allocator"
            )
        self._resident_frame_binding = (verify_ingress, observe_frame, clock)
        self._resident_armed = None

    def _rpc_one(self, rpc, name, deadline, *args):
        _, _, clock = self._resident_frame_binding
        timeout = 5.0 if name == _DROP else min(5.0, (deadline - clock()) / 1e9)
        if timeout <= 0:
            raise TimeoutError("Resident DP frame exceeded its native lease deadline")
        replies = rpc(name, timeout=timeout, args=args)
        if type(replies) is not list or len(replies) != 1:
            raise ValueError(
                "Resident DP requires exactly one worker in its native IPC scope"
            )
        return replies[0]

    def get_owner_worker_control_registration(self):
        if not hasattr(self, "_resident_frame_binding"):
            return None

        def bind(rpc):
            if hasattr(self, "_resident_owner_rpc") or not callable(rpc):
                raise ValueError("Resident DP worker controls are already installed")
            self._resident_owner_rpc = rpc

        return (_ARM, _DROP), bind

    def get_synchronous_step_callback(self):
        return (
            self._capture_resident_frame
            if hasattr(self, "_resident_frame_binding")
            else None
        )

    def arm_resident_frame(self, request, identity):
        verify_ingress, _, clock = self._resident_frame_binding
        if (
            self._resident_armed is not None
            or self.requests.get(identity.request_id) is not request
        ):
            raise ValueError(
                "Resident DP observer has no available matching native request"
            )
        imported = verify_ingress(identity)
        _check_identity(self.vllm_config, identity, imported, clock())
        deadline = identity.deadline_monotonic_ns
        if (
            self._rpc_one(self._resident_owner_rpc, _ARM, deadline, identity, imported)
            is not True
        ):
            raise ValueError("Selected DP worker did not arm its native frame")
        try:
            self._terminal_checkpoints.arm(request, identity)
        except BaseException:
            self._rpc_one(self._resident_owner_rpc, _DROP, deadline, identity)
            raise
        self._resident_armed = (identity, imported)

    def drop_resident_frame(self, identity):
        armed = self._resident_armed
        if armed is None or armed[0] != identity:
            return False
        lease = self._terminal_checkpoints.lease_for(identity.request_id)
        if lease is not None:
            if not self._terminal_checkpoints.cancel(lease):
                return False  # Writer owns a live read. Keep its pin until its disposition.
        else:
            self._terminal_checkpoints.disarm(identity)
        self._rpc_one(
            self._resident_owner_rpc, _DROP, identity.deadline_monotonic_ns, identity
        )
        self._resident_armed = None
        return True

    def _capture_resident_frame(self, step, output, step_rpc):
        if self._resident_armed is None:
            return
        _, observe_frame, clock = self._resident_frame_binding
        identity, imported = self._resident_armed
        request_id = identity.request_id
        owner = self._terminal_checkpoints
        lease = owner.lease_for(request_id)
        if request_id not in step.num_scheduled_tokens:
            return
        if lease is None:
            request = self.requests.get(request_id)
            if request is None or request.is_finished():
                owner.disarm(identity)
                self._rpc_one(step_rpc, _DROP, identity.deadline_monotonic_ns, identity)
                self._resident_armed = None
            return
        if (
            request_id not in output.req_ids
            or lease.identity != identity
            or self.current_step != lease.step_index
        ):
            raise ValueError("Resident DP frame has no matching native committed step")
        _check_identity(self.vllm_config, identity, imported, clock())
        frame = self._rpc_one(
            step_rpc, _TAKE, identity.deadline_monotonic_ns, lease, imported
        )
        if (
            type(frame) is not ResidentDpAcceptedFrame
            or frame.lease != lease
            or frame.imported != imported
        ):
            raise ValueError("Resident DP returned a partial or foreign native frame")
        # IPC copied the dataclass; observers must get the allocator's live object.
        observe_frame(frame if frame.lease is lease else replace(frame, lease=lease))
        self._resident_armed = None
