# SPDX-License-Identifier: Apache-2.0
"""Opt-in post-zero receive callbacks using vLLM's existing connector seam."""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.metadata import version
from threading import get_ident

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector, KVConnector

from .glm_mixed_prefill_entry import MixedPrefillRole
from .glm_mixed_prefill_receive import _BoundPrefillRestore
from .glm_mixed_prefill_transport import MixedPrefillCompletion, NativeMixedPrefillTransport
from .glm_mixed_return_state import MixedPrefillNeverOpened, MixedPrefillReservation


@dataclass(frozen=True)
class MixedPrefillWorkerProofs(KVConnectorWorkerMetadata):
    proofs: tuple[MixedPrefillCompletion, ...]

    def aggregate(self, other: KVConnectorWorkerMetadata) -> MixedPrefillWorkerProofs:
        if type(other) is not MixedPrefillWorkerProofs:
            raise ValueError("Mixed P cannot combine foreign native worker metadata")
        proofs = {proof.request_id: proof for proof in self.proofs}
        for proof in other.proofs:
            previous = proofs.setdefault(proof.request_id, proof)
            if previous != proof:
                raise ValueError("Mixed P worker completion changed during aggregation")
        return MixedPrefillWorkerProofs(tuple(proofs.values()))


@dataclass
class _ArmedRestore:
    bound: _BoundPrefillRestore
    timeout: float
    started: bool = False
    reported: MixedPrefillCompletion | None = None
    acknowledged: bool = False
    cancelled: bool = False
    resumed: bool = False
    unopened: MixedPrefillNeverOpened | None = None


class MixedPrefillRunnerBridge(KVConnector):
    """Decorate the actual registered runner connector without replacing its worker."""

    def __init__(self, native: ActiveKVConnector, transport: NativeMixedPrefillTransport):
        if (
            version("vllm") != "0.34.0"
            or type(native) is not ActiveKVConnector
            or native._disabled
            or native._pending_load_kwargs is not None
        ):
            raise ValueError("Mixed P requires the idle native vLLM 0.34 runner connector")
        if (
            native.kv_connector.connector_worker is not transport._native
            or MixedPrefillRole.from_config(native.vllm_config) != transport._lifetime.role
        ):
            raise ValueError("Mixed P bridge changed the registered native worker")
        self.kv_connector = native.kv_connector
        self._active, self._transport = native, transport
        self._thread = get_ident()
        self._armed: dict[str, _ArmedRestore] = {}
        self._resident_resumptions: dict[str, tuple] | None = None

    def enable_resident_producer(self) -> None:
        self._require_owner()
        if self._resident_resumptions is not None:
            raise ValueError("Mixed P resident producer is already enabled")
        self._resident_resumptions = {}

    def require_resident_warm_import(self, route) -> None:
        self._require_owner()
        resumptions = self._resident_resumptions
        request_id = route.ticket.attempt.request_id
        if resumptions is None or resumptions.get(request_id) != (
            route.ticket.attempt, route.imported_tokens,
        ):
            raise ValueError("Resident K0 P lacks the acknowledged exact warm import")
        del resumptions[request_id]

    def _require_owner(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError("Mixed P runner bridge requires its owner thread")

    def arm(self, bound: _BoundPrefillRestore, timeout: float) -> None:
        self._require_owner()
        if type(bound) is not _BoundPrefillRestore or type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("Mixed P runner requires a qualified bounded restore")
        role = self._transport._lifetime.role
        reservation = bound.plan.reservation
        if (reservation.engine_id, reservation.boot_id, reservation.owner) != (
            role.worker_engine_id, role.p_boot_id, role.dp_rank,
        ):
            raise ValueError("Mixed P runner cannot arm a foreign owner or boot")
        existing = self._armed.get(reservation.request_id)
        if existing is not None:
            if existing.unopened is not None or (existing.bound.plan, existing.bound.permit, existing.timeout) != (
                bound.plan, bound.permit, timeout,
            ):
                raise ValueError("Mixed P runner already holds another admitted restore")
            return
        if len(self._armed) >= self._active.vllm_config.scheduler_config.max_num_seqs:
            raise BufferError("Mixed P runner has no space for another native restore")
        self._armed[reservation.request_id] = _ArmedRestore(bound, timeout)

    def _before(self, output: SchedulerOutput, *, can_resume: bool) -> None:
        self._require_owner()
        for request_id in output.num_scheduled_tokens.keys() & self._armed.keys():
            slot = self._armed[request_id]
            if (not can_resume or slot.cancelled or not slot.acknowledged
                or slot.reported is None or not slot.reported.ready):
                raise ValueError("Mixed P cannot resume before its four fenced rank acknowledgments")
            if self._resident_resumptions is not None:
                reservation = slot.bound.plan.reservation
                self._resident_resumptions[request_id] = (
                    reservation.forward_attempt, reservation.boundary,
                )
        step = self._transport.observe_after_native_zero(output)
        if step is not None:
            for reservation in step.cancelling:
                slot = self._armed.get(reservation.request_id)
                if slot is None or slot.bound.plan.reservation != reservation:
                    raise ValueError("Mixed P cancellation changed its staged native restore")
                slot.cancelled = True
                if not slot.started:
                    del self._armed[reservation.request_id]
            for reservation in step.initializing:
                slot = self._armed.get(reservation.request_id)
                if slot is None or slot.started or slot.cancelled or slot.bound.plan.reservation != reservation:
                    raise ValueError("Mixed P initialized a destination without its native permit")
                self._transport.submit(slot.bound, slot.timeout)
                slot.started = True
        for request_id in output.num_scheduled_tokens.keys() & self._armed.keys():
            self._armed[request_id].resumed = True

    def _after(self, output: KVConnectorOutput | None) -> KVConnectorOutput | None:
        if not self._armed:
            return output
        native = output or KVConnectorOutput()
        proofs, resumed = [], []
        protected = self._armed.keys()
        for request_id, slot in self._armed.items():
            if slot.resumed:
                resumed.append(request_id)
            if not slot.started or slot.acknowledged:
                continue
            proof = self._transport.poll(slot.bound.plan.reservation)
            if proof is not None:
                proof.check(slot.bound.plan, slot.bound.permit)
                if slot.reported is not None and slot.reported != proof:
                    raise ValueError("Mixed P runner observed a changed completion")
                slot.reported = proof
                proofs.append(proof)
        if proofs and native.kv_connector_worker_meta is not None:
            raise ValueError("Mixed P cannot replace other worker metadata")
        result = replace(
            native,
            finished_sending=(set(native.finished_sending or ()) - (protected - set(resumed))) or None,
            finished_recving=(set(native.finished_recving or ()) - protected) or None,
            failed_recving=native.failed_recving - protected,
            kv_connector_worker_meta=(
                MixedPrefillWorkerProofs(tuple(proofs)) if proofs else native.kv_connector_worker_meta
            ),
        )
        for request_id in resumed:
            del self._armed[request_id]
        return None if output is None and result.is_empty() else result

    def cancel_started(self, reservation: MixedPrefillReservation) -> None:
        self._require_owner()
        slot = self._armed.get(reservation.request_id)
        if slot is None or not slot.started or slot.bound.plan.reservation != reservation:
            raise ValueError("Mixed P request has no started admitted restore")
        self._transport.cancel(reservation)
        slot.cancelled = True

    def cancel_unopened(self, reservation: MixedPrefillReservation) -> MixedPrefillNeverOpened:
        self._require_owner()
        slot = self._armed.get(reservation.request_id)
        if slot is None or slot.started or slot.bound.plan.reservation != reservation:
            raise ValueError("Mixed P request has no unopened admitted restore")
        if slot.unopened is None:
            self._transport.seal_unopened(reservation)
            slot.cancelled = True
            slot.unopened = MixedPrefillNeverOpened(
                reservation.request_id, reservation.sha256, slot.bound.permit.sha256,
            )
        return slot.unopened

    def retire_unopened(self, proof: MixedPrefillNeverOpened) -> bool:
        self._require_owner()
        slot = self._armed.get(proof.request_id)
        if slot is None:
            return False
        if type(proof) is not MixedPrefillNeverOpened or slot.unopened != proof:
            raise ValueError("Mixed P unopened retirement changed its worker proof")
        del self._armed[proof.request_id]
        return True

    def acknowledge(self, proof: MixedPrefillCompletion) -> bool:
        """Accept the exact scheduler receipt before any resumed P model read."""
        self._require_owner()
        slot = self._armed.get(proof.request_id)
        if slot is None:
            raise ValueError("Mixed P runner lost the fenced transfer before acknowledgment")
        if type(proof) is not MixedPrefillCompletion or slot.reported != proof:
            raise ValueError("Mixed P runner received a foreign scheduler acknowledgment")
        if slot.acknowledged:
            return False
        if not self._transport.retire(slot.bound.plan.reservation, proof):
            raise ValueError("Mixed P transport lost the scheduler's fenced destination")
        slot.acknowledged = True
        if slot.cancelled or not proof.ready:
            del self._armed[proof.request_id]
        return True

    def pre_forward(self, scheduler_output, input_batch=None, attn_metadata=None):
        if not self._active._disabled:
            self._before(scheduler_output, can_resume=True)
        return self._active.pre_forward(scheduler_output, input_batch, attn_metadata)

    def no_forward(self, scheduler_output):
        if self._active._disabled:
            return self._active.no_forward(scheduler_output)
        self._before(scheduler_output, can_resume=False)
        result = self._active.no_forward(scheduler_output)
        output = self._after(result.kv_connector_output)
        return replace(result, kv_connector_output=output) if output is not result.kv_connector_output else result

    def post_forward(self, finished_req_ids, defer_finalize=False):
        return self._after(self._active.post_forward(finished_req_ids, defer_finalize))

    def finish_forward(self):
        return self._active.finish_forward()

    def finalize_step(self):
        result = self._active.finalize_step()
        if self._resident_resumptions:
            raise ValueError("Resident K0 P did not consume the resumed request")
        return result

    def set_disabled(self, disabled):
        return self._active.set_disabled(disabled)

    def reset_capture_state(self):
        return self._active.reset_capture_state()
