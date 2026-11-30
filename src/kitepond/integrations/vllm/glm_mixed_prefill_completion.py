# SPDX-License-Identifier: Apache-2.0
"""Deliver only fully fenced mixed receives into the stock Scheduler."""

from dataclasses import dataclass, replace
from threading import get_ident

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from .glm_mixed_prefill_lifetime import reserve_parked_mixed_prefill
from .glm_mixed_prefill_runner import MixedPrefillNeverOpened, MixedPrefillWorkerProofs
from .glm_mixed_prefill_state_restore import TerminalStatePlan
from .glm_mixed_prefill_transport import MixedPrefillCompletion
from .terminal_checkpoint import TerminalPinLease, TerminalReadPermit


@dataclass
class _Submission:
    request: Request
    plan: TerminalStatePlan
    permit: TerminalReadPermit
    completion: MixedPrefillCompletion | MixedPrefillNeverOpened | None = None


class MixedPrefillSchedulerCompletions:
    """The scheduler owns parked requests until each real worker transfer stops."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        self._thread = get_ident()
        self._submissions: dict[str, _Submission] = {}

    def _require_owner(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError("Mixed P completion publication belongs to its scheduler")

    def arm(
        self,
        plan: TerminalStatePlan,
        lease: TerminalPinLease,
        permit: TerminalReadPermit,
    ) -> None:
        self._require_owner()
        reservation = plan.reservation
        request_id = reservation.request_id
        actual = reserve_parked_mixed_prefill(
            self._scheduler, request_id, lease, reservation.forward_attempt,
        )
        if actual != reservation or permit.lease_sha256 != reservation.source_lease_sha256:
            raise ValueError("Mixed P scheduler cannot arm a different parked allocation")
        if request_id in self._submissions:
            saved = self._submissions[request_id]
            if (saved.plan, saved.permit) != (plan, permit):
                raise ValueError("Mixed P scheduler already armed another copy")
            return
        if len(self._submissions) >= self._scheduler.scheduler_config.max_num_seqs:
            raise BufferError("Mixed P scheduler has no space for another native copy")
        self._submissions[request_id] = _Submission(
            self._scheduler.requests[request_id], plan, permit,
        )

    def publish(self, proof: MixedPrefillCompletion, *, before_publish) -> bool:
        """Publish one completion and release aborted pages only after its fence."""
        self._require_owner()
        if type(proof) is not MixedPrefillCompletion:
            raise ValueError("Mixed P scheduler requires its qualified completion")
        saved = self._submissions.get(proof.request_id)
        if saved is None:
            return False
        proof.check(saved.plan, saved.permit)
        if saved.completion is not None:
            if saved.completion != proof:
                raise ValueError("Mixed P worker changed its published completion")
            return False
        req = saved.request
        scheduler = self._scheduler
        if scheduler.requests.get(req.request_id) is not req:
            raise ValueError("Mixed P completion lost its retained native request")
        groups = scheduler.kv_cache_manager.get_block_ids(req.request_id)
        if any(
            tuple(groups[item.group_id]) != item.block_ids
            for item in saved.plan.reservation.groups
        ):
            raise ValueError("Mixed P completion no longer owns its native blocks")
        if not req.is_finished() and req.status is not RequestStatus.WAITING_FOR_REMOTE_KVS:
            raise ValueError("Mixed P request ran before its native completion was published")
        before_publish(proof)
        if req.status is RequestStatus.WAITING_FOR_REMOTE_KVS and not proof.ready:
            Scheduler.finish_requests(scheduler, req.request_id, RequestStatus.FINISHED_ABORTED)
        scheduler._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={req.request_id})
        )
        saved.completion = proof
        return True

    def publish_unopened(self, proof: MixedPrefillNeverOpened) -> bool:
        """Release through the real scheduler after the exact worker never-opened proof."""
        self._require_owner()
        saved = self._submissions.get(proof.request_id)
        if saved is None:
            return False
        if (
            type(proof) is not MixedPrefillNeverOpened
            or (proof.reservation_sha256, proof.permit_sha256)
            != (saved.plan.reservation.sha256, saved.permit.sha256)
        ):
            raise ValueError("Mixed P unopened proof changed its native reservation")
        if saved.completion is not None:
            if saved.completion != proof:
                raise ValueError("Mixed P unopened proof conflicts with a native result")
            return False
        req = saved.request
        scheduler = self._scheduler
        if scheduler.requests.get(req.request_id) is not req or req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            raise ValueError("Mixed P unopened request is not the retained parked request")
        groups = scheduler.kv_cache_manager.get_block_ids(req.request_id)
        if any(tuple(groups[group.group_id]) != group.block_ids for group in saved.plan.reservation.groups):
            raise ValueError("Mixed P unopened request changed its reserved pages")
        Scheduler.finish_requests(scheduler, req.request_id, RequestStatus.FINISHED_ABORTED)
        scheduler._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={req.request_id})
        )
        saved.completion = proof
        return True

    def unopened(self, request_id: str) -> MixedPrefillNeverOpened | None:
        self._require_owner()
        saved = self._submissions.get(request_id)
        if saved is not None and type(saved.completion) is MixedPrefillNeverOpened:
            return saved.completion
        return None

    def consume_worker_output(
        self, output: KVConnectorOutput | None, *, before_publish,
    ) -> tuple[KVConnectorOutput | None, tuple[MixedPrefillCompletion, ...]]:
        """Consume receipts, returning only native output safe to dispatch to vLLM."""
        self._require_owner()
        if output is None:
            return output, ()
        protected = set(self._submissions)
        carrier = output.kv_connector_worker_meta
        if not protected and type(carrier) is not MixedPrefillWorkerProofs:
            return output, ()
        accepted = []
        if type(carrier) is MixedPrefillWorkerProofs:
            for proof in carrier.proofs:
                saved = self._submissions.get(proof.request_id)
                if saved is not None:
                    proof.check(saved.plan, saved.permit)
            for proof in carrier.proofs:
                if self.publish(proof, before_publish=before_publish):
                    accepted.append(proof)
            carrier = None
        return replace(
            output,
            finished_sending=(set(output.finished_sending or ()) - protected) or None,
            finished_recving=(set(output.finished_recving or ()) - protected) or None,
            failed_recving=output.failed_recving - protected,
            kv_connector_worker_meta=carrier,
        ), tuple(accepted)

    def retire(self, proof: MixedPrefillCompletion | MixedPrefillNeverOpened) -> bool:
        """Discard the routing entry after the worker has acknowledged receipt."""
        self._require_owner()
        saved = self._submissions.get(proof.request_id)
        if saved is None:
            return False
        if saved.completion != proof:
            raise ValueError("Mixed P cannot retire an unsettled completion")
        del self._submissions[proof.request_id]
        return True
