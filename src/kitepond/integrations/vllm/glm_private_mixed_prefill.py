# SPDX-License-Identifier: Apache-2.0
"""Private GLM mixed P startup using the existing vLLM worker factories."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from importlib.metadata import version

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu_worker import Worker

from .glm_mixed_prefill_completion import MixedPrefillSchedulerCompletions
from .glm_mixed_prefill_entry import (
    PRIVATE_EARLY_ALLOCATION,
    GlmResidentPrefillWorker,
    MixedPrefillRole,
)
from .glm_mixed_prefill_lifetime import MixedPrefillLifetime, attach_mixed_prefill_lifetime
from .glm_mixed_prefill_receive import bind_native_mixed_prefill_admitted
from .glm_mixed_prefill_runner import MixedPrefillNeverOpened
from .glm_mixed_prefill_state_restore import plan_terminal_state_restore
from .glm_private_mixed_prefill_connector import MooncakeConnector as EarlyMooncakeConnector

_ENABLED = "kitepond_glm_private_mixed_prefill"
_MODULE = "kitepond.integrations.vllm.glm_private_mixed_prefill"
_WORKER = f"{_MODULE}.GlmPrivateMixedPrefillWorker"
_SCHEDULER = f"{_MODULE}.GlmPrivateMixedPrefillScheduler"
_OWNER_METHODS = (
    "kitepond_private_mixed_arm",
    "kitepond_private_mixed_ack",
    "kitepond_private_mixed_unopened",
    "kitepond_private_mixed_cancel_started",
    "kitepond_private_mixed_retire_unopened",
)


def configure_private_mixed_prefill(config, *, early_allocation: bool = False):
    """Select the two exact factory classes before spawning the isolated P engine."""
    window = config.additional_config.get("kitepond_glm_window")
    if (
        version("vllm") != "0.34.0"
        or not callable(getattr(Scheduler, "get_worker_startup_callback", None))
        or not callable(getattr(Scheduler, "get_owner_worker_control_registration", None))
        or config.additional_config.get(_ENABLED) is not None
        or PRIVATE_EARLY_ALLOCATION in config.additional_config
        or type(early_allocation) is not bool
        or (early_allocation and (
            config.kv_transfer_config is None
            or config.kv_transfer_config.kv_connector_module_path is not None
            or config.cache_config.enable_prefix_caching
        ))
        or config.parallel_config.worker_cls not in ("auto", "vllm.v1.worker.gpu_worker.Worker")
        or config.scheduler_config.scheduler_cls is not None
        or not isinstance(window, dict) or window.get("mixed_bidirectional") is not True
    ):
        raise ValueError("Private GLM P needs the exact idle vLLM 0.34 compatibility factories")
    config = deepcopy(config)
    config.additional_config[_ENABLED] = True
    if early_allocation:
        config.additional_config[PRIVATE_EARLY_ALLOCATION] = True
        config.kv_transfer_config.kv_connector_module_path = EarlyMooncakeConnector.__module__
    config.parallel_config.worker_cls = _WORKER
    config.scheduler_config.scheduler_cls = _SCHEDULER
    return config


def _private_role(config) -> MixedPrefillRole:
    if (
        version("vllm") != "0.34.0"
        or config.additional_config.get(_ENABLED) is not True
        or config.parallel_config.worker_cls != _WORKER
        or config.scheduler_config.scheduler_cls != _SCHEDULER
    ):
        raise ValueError("Mixed P private activation needs its exact worker and scheduler")
    return MixedPrefillRole.from_config(config)


@dataclass(frozen=True)
class _StartedPrefill:
    worker_engine_id: str
    boot_id: str
    dp_owner: int
    attached: bool


class GlmPrivateMixedPrefillWorker(GlmResidentPrefillWorker):
    """A separately selected experimental worker, after its EngineCore grants startup."""

    _private_started: _StartedPrefill | None = None

    def kitepond_start_private_mixed_prefill(self, worker_id, boot_id, dp_rank):
        role = _private_role(self.vllm_config)
        self._check_role()
        if self._private_started is not None or (
            worker_id, boot_id, dp_rank
        ) != (role.worker_engine_id, role.p_boot_id, role.dp_rank):
            raise ValueError("Private mixed P startup changed its native owner")
        if role.is_owner:
            self.bind_mixed_prefill_runner_bridge()
        self._private_started = _StartedPrefill(worker_id, boot_id, dp_rank, role.is_owner)
        return self._private_started

    def execute_model(self, *args, **kwargs):
        if self._private_started is None:
            return super().execute_model(*args, **kwargs)
        return Worker.execute_model(self, *args, **kwargs)

    def _private_bridge(self):
        if self._private_started is None or not self._private_started.attached:
            raise ValueError("Private mixed P operation belongs to its attached native owner")
        role = self.kitepond_mixed_prefill_owner_identity()
        if role is None or self._resident_runner_bridge is None:
            raise ValueError("Private mixed P owner lost its native runner bridge")
        return role, self._resident_runner_bridge

    def kitepond_private_mixed_arm(self, plan, lease, permit, manifest, timeout):
        role, bridge = self._private_bridge()
        bound = bind_native_mixed_prefill_admitted(
            role, self.model_runner, get_kv_transfer_group(), plan, lease, permit, manifest,
        )
        bridge.arm(bound, timeout)
        return plan.reservation.sha256

    def kitepond_private_mixed_ack(self, proof):
        _, bridge = self._private_bridge()
        bridge.acknowledge(proof)
        return proof

    def kitepond_private_mixed_cancel_started(self, reservation):
        _, bridge = self._private_bridge()
        bridge.cancel_started(reservation)
        return reservation.sha256

    def kitepond_private_mixed_unopened(self, reservation):
        _, bridge = self._private_bridge()
        return bridge.cancel_unopened(reservation)

    def kitepond_private_mixed_retire_unopened(self, proof):
        _, bridge = self._private_bridge()
        bridge.retire_unopened(proof)
        return proof


class GlmPrivateMixedPrefillScheduler(Scheduler):
    """Authorize and advance only the selected DP replica's mixed P returns."""

    def __init__(self, vllm_config, *args, **kwargs):
        self._private_role = _private_role(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)
        self._private_ack = None
        self._private_rpc = None
        self._private_completions = MixedPrefillSchedulerCompletions(self)
        self._private_queued = {}
        self._private_inflight = {}
        self._private_sequence = 0
        self._private_early = None
        if self._private_role.is_owner and vllm_config.additional_config.get(PRIVATE_EARLY_ALLOCATION):
            from .glm_private_mixed_prefill_admission import EarlyMixedPrefillAdmission

            if type(self.connector) is not EarlyMooncakeConnector:
                raise ValueError("Private mixed P lacks its configured native allocation connector")
            self._private_early = EarlyMixedPrefillAdmission(self, self._private_role)
            self.connector.bind_early_admission(self._private_early)

    def get_worker_startup_callback(self):
        return self._start_private_worker

    def _start_private_worker(self, rpc):
        role = self._private_role
        args = role.worker_engine_id, role.p_boot_id, role.dp_rank
        result = rpc("kitepond_start_private_mixed_prefill", timeout=20, args=args)
        if result != [_StartedPrefill(*args, role.is_owner)]:
            raise ValueError("Private mixed P startup did not return its worker identity")
        self._private_ack = result[0]

    def get_owner_worker_control_registration(self):
        return (_OWNER_METHODS, self._bind_private_worker) if self._private_role.is_owner else None

    def _bind_private_worker(self, rpc):
        if self._private_rpc is not None or self._private_ack is None or not self._private_ack.attached:
            raise ValueError("Private mixed P worker controls require its completed startup")
        self._private_rpc = rpc

    def _call(self, method, *args):
        if self._private_rpc is None:
            raise ValueError("Private mixed P worker controls are unavailable")
        results = self._private_rpc(method, args=args, timeout=20)
        if type(results) is not list or len(results) != 1:
            raise ValueError("Private mixed P worker controls need exactly one local TP1 result")
        return results[0]

    def add_private_mixed_prefill(self, request, source_wire, offer_wire):
        """Admit one real native Request using the D source and forward grant."""
        early = self._private_early
        if early is None or self._private_rpc is None:
            raise ValueError("Private mixed P early allocation is not active on this owner")
        early.authorize(request, source_wire, offer_wire)
        try:
            super().add_request(request)
        except BaseException:
            if request.request_id not in self.requests:
                early.retire(request)
            raise

    def private_mixed_prefill_reservation(self, request_id):
        if self._private_early is None:
            raise ValueError("Private mixed P early allocation is not active on this owner")
        return self._private_early.reservation(request_id)

    def stage_private_mixed_prefill(self, reservation, lease, permit, manifest, verifier, timeout):
        """Verify on the Core owner thread before sending a CUDA-free worker grant."""
        plan = plan_terminal_state_restore(
            self._private_role, reservation, self.kv_cache_manager.kv_cache_config,
            lease, permit, manifest, verifier,
        )
        early = self._private_early
        if early is not None:
            early.require_arm(reservation, lease, manifest)
        self._private_completions.arm(plan, lease, permit)
        if early is not None:
            early.begin_arm(reservation)
        actual = self._call("kitepond_private_mixed_arm", plan, lease, permit, manifest, timeout)
        if actual != reservation.sha256:
            raise ValueError("Private mixed P worker armed another destination")
        self._private_queued[reservation.request_id] = reservation
        return plan

    def cancel_private_mixed_unopened(self, request_id):
        reservation = self._private_queued.get(request_id)
        if reservation is None:
            return False
        proof = self._call("kitepond_private_mixed_unopened", reservation)
        if type(proof) is not MixedPrefillNeverOpened:
            raise ValueError("Private mixed P worker did not prove there was no write")
        self._private_completions.publish_unopened(proof)
        if self._call("kitepond_private_mixed_retire_unopened", proof) != proof:
            raise ValueError("Private mixed P worker did not acknowledge unopened retirement")
        self._private_completions.retire(proof)
        del self._private_queued[request_id]
        return proof

    def schedule(self, *args, **kwargs):
        if self._private_early is not None:
            expired = self._private_early.expired_unarmed()
            if expired:
                self.finish_requests(expired, RequestStatus.FINISHED_ABORTED)
        output = super().schedule(*args, **kwargs)
        if self._private_early is not None:
            self._private_early.observe_waiting(output)
        if self._private_queued:
            self._private_sequence += 1
            attach_mixed_prefill_lifetime(
                self._private_role, output, MixedPrefillLifetime(
                    self._private_sequence, initializing=tuple(self._private_queued.values()),
                ),
            )
            self._private_inflight.update(self._private_queued)
            self._private_queued.clear()
        return output

    def finish_requests(self, request_ids, finished_status):
        if (finished_status != RequestStatus.FINISHED_ABORTED
            or not (self._private_queued or self._private_inflight or self._private_early)):
            return super().finish_requests(request_ids, finished_status)
        if request_ids is None:
            ids = list(self.requests)
        elif isinstance(request_ids, str):
            ids = [request_ids]
        else:
            ids = list(dict.fromkeys(request_ids))
        unopened, remaining, no_writer = [], [], []
        for request_id in ids:
            request = self.requests.get(request_id)
            if request is not None and not request.is_finished():
                if request_id in self._private_queued:
                    self.cancel_private_mixed_unopened(request_id)
                    unopened.append(request)
                    continue
                if self._private_early is not None and self._private_early.can_retire_unarmed(request):
                    no_writer.append(request)
                reservation = self._private_inflight.get(request_id)
                if reservation is not None and self._call(
                    "kitepond_private_mixed_cancel_started", reservation,
                ) != reservation.sha256:
                    raise ValueError("Private mixed P worker changed its cancellation destination")
            remaining.append(request_id)
        finished = super().finish_requests(remaining, finished_status)
        for request in no_writer:
            if request.request_id not in self.requests:
                continue
            if request.request_id not in self._aborted_kv_loads or request.status is not finished_status:
                raise ValueError("Mixed P unarmed request disagrees with native cancellation")
            self._aborted_kv_loads.remove(request.request_id)
            self._free_blocks(request)
        return unopened + finished

    def _free_blocks(self, request):
        super()._free_blocks(request)
        if self._private_early is not None:
            self._private_early.retire(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        native = model_runner_output.kv_connector_output
        if native is not None and self._private_early is not None and self._private_early.unarmed(
            set(native.finished_recving or ()) | native.failed_recving
        ):
            raise ValueError("Mixed P received an unsolicited native completion before arm")
        filtered, receipts = self._private_completions.consume_worker_output(native)
        if filtered is not native:
            model_runner_output = replace(model_runner_output, kv_connector_output=filtered)
        result = super().update_from_output(scheduler_output, model_runner_output)
        for proof in receipts:
            if self._call("kitepond_private_mixed_ack", proof) != proof:
                raise ValueError("Private mixed P worker did not acknowledge the fenced completion")
            self._private_completions.retire(proof)
            self._private_inflight.pop(proof.request_id, None)
        return result
