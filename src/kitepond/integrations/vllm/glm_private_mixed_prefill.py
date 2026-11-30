# SPDX-License-Identifier: Apache-2.0
"""Private GLM mixed P startup using the existing vLLM worker factories."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from importlib.metadata import version
import re
from threading import get_ident

from kitepond.core.readiness import ReadyAttempt, _digest
from kitepond.models.glm5next.fingerprint import config_fingerprint
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .glm_k0_routes import GlmK0Metadata
from .glm_k0_runtime import GlmK0PrefillRuntime
from .glm_k0_worker import GlmK0MTP
from .glm_mixed_prefill_completion import MixedPrefillSchedulerCompletions
from .glm_mixed_prefill_entry import (
    PRIVATE_EARLY_ALLOCATION,
    PRIVATE_LOCAL_APC,
    PRIVATE_RESIDENT_PRODUCER,
    GlmResidentPrefillWorker,
    MixedPrefillRole,
    matches_mixed_prefill_apc_profile,
)
from .glm_mixed_prefill_lifetime import MixedPrefillLifetime, attach_mixed_prefill_lifetime
from .glm_mixed_prefill_receive import bind_native_mixed_prefill_admitted
from .glm_mixed_prefill_runner import MixedPrefillNeverOpened
from .glm_mixed_prefill_state_restore import plan_terminal_state_restore
from .glm_private_mixed_prefill_connector import MooncakeConnector as EarlyMooncakeConnector

_ENABLED = "kitepond_glm_private_mixed_prefill"
_PRODUCER = PRIVATE_RESIDENT_PRODUCER
_BOUNDARY_METHOD = "kitepond_private_mixed_resident_boundary"
_PRODUCER_INGRESS = "kitepond_private_mixed_prefill_ingress"
_MODULE = "kitepond.integrations.vllm.glm_private_mixed_prefill"
_NATIVE_WARMUP_REQUEST = re.compile(r"_warmup_[0-9]+_")
_WORKER = f"{_MODULE}.GlmPrivateMixedPrefillWorker"
_SCHEDULER = f"{_MODULE}.GlmPrivateMixedPrefillScheduler"
_OWNER_METHODS = (
    "kitepond_private_mixed_arm",
    "kitepond_private_mixed_ack",
    "kitepond_private_mixed_unopened",
    "kitepond_private_mixed_cancel_started",
    "kitepond_private_mixed_retire_unopened",
)


def configure_private_mixed_prefill(
    config, *, early_allocation: bool = False, resident_producer: bool = False,
    local_apc: bool = False,
):
    """Select the two exact factory classes before spawning the isolated P engine."""
    window = config.additional_config.get("kitepond_glm_window")
    host = config.additional_config.get("kitepond_glm_host", {})
    if (
        version("vllm") != "0.34.0"
        or not callable(getattr(Scheduler, "get_worker_startup_callback", None))
        or not callable(getattr(Scheduler, "get_owner_worker_control_registration", None))
        or config.additional_config.get(_ENABLED) is not None
        or PRIVATE_EARLY_ALLOCATION in config.additional_config
        or type(early_allocation) is not bool
        or _PRODUCER in config.additional_config
        or type(resident_producer) is not bool
        or PRIVATE_LOCAL_APC in config.additional_config
        or type(local_apc) is not bool
        or (local_apc and (
            not resident_producer or not matches_mixed_prefill_apc_profile(config)
        ))
        or (resident_producer and (
            not early_allocation or not isinstance(host, dict)
            or not _digest(host.get("model_sha256"))
        ))
        or (early_allocation and (
            config.kv_transfer_config is None
            or config.kv_transfer_config.kv_connector_module_path is not None
            or config.cache_config.enable_prefix_caching is not local_apc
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
    if resident_producer:
        config.additional_config[_PRODUCER] = True
    if local_apc:
        config.additional_config[PRIVATE_LOCAL_APC] = True
    config.parallel_config.worker_cls = _WORKER
    config.scheduler_config.scheduler_cls = _SCHEDULER
    return config


def _private_role(config, *, scheduler_cache=None) -> MixedPrefillRole:
    if (
        version("vllm") != "0.34.0"
        or config.additional_config.get(_ENABLED) is not True
        or config.parallel_config.worker_cls != _WORKER
        or config.scheduler_config.scheduler_cls != _SCHEDULER
    ):
        raise ValueError("Mixed P private activation needs its exact worker and scheduler")
    return MixedPrefillRole.from_config(config, scheduler_cache=scheduler_cache)


@dataclass(frozen=True)
class _StartedPrefill:
    worker_engine_id: str
    boot_id: str
    dp_owner: int
    attached: bool


class _ResidentK0ModelRunner(GPUModelRunner):
    def __init__(self, config, device):
        host = config.additional_config["kitepond_glm_host"]
        self.kitepond_k0 = GlmK0PrefillRuntime(
            host["model_sha256"],
            config_fingerprint(config.model_config.hf_text_config.to_dict()),
        )
        super().__init__(config, device)

    def _make_speculator(self):
        return GlmK0MTP(self.vllm_config, self.device, self.kitepond_k0)


class GlmPrivateMixedPrefillWorker(GlmResidentPrefillWorker):
    """A separately selected experimental worker, after its EngineCore grants startup."""

    _private_started: _StartedPrefill | None = None
    _native_boot_warmup_thread: int | None = None

    def compile_or_warm_up_model(self):
        if self.vllm_config.additional_config.get(_PRODUCER) is not True:
            return super().compile_or_warm_up_model()

        speculator = self.model_runner.speculator
        if (
            self._private_started is not None
            or not self._resident_pages_bound
            or self._resident_runner_bridge is not None
            or self._native_boot_warmup_thread is not None
            or type(speculator) is not GlmK0MTP
            or speculator._native_boot_warmup_thread is not None
            or speculator._serving_dp_dummy
        ):
            raise RuntimeError("Expected one native pre-start resident P warmup")
        self._check_role()
        # vLLM runs scheduler-shaped JIT warmup before the startup callback.
        # The warmup owns its synthetic device work and has no admitted K0 route.
        thread = get_ident()
        self._native_boot_warmup_thread = thread
        speculator._native_boot_warmup_thread = thread
        try:
            return super().compile_or_warm_up_model()
        finally:
            speculator._native_boot_warmup_thread = None
            self._native_boot_warmup_thread = None

    def _make_resident_model_runner(self):
        if self.vllm_config.additional_config.get(_PRODUCER) is True:
            return _ResidentK0ModelRunner(self.vllm_config, self.device)
        return super()._make_resident_model_runner()

    def execute_dummy_batch(self) -> None:
        if self.vllm_config.additional_config.get(_PRODUCER) is not True:
            return super().execute_dummy_batch()
        speculator = self.model_runner.speculator
        if type(speculator) is not GlmK0MTP or speculator._serving_dp_dummy:
            raise RuntimeError("Resident K0 P cannot enter a foreign native DP dummy")
        speculator._serving_dp_dummy = True
        try:
            super().execute_dummy_batch()
        finally:
            speculator._serving_dp_dummy = False

    def kitepond_start_private_mixed_prefill(self, worker_id, boot_id, dp_rank):
        role = _private_role(self.vllm_config)
        self._check_role()
        if self._private_started is not None or (
            worker_id, boot_id, dp_rank
        ) != (role.worker_engine_id, role.p_boot_id, role.dp_rank):
            raise ValueError("Private mixed P startup changed its native owner")
        if role.is_owner:
            bridge = self.bind_mixed_prefill_runner_bridge()
            if self.vllm_config.additional_config.get(_PRODUCER) is True:
                connector = bridge.kv_connector
                if type(connector) is not EarlyMooncakeConnector or type(self.model_runner) is not _ResidentK0ModelRunner:
                    raise ValueError("Resident K0 source needs the selected native worker and connector")
                connector.bind_resident_source(
                    self.model_runner, role, self._resident_control_scopes,
                )
                bridge.enable_resident_producer()
                self.model_runner.kitepond_k0.bind_warm_import_verifier(
                    bridge.require_resident_warm_import,
                )
        self._private_started = _StartedPrefill(worker_id, boot_id, dp_rank, role.is_owner)
        return self._private_started

    def execute_model(self, scheduler_output: SchedulerOutput):
        thread = self._native_boot_warmup_thread
        if thread is not None:
            if (
                thread != get_ident()
                or type(scheduler_output) is not SchedulerOutput
                or scheduler_output.kv_connector_metadata is not None
                or scheduler_output.ec_connector_metadata is not None
                or scheduler_output.aux_output_connector_metadata is not None
            ):
                raise RuntimeError("Resident P warmup requires an unowned native synthetic step")
            request_ids = (
                set(scheduler_output.num_scheduled_tokens)
                | {req.req_id for req in scheduler_output.scheduled_new_reqs}
                | set(scheduler_output.scheduled_cached_reqs.req_ids)
                | set(scheduler_output.finished_req_ids)
            )
            if not request_ids or any(
                _NATIVE_WARMUP_REQUEST.fullmatch(req) is None for req in request_ids
            ):
                raise RuntimeError("Resident P warmup cannot run serving requests")
        elif self._private_started is None:
            return super().execute_model(scheduler_output)
        elif type(scheduler_output.kv_connector_metadata) is GlmK0Metadata:
            started = self._private_started
            new = {
                request.req_id: request for request in scheduler_output.scheduled_new_reqs
            }
            for chunk in scheduler_output.kv_connector_metadata.chunks:
                if (prefix := chunk.local_prefix) is None:
                    continue
                if not started.attached or not self.vllm_config.cache_config.enable_prefix_caching:
                    raise ValueError("Native P local prefix was sent to an unqualified worker")
                prefix.verify(chunk, (started.worker_engine_id, started.boot_id, started.dp_owner))
                prefix.verify_new_request(
                    new.get(chunk.request_id), scheduler_output.kv_cache_block_copies,
                )
        return Worker.execute_model(self, scheduler_output)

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

    def kitepond_private_mixed_resident_boundary(self, attempt):
        role, bridge = self._private_bridge()
        if self.vllm_config.additional_config.get(_PRODUCER) is not True:
            raise ValueError("Resident K0 P has no armed producer")
        boundary = bridge.kv_connector.resident_boundary(attempt)
        if boundary is None:
            return None
        return _ResidentBoundary(role.worker_engine_id, role.p_boot_id, role.dp_rank, attempt, boundary)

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


@dataclass(frozen=True)
class _ResidentBoundary:
    engine_id: str
    boot_id: str
    owner: int
    attempt: ReadyAttempt
    tokens: int


class GlmPrivateMixedPrefillScheduler(Scheduler):
    """Authorize and advance only the selected DP replica's mixed P returns."""

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        self._private_role = _private_role(vllm_config, scheduler_cache=kv_cache_config)
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        if vllm_config.additional_config.get(PRIVATE_LOCAL_APC) is True:
            # Keep native CoW source and destination pins through update_from_output
            # even on this single-batch scheduler. Connector metadata validates
            # ownership after the native CoW pairs are moved into SchedulerOutput.
            self.defer_block_free = True
        self._private_ack = None
        self._private_rpc = None
        self._private_completions = MixedPrefillSchedulerCompletions(self)
        self._private_arming = {}
        self._private_queued = {}
        self._private_inflight = {}
        self._private_sequence = 0
        self._private_early = None
        self._private_warm_ingress = None
        self._private_producer = vllm_config.additional_config.get(_PRODUCER) is True
        if self._private_producer and vllm_config.additional_config.get(PRIVATE_EARLY_ALLOCATION) is not True:
            raise ValueError("Resident K0 producer requires private early allocation")
        if self._private_role.is_owner and vllm_config.additional_config.get(PRIVATE_EARLY_ALLOCATION):
            from .glm_private_mixed_prefill_admission import EarlyMixedPrefillAdmission

            if type(self.connector) is not EarlyMooncakeConnector:
                raise ValueError("Private mixed P lacks its configured native allocation connector")
            self._private_early = EarlyMixedPrefillAdmission(self, self._private_role)
            self.connector.bind_early_admission(
                self._private_early,
                producer_ready=self._resident_ready if self._private_producer else None,
            )

    def _resident_ready(self, request, attempt):
        result = self._call(_BOUNDARY_METHOD, attempt)
        if result is None:
            return None
        role = self._private_role
        if type(result) is not _ResidentBoundary or (
            result.engine_id, result.boot_id, result.owner, result.attempt,
        ) != (role.worker_engine_id, role.p_boot_id, role.dp_rank, attempt):
            raise ValueError("Resident P READY returned a foreign native producer identity")
        return self._private_early.producer_ready(request, attempt, result.tokens, result.owner)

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
        if not self._private_role.is_owner:
            return None
        methods = _OWNER_METHODS + ((_BOUNDARY_METHOD,) if self._private_producer else ())
        return methods, self._bind_private_worker

    def _bind_private_worker(self, rpc):
        if self._private_rpc is not None or self._private_ack is None or not self._private_ack.attached:
            raise ValueError("Private mixed P worker controls require its completed startup")
        self._private_rpc = rpc
        from .glm_private_terminal_peer import LocalTerminalPeerClient, configured_port

        port = configured_port(self.vllm_config)
        if port is not None:
            identity = self._require_private_warm_binding()
            role = self._private_role
            client = LocalTerminalPeerClient(
                port, identity, self._private_early._messages,
                role.worker_engine_id, role.dp_rank,
            )
            self._install_private_warm_verifier(client.verifier(), peer=client)

    def _require_private_warm_binding(self):
        from .glm_terminal_bootstrap import TerminalStartupIdentity

        if (
            not self._private_producer
            or self._private_early is None
            or self._private_rpc is None
            or self._private_ack is None
            or not self._private_ack.attached
            or self._private_warm_ingress is not None
            or type(self.connector) is not EarlyMooncakeConnector
        ):
            raise ValueError("Private mixed P warm binding needs the enrolled native owners")
        self._private_early._require_owner()
        role = self._private_role
        return TerminalStartupIdentity(
            role.d_engine_id, role.d_boot_id,
            self.vllm_config.additional_config["kitepond_glm_host"]["model_sha256"],
        )

    def _install_private_warm_verifier(self, verifier, *, peer=None):
        from .glm_private_mixed_warm import GlmPrivateMixedWarmIngress

        ingress = GlmPrivateMixedWarmIngress(
            self, self._private_early._control, verifier, peer=peer,
        )
        self._private_warm_ingress = ingress
        return ingress

    def bind_private_mixed_warm_ingress(self, decode_startup):
        """Bind current D enrollment on the actual P Core owner thread."""
        from .glm_terminal_bootstrap import GlmTerminalStartup

        if type(decode_startup) is not GlmTerminalStartup:
            raise ValueError("Private mixed P warm binding needs the enrolled native owners")
        identity = self._require_private_warm_binding()
        return self._install_private_warm_verifier(decode_startup.require_local_prefill_verifier(identity))

    def _call(self, method, *args):
        if self._private_rpc is None:
            raise ValueError("Private mixed P worker controls are unavailable")
        results = self._private_rpc(method, args=args, timeout=20)
        if type(results) is not list or len(results) != 1:
            raise ValueError("Private mixed P worker controls need exactly one local TP1 result")
        return results[0]

    def add_request(self, request):
        if request.request_id in self._private_arming:
            raise ValueError("Private mixed P still holds an unconfirmed worker arm for this request")
        if not self._private_producer:
            return super().add_request(request)
        params = request.kv_transfer_params
        ingress = params.get(_PRODUCER_INGRESS) if type(params) is dict else None
        if (
            type(ingress) is not dict
            or ingress.keys() not in ({"offer"}, {"source", "offer"})
            or params.keys() != {"transfer_id", _PRODUCER_INGRESS}
        ):
            raise ValueError("Resident K0 P requires its signed continuation ingress or cold offer")
        del params[_PRODUCER_INGRESS]
        try:
            if "source" in ingress:
                return self.add_private_mixed_prefill(request, ingress["source"], ingress["offer"])
            return self._add_private_cold_prefill(request, ingress["offer"])
        except BaseException:
            if request.request_id not in self.requests:
                params[_PRODUCER_INGRESS] = ingress
            raise

    def _add_private_cold_prefill(self, request, offer_wire):
        early = self._private_early
        if not self._private_producer or early is None or self._private_rpc is None:
            raise ValueError("Resident K0 cold P is not active on this owner")
        early.authorize_cold(request, offer_wire)
        return self._enqueue_private_prefill(request)

    def add_private_mixed_prefill(self, request, source_wire, offer_wire):
        """Admit one real native Request using the D source and forward grant."""
        early = self._private_early
        if early is None or self._private_rpc is None:
            raise ValueError("Private mixed P early allocation is not active on this owner")
        if request.request_id in self._private_arming:
            raise ValueError("Private mixed P still holds an unconfirmed worker arm for this request")
        early.authorize(request, source_wire, offer_wire)
        return self._enqueue_private_prefill(request)

    def _enqueue_private_prefill(self, request):
        try:
            super().add_request(request)
        except BaseException:
            if request.request_id not in self.requests:
                self._private_early.retire(request)
            raise

    def private_mixed_prefill_reservation(self, request_id):
        if self._private_early is None:
            raise ValueError("Private mixed P early allocation is not active on this owner")
        return self._private_early.reservation(request_id)

    def stage_private_mixed_prefill(self, reservation, lease, permit, manifest, verifier, timeout):
        """Verify on the Core owner thread before sending a CUDA-free worker grant."""
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("Private mixed P worker timeout must be bounded")
        request_id = reservation.request_id
        if request_id in self._private_arming or request_id in self._private_queued or request_id in self._private_inflight:
            raise ValueError("Private mixed P worker already holds this request ID")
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
        self._private_arming[request_id] = reservation
        actual = self._call("kitepond_private_mixed_arm", plan, lease, permit, manifest, timeout)
        if actual != reservation.sha256:
            raise ValueError("Private mixed P worker armed another destination")
        self._private_queued[request_id] = self._private_arming.pop(request_id)
        return plan

    def private_mixed_arm_unconfirmed(self, request_id):
        return request_id in self._private_arming

    def cancel_private_mixed_transfer(self, request_id):
        if self.private_mixed_arm_unconfirmed(request_id) or request_id in self._private_queued:
            self.cancel_private_mixed_unopened(request_id)
        elif request_id in self._private_inflight:
            self.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
        else:
            raise ValueError("Private mixed P lost its native transfer")

    def cancel_private_mixed_unopened(self, request_id):
        reservation = self._private_queued.get(request_id) or self._private_arming.get(request_id)
        if reservation is None:
            return False
        proof = self._private_completions.unopened(request_id)
        if proof is None:
            proof = self._call("kitepond_private_mixed_unopened", reservation)
            if type(proof) is not MixedPrefillNeverOpened:
                raise ValueError("Private mixed P worker did not prove there was no write")
            # A lost retirement response must never let this request re-enter schedule.
            self._private_arming[request_id] = reservation
            self._private_queued.pop(request_id, None)
            self._private_completions.publish_unopened(proof)
        if self._call("kitepond_private_mixed_retire_unopened", proof) != proof:
            raise ValueError("Private mixed P worker did not acknowledge unopened retirement")
        self._private_completions.retire(proof)
        del self._private_arming[request_id]
        self._record_private_completion(proof)
        return proof

    def has_requests(self):
        return bool(self._private_inflight) or super().has_requests()

    def _record_private_completion(self, proof):
        if self._private_warm_ingress is not None:
            self._private_warm_ingress.observe_completion(proof)

    def _ack_private_completion(self, proof):
        if proof.request_id not in self._private_inflight:
            raise ValueError("Private mixed P received a completion before native scheduling")
        if self._call("kitepond_private_mixed_ack", proof) != proof:
            raise ValueError("Private mixed P worker did not acknowledge the fenced completion")

    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        result = super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        if self._private_producer and self._private_early is not None:
            return self._private_early.local_prefix_lookup(request, result)
        return result

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        count = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens,
        )
        if self._private_early is not None and self.cache_config.enable_prefix_caching:
            return self._private_early.fit_first_local_chunk(request, count)
        return count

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
            or not (self._private_arming or self._private_queued or self._private_inflight or self._private_early)):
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
                if request_id in self._private_queued or request_id in self._private_arming:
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
        if self._private_warm_ingress is not None:
            for request in finished:
                if request.request_id in self._private_inflight:
                    self._private_warm_ingress.observe_abort(request.request_id)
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
        filtered, receipts = self._private_completions.consume_worker_output(
            native, before_publish=self._ack_private_completion,
        )
        if filtered is not native:
            model_runner_output = replace(model_runner_output, kv_connector_output=filtered)
        result = super().update_from_output(scheduler_output, model_runner_output)
        for proof in receipts:
            self._private_completions.retire(proof)
            self._private_inflight.pop(proof.request_id, None)
            self._record_private_completion(proof)
        return result
