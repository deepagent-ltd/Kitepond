# SPDX-License-Identifier: Apache-2.0
"""Private adapter for the native P allocation callbacks."""

import asyncio

from vllm import envs

from kitepond.core.readiness import ReadyAttempt

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector as NativeMooncakeConnector,
)
from vllm.v1.request import RequestStatus

from .glm_k0_routes import GlmK0SchedulerRoutes


class MooncakeConnector(NativeMooncakeConnector):
    _early_admission = None
    _producer_routes = None
    _producer_sources = None
    _producer_runtime = None

    def __init__(self, vllm_config, role, kv_cache_config):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        from .glm_mixed_prefill_entry import PRIVATE_LOCAL_APC
        from .glm_private_mixed_prefill import _PRODUCER, _private_role

        if role is KVConnectorRole.SCHEDULER and vllm_config.additional_config.get(PRIVATE_LOCAL_APC) is True:
            _private_role(vllm_config, scheduler_cache=kv_cache_config)
        super().__init__(vllm_config, role, kv_cache_config)
        self._resident_source_before_listen = None
        worker = self.connector_worker
        if worker is None:
            return

        if vllm_config.additional_config.get(_PRODUCER) is not True:
            return
        owner = _private_role(vllm_config)
        if not owner.is_owner:
            return

        from .glm_dp_prefill_handoff import GlmDpPrefillSources

        # Native cache registration starts the sender listener. Register the
        # four endpoints first. They have no published pages until the actual
        # runner is attached after the native GPU warmup.
        if worker.engine_id != owner.worker_engine_id:
            raise ValueError("Resident K0 P has another native transport owner")
        scopes = owner.owner_control_scopes()
        self._resident_source_before_listen = (
            owner,
            scopes,
            GlmDpPrefillSources(
                worker, scopes, owner.decode_host,
                timeout=float(envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT),
                mixed_bidirectional=True,
            ),
        )

    def bind_early_admission(self, owner, *, producer_ready=None):
        if self._early_admission is not None or self.connector_scheduler is None:
            raise ValueError("Mixed P early allocation requires its native scheduler connector")
        self._early_admission = owner
        if producer_ready is not None:
            self._producer_routes = GlmK0SchedulerRoutes()
            self._producer_ready = producer_ready

    def get_control_handler(self, namespace):
        from .glm_warm_control import NAMESPACE

        owner = self._early_admission
        if namespace == NAMESPACE and owner is not None:
            owner._require_owner()
            scheduler = owner._scheduler
            if scheduler.connector is not self or self.connector_scheduler is None:
                raise ValueError("Mixed P warm ingress belongs to its native scheduler")
            ingress = scheduler._private_warm_ingress
            if ingress is not None:
                return ingress.handle
        return super().get_control_handler(namespace)

    def bind_resident_source(self, runner, role, scopes):
        worker = self.connector_worker
        staged = self._resident_source_before_listen
        if (
            not role.is_owner
            or self._producer_sources is not None
            or worker is None
            or worker.engine_id != role.worker_engine_id
            or staged is None
            or staged[:2] != (role, scopes)
        ):
            raise ValueError("Resident K0 P requires its pre-listener native owner")
        runtime = runner.kitepond_k0
        runtime.bind_resident_authority(
            role.d_engine_id, role.d_boot_id, runner.device,
            producer=(role.worker_engine_id, role.p_boot_id, role.dp_rank),
        )
        sources = staged[2]
        sources.bind_runner(runner, runtime)
        self._producer_sources, self._producer_runtime = sources, runtime
        self._resident_source_before_listen = None

    def resident_boundary(self, attempt):
        if self._producer_sources is None or type(attempt) is not ReadyAttempt:
            raise ValueError("Resident K0 P has no matching native producer attempt")
        return self._producer_sources.completed_boundary(attempt)

    def start_load_kv(self, forward_context, **kwargs):
        if self._producer_runtime is not None:
            self._producer_runtime.bind_step(self._get_connector_metadata())
        return super().start_load_kv(forward_context, **kwargs)

    def wait_for_save(self):
        super().wait_for_save()
        if self._producer_sources is not None:
            self._producer_sources.collect()

    def get_transfer_results(self, finished_req_ids):
        sources = self._producer_sources
        if sources is not None and sources.has_fences():
            asyncio.run_coroutine_threadsafe(
                sources.discard_retired(), self.connector_worker.sender_loop,
            ).result()
        return super().get_transfer_results(finished_req_ids)

    def shutdown(self):
        staged = getattr(self, "_resident_source_before_listen", None)
        if staged is not None:
            self._resident_source_before_listen = None
            staged[2].close()
        if self._producer_sources is not None:
            self._producer_sources.close()
            self._producer_sources = None
            self.connector_worker.shutdown()
        super().shutdown()

    def on_new_request(self, request):
        routes = self._producer_routes
        if routes is None:
            return super().on_new_request(request)
        route = self._early_admission.producer_route(request)
        routes.stage(request, route)
        try:
            super().on_new_request(request)
            route.verify_truncation(request)
        except BaseException:
            routes.retire(request)
            raise

    def admitted_producer_prompt(self, request):
        routes = self._producer_routes
        if routes is None:
            return None
        return self._early_admission.original_producer_prompt(
            request, routes.require(request),
        )

    def build_connector_meta(self, scheduler_output):
        native = super().build_connector_meta(scheduler_output)
        if self._producer_routes is None:
            return native
        return self._producer_routes.build(
            scheduler_output, native, local_prefix=self._early_admission.first_local_prefix,
        )

    def request_finished_all_groups(self, request, block_ids):
        routes = self._producer_routes
        if routes is None:
            return super().request_finished_all_groups(request, block_ids)
        route = routes.require(request)
        try:
            if request.status is not RequestStatus.FINISHED_LENGTH_CAPPED:
                return super().request_finished_all_groups(request, block_ids)
            receipt = self._producer_ready(request, route.ticket.attempt)
            if receipt is None:
                # Use the same disposition as native producer abort.
                self.connector_scheduler._reqs_need_send.pop(request.request_id, None)
                self.connector_scheduler._reqs_not_processed.add(route.ticket.attempt.transfer_id)
                return False, None
            held, params = super().request_finished_all_groups(request, block_ids)
            if not held:
                return held, params
            return True, {**(params or {}), "kitepond_resident_prefill_ready": receipt}
        finally:
            routes.retire(request)

    def may_load_async(self, request):
        owner = self._early_admission
        if owner is not None and owner.waits_for_source(request):
            return True
        return super().may_load_async(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        owner = self._early_admission
        if owner is not None:
            match = owner.matched_tokens(request, num_computed_tokens)
            if match is not None:
                return match
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        owner = self._early_admission
        if owner is not None and owner.record_allocation(request, blocks, num_external_tokens):
            return
        return super().update_state_after_alloc(request, blocks, num_external_tokens)
