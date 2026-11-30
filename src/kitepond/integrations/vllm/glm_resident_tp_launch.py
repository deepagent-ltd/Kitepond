# SPDX-License-Identifier: Apache-2.0
"""Native vLLM startup and admission for the resident TP4 mixed P role."""

import asyncio
import re
from dataclasses import dataclass, replace
from ipaddress import IPv4Address
from secrets import token_hex
from threading import get_ident
from time import monotonic_ns
from urllib.parse import urlsplit

from kitepond.core.readiness import ReadyAttempt, _digest
from kitepond.models.glm5next.fingerprint import config_fingerprint
from kitepond.models.glm5next.frontier import digest as digest_tokens
from kitepond.models.glm5next.layout import Glm5NextPDLayout
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
)
from vllm.distributed.parallel_state import get_dcp_group
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .glm_dcp_prefill_dp_decode import GlmDcpPrefillDpDecodeScope
from .glm_k0_routes import K0_CONFIG, GlmK0Metadata, GlmK0Route, GlmK0SchedulerRoutes
from .glm_k0_runtime import GlmK0PrefillRuntime
from .glm_k0_worker import GlmK0MTP
from .glm_mixed_forward_control import (
    PREFILL_NAMESPACE,
    TP_PREFILL_PARAM,
    GlmMixedForwardControl,
    GlmResidentPrefillCommand,
    GlmResidentPrefillOffer,
    GlmResidentRankReady,
)
from .glm_resident_tp_return_control import prefill_terminal_control
from .glm_resident_tp_source import GlmResidentTpPrefillSource
from .glm_reverse_terminal_control import P_TERMINAL_OPERATIONS
from .glm_tp_return_native import GlmResidentTpReturnWorker
from .glm_tp_return_scheduler import RETURN_WORKER_METHODS, GlmNativeTpReturnOwner
from .host_authority import NativeHostGrant
from .ready_transport import ReadyTicket
from .terminal_checkpoint import TerminalTransferIdentity

_PREPARE = "kitepond_prepare_resident_tp_prefill"
_RETIRE = "kitepond_retire_resident_tp_prefill"


@dataclass(frozen=True)
class _Profile:
    relay: GlmMixedForwardControl
    decode_host: str
    model_sha256: str
    decode_bootstrap: str | None

    @classmethod
    def from_config(cls, cfg):
        opts = cfg.additional_config
        settings = opts.get(TP_PREFILL_PARAM)
        k0 = opts.get(K0_CONFIG)
        transfer = cfg.kv_transfer_config
        parallel = cfg.parallel_config
        if (
            type(settings) is not dict
            or settings.keys() - {"decode_bootstrap"} != {"relay_file", "decode_host"}
            or type(k0) is not dict
            or k0.keys() != {"model_sha256"}
            or not _digest(k0["model_sha256"])
            or transfer is None
            or transfer.kv_role
            != ("kv_both" if "decode_bootstrap" in settings else "kv_producer")
            or (
                parallel.tensor_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
                parallel.cp_kv_cache_interleave_size,
            )
            != (4, 1, 1, 1, 4, 4)
            or not parallel.enable_expert_parallel
            or cfg.cache_config.enable_prefix_caching
            or cfg.cache_config.enable_extensible_kv_cache
            or cfg.scheduler_config.async_scheduling is not False
            or cfg.num_speculative_tokens != 3
            or cfg.speculative_config.method != "mtp"
        ):
            raise ValueError("Resident mixed P requires native TP4/DCP4/EP4 MTP3")
        relay = GlmMixedForwardControl.from_file(settings["relay_file"])
        endpoint = urlsplit(relay.bootstrap_address)
        if (
            transfer.engine_id != relay.prefill_engine_id
            or endpoint.scheme != "http"
            or not endpoint.hostname
            or not endpoint.port
            or endpoint.netloc
            != transfer.kv_connector_extra_config.get("bootstrap_server_address")
            or endpoint.path
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "Resident TP P bootstrap does not match its authenticated engine"
            )
        decode_host = str(IPv4Address(settings["decode_host"]))
        bootstrap = settings.get("decode_bootstrap")
        if "decode_bootstrap" in settings:
            if type(bootstrap) is not str:
                raise ValueError(
                    "Resident TP P reverse bootstrap must be an HTTP endpoint"
                )
            endpoint = urlsplit(bootstrap)
            if (
                endpoint.scheme != "http"
                or endpoint.hostname != decode_host
                or not endpoint.port
                or endpoint.username is not None
                or endpoint.path
                or endpoint.query
                or endpoint.fragment
                or relay.identity[-1] != 2
            ):
                raise ValueError(
                    "Resident TP P reverse bootstrap changed the selected D owner"
                )
        return cls(relay, decode_host, k0["model_sha256"], bootstrap)


class GlmResidentTpPrefillMooncakeConnector(MooncakeConnector):
    """Register the P writer role at the native connector creation boundary."""

    def __init__(self, vllm_config, role, kv_cache_config):
        self.profile = _Profile.from_config(vllm_config)
        self._routes = (
            GlmK0SchedulerRoutes() if role is KVConnectorRole.SCHEDULER else None
        )
        self._owner = None
        self.source = None
        self.reverse_worker = None
        super().__init__(vllm_config, role, kv_cache_config)
        if role is KVConnectorRole.WORKER:
            worker = self.connector_worker
            dcp = get_dcp_group()
            if dcp.world_size != 4 or dcp.rank_in_group != worker.tp_rank:
                raise ValueError("Resident TP P worker has misaligned native DCP rank")
            self.source = GlmResidentTpPrefillSource(
                worker,
                self.profile.relay.routes[worker.tp_rank],
                self.profile.decode_host,
                self.profile.relay.timeout,
            )

    def bind_owner(self, owner):
        if self._routes is None or self._owner is not None:
            raise ValueError("Resident TP P requires one native scheduler owner")
        self._owner = owner

    def get_control_handler(self, namespace):
        if namespace == PREFILL_NAMESPACE and self._owner is not None:
            return self._owner.prefill_control
        return super().get_control_handler(namespace)

    def stage_prefill(self, request, grant, ticket, imported_tokens=0):
        self._routes.stage(
            request,
            GlmK0Route.from_native_request(
                request,
                grant,
                ticket,
                imported_tokens=imported_tokens,
            ),
        )

    def may_load_async(self, request):
        owner = None if self._owner is None else self._owner.native_return
        if owner is not None and owner.owns_unpublished(request):
            return True
        return super().may_load_async(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        owner = None if self._owner is None else self._owner.native_return
        if owner is not None:
            matched = owner.matched(request, num_computed_tokens)
            if matched is not None:
                return matched, True
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        owner = None if self._owner is None else self._owner.native_return
        if owner is not None and owner.owns_unpublished(request):
            owner.on_allocation(request, blocks, num_external_tokens)
            return
        return super().update_state_after_alloc(request, blocks, num_external_tokens)

    def on_new_request(self, request):
        plan = self._routes.require(request)
        super().on_new_request(request)
        plan.verify_truncation(request)

    def request_finished_all_groups(self, request, block_ids):
        held, response = super().request_finished_all_groups(request, block_ids)
        self._routes.retire(request)
        self._owner.complete_native_prefill(request, held)
        return held, response

    def build_connector_meta(self, scheduler_output):
        owner = None if self._owner is None else self._owner.native_return
        if owner is not None:
            owner.normalize_first_k0_step(scheduler_output)
        return self._routes.build(
            scheduler_output, super().build_connector_meta(scheduler_output)
        )

    def bind_runner(self, runner):
        rank_source = self.source
        profile = self.profile
        if (
            rank_source is None
            or runner.kitepond_k0.model_sha256 != profile.model_sha256
        ):
            raise ValueError("Resident TP P runner changed the startup model identity")
        rank_source.bind_runner(runner)
        if profile.decode_bootstrap is not None:
            self.reverse_worker = GlmResidentTpReturnWorker(
                self.connector_worker,
                profile.relay,
                profile.decode_bootstrap,
                runner,
                rank_source._tail_stamps,
            )
            runner.kitepond_k0.bind_warm_import_verifier(
                self.reverse_worker.verify_warm_import,
            )
        runner.kitepond_k0.bind_resident_authority(
            profile.relay.decode_engine_id,
            profile.relay.identity[3],
            runner.device,
        )

    def start_load_kv(self, forward_context, **kwargs):
        self.source.runner.kitepond_k0.bind_step(self._get_connector_metadata())
        super().start_load_kv(forward_context, **kwargs)

    def wait_for_save(self):
        super().wait_for_save()
        self.source.capture_native_fences()

    def shutdown(self):
        if self.source is not None:
            self.source.close()
        super().shutdown()


@dataclass
class _Pending:
    request: Request
    command: GlmResidentPrefillCommand
    scope: GlmDcpPrefillDpDecodeScope
    ticket: ReadyTicket
    held: bool = False
    offer: GlmResidentPrefillOffer | None = None


class GlmResidentTpPrefillScheduler(Scheduler):
    """Stage the exact admitted request and ask native workers for four source fences."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if type(self.connector) is not GlmResidentTpPrefillMooncakeConnector:
            raise ValueError("Resident TP P requires the native mixed connector")
        self.connector.bind_owner(self)
        self._active: _Pending | None = None
        self._rpc = None
        self._seen: dict[str, int] = {}

        self.native_return = (
            GlmNativeTpReturnOwner(self, self.connector.profile)
            if self.connector.profile.decode_bootstrap is not None
            else None
        )
        if self.native_return is not None and self.recompute_kv_load_failures:
            raise ValueError(
                "Mixed P native return requires kv_load_failure_policy=fail"
            )

    def get_owner_worker_control_registration(self):
        def bind(rpc):
            if self._rpc is not None:
                raise ValueError("Resident TP P worker owner already enrolled")
            self._rpc = rpc

        methods = (_PREPARE, _RETIRE)
        if self.native_return is not None:
            methods += RETURN_WORKER_METHODS
        return methods, bind

    def add_request(self, request):
        params = request.kv_transfer_params or {}
        profile = self.connector.profile
        command = profile.relay.open_prefill("admit", params.get(TP_PREFILL_PARAM))
        tokens = request.prompt_token_ids
        if (
            self._active is not None
            or self._rpc is None
            or request.request_id != command.prefill_request_id
            or request.request_id in self.requests
            or params.keys() != {TP_PREFILL_PARAM, "transfer_id", "do_remote_decode"}
            or params["transfer_id"] != command.transfer_id
            or params["do_remote_decode"] is not True
            or tokens is None
            or len(tokens) != command.original_tokens
            or request.max_tokens != 1
            or request.prompt_embeds is not None
            or request.has_encoder_inputs
            or request.resumable
            or request.skip_reading_external_kv
            or not request.sampling_params.ignore_eos
            or digest_tokens(list(tokens)) != command.prompt_sha256
        ):
            raise ValueError(
                "Resident TP P request differs from its exact admitted prompt"
            )
        now = monotonic_ns()
        for transfer, deadline in tuple(self._seen.items()):
            if deadline <= now:
                del self._seen[transfer]
        if command.transfer_id in self._seen or len(self._seen) >= 128:
            raise ValueError(
                "Resident TP P transfer was already admitted or at capacity"
            )
        p_engine, p_boot, d_engine, d_boot, owner = profile.relay.identity
        config = config_fingerprint(
            self.vllm_config.model_config.hf_text_config.to_dict()
        )
        boundary = command.original_tokens - 1
        transfer = TerminalTransferIdentity(
            request.request_id,
            command.transfer_id,
            command.epoch,
            p_engine,
            p_boot,
            profile.model_sha256,
            config,
            command.deadline_monotonic_ns,
        )
        layout = Glm5NextPDLayout(
            request.request_id,
            profile.model_sha256,
            config,
            0,
            command.epoch,
            boundary,
            boundary,
            0,
            "decode_ready",
        )
        scope = GlmDcpPrefillDpDecodeScope(transfer, layout, d_engine, d_boot, owner)
        # The K0 route's grant supplies immutable identity only. Resident TP P
        # does not reserve shared-host pages.
        grant = NativeHostGrant(
            d_engine,
            d_boot,
            request.request_id,
            command.transfer_id,
            command.epoch,
            0,
            command.original_tokens,
            (),
            (),
            None,
        )
        attempt = ReadyAttempt(
            request.request_id, command.transfer_id, command.epoch, grant.sha256
        )
        ticket = ReadyTicket(attempt, token_hex(16))
        imported = 0
        reverse = self.native_return
        if reverse is not None:
            imported = reverse.attach(command, request)
        elif command.original_tokens != 4097:
            raise ValueError(
                "Resident TP P warm continuation needs its native receiver"
            )
        self.connector.stage_prefill(request, grant, ticket, imported)
        self._active = _Pending(request, command, scope, ticket)
        try:
            super().add_request(request)
        except BaseException:
            if request.request_id not in self.requests:
                self._active = None
                self.connector._routes.retire(request)
                if reverse is not None:
                    reverse.retire_request(request)
            raise
        self._seen[command.transfer_id] = command.deadline_monotonic_ns

    def complete_native_prefill(self, request, held):
        active = self._active
        if active is None or active.request is not request:
            raise ValueError("Resident TP P retired a different native request")
        active.held = held

    def prefill_control(self, operation, envelope):
        relay = self.connector.profile.relay
        if operation in P_TERMINAL_OPERATIONS:
            if self.native_return is None:
                raise ValueError("Resident P warm receiver is not enabled")
            return prefill_terminal_control(
                self.native_return, relay, operation, envelope
            )
        command = relay.open_prefill(operation, envelope)
        active = self._active
        if operation == "admit" or active is None or active.command != command:
            raise ValueError("Resident TP P has no active native transfer")
        if operation == "cancel":
            retired = self._rpc(_RETIRE, timeout=5, args=(active.ticket.attempt,))
            if len(retired) != 4 or not all(type(rank) is bool for rank in retired):
                raise ValueError(
                    "Resident TP P cancel could not identify its native workers"
                )
            if not active.request.is_finished():
                self.finish_requests(
                    active.request.request_id, RequestStatus.FINISHED_ABORTED
                )
            return {
                "cancelled": True,
                "awaiting_fence": active.held and not all(retired),
            }
        if not active.held:
            return {"arm": None}
        if active.offer is None:
            rows = self._rpc(_PREPARE, timeout=5, args=(active.scope,))
            if len(rows) != 4:
                raise ValueError(
                    "Resident TP P requires all four native worker replies"
                )
            if any(row is None for row in rows):
                return {"arm": None}
            if not all(type(row) is GlmResidentRankReady for row in rows):
                raise ValueError("Resident TP P worker returned a foreign READY type")
            offer = GlmResidentPrefillOffer(
                active.scope,
                tuple(sorted(rows, key=lambda row: row.receipt.rank)),
                command.decode_request_id,
                command.prompt_sha256,
            )
            ready = offer.ready(relay.routes)
            if ready.attempt != active.ticket.attempt:
                raise ValueError(
                    "Resident TP P workers changed the actual admitted lease"
                )
            active.offer = offer
        return {"arm": relay.seal("arm", active.offer)}

    def schedule(self, *args, **kwargs):
        reverse = self.native_return
        if reverse is not None:
            reverse.expire_idle_prefix()
        plan = super().schedule(*args, **kwargs)
        if reverse is not None:
            reverse.observe_schedule(plan)
            reverse.observe_first_read(plan)
        return plan

    def update_from_output(self, scheduler_output, model_runner_output):
        reverse = self.native_return
        pending = None if reverse is None else reverse.pending
        if pending is not None and pending.request is not None:
            key = pending.request.request_id
            transfer = model_runner_output.kv_connector_output
            if pending.published and not reverse.ledger["loaded"]:
                transfer = transfer if transfer is not None else KVConnectorOutput()
                transfer = replace(
                    transfer,
                    failed_recving=set(transfer.failed_recving or ()) | {key},
                    finished_recving=set(transfer.finished_recving or ()) | {key},
                    finished_sending=set(transfer.finished_sending or ()) - {key},
                )
            elif (
                not pending.published
                and transfer is not None
                and key in (transfer.failed_recving or ())
            ):
                # Native failures are consumed before the completion hook.
                # Hold private pages until the owner authenticates all fences.
                transfer = replace(
                    transfer, failed_recving=set(transfer.failed_recving) - {key}
                )
            if transfer is not model_runner_output.kv_connector_output:
                model_runner_output = replace(
                    model_runner_output, kv_connector_output=transfer
                )
        return super().update_from_output(scheduler_output, model_runner_output)

    def _publish_native_return(self, output):
        return super()._update_from_kv_xfer_finished(output)

    def _update_from_kv_xfer_finished(self, output):
        reverse = self.native_return
        pending = None if reverse is None else reverse.pending
        if (
            pending is not None
            and pending.request is not None
            and not pending.published
        ):
            key = pending.request.request_id
            output = replace(
                output,
                finished_recving=set(output.finished_recving or ()) - {key},
                failed_recving=set(output.failed_recving or ()) - {key},
                finished_sending=set(output.finished_sending or ()) - {key},
            )
        return super()._update_from_kv_xfer_finished(output)

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        reverse = self.native_return
        pending = None if reverse is None else reverse.pending
        if pending is not None and pending.request is not None and pending.read is None:
            request = pending.request
            if request.is_finished() and request.request_id in self._aborted_kv_loads:
                self._publish_native_return(
                    KVConnectorOutput(finished_recving={request.request_id})
                )
        return finished

    def _free_blocks(self, request):
        reverse = self.native_return
        if reverse is not None:
            reverse.retire_request(request)
        active = self._active
        if active is not None and active.request is request:
            if reverse is not None:
                reverse.retain_forward_prefix(active)
            if active.offer is None:
                # Native expiry can release a send loan without an API poll.
                self._rpc(_RETIRE, timeout=5, args=(active.ticket.attempt,))
            self._active = None
        return super()._free_blocks(request)


class _ResidentTpK0Runner(GPUModelRunner):
    def __init__(self, config, device):
        profile = _Profile.from_config(config)
        self.kitepond_k0 = GlmK0PrefillRuntime(
            profile.model_sha256,
            config_fingerprint(config.model_config.hf_text_config.to_dict()),
        )
        super().__init__(config, device)

    def _make_speculator(self):
        return GlmK0MTP(self.vllm_config, self.device, self.kitepond_k0)

    def gather_batch_req_state(self, scheduler_output, dummy_run):
        batch, uniform = super().gather_batch_req_state(scheduler_output, dummy_run)
        metadata = scheduler_output.kv_connector_metadata
        if (
            batch is None
            or type(metadata) is not GlmK0Metadata
            or len(metadata.chunks) != 1
            or not scheduler_output.skip_drafts
            or scheduler_output.num_spec_tokens_to_schedule != 0
            or scheduler_output.scheduled_spec_decode_tokens
            or batch.prefill_runs_as_decode_np is None
            or len(batch.req_ids) != 1
            or not batch.prefill_runs_as_decode_np[0]
        ):
            return batch, uniform
        chunk = metadata.chunks[0]
        if (
            not 0 <= chunk.route.imported_tokens <= chunk.start
            or chunk.start <= 0
            or not chunk.final
            or chunk.end - chunk.start != 1
            or batch.req_ids[0] != chunk.request_id
            or batch.num_computed_prefill_tokens_np[0] != chunk.start
            or batch.prefill_len_np[0] != chunk.end
        ):
            return batch, uniform
        # The registered K0 route owns a fenced import or prior local state.
        # The final causal prompt row must use the native non-spec state layout.
        return batch._replace(
            prefill_runs_as_decode_np=None, decode_graph_eligible=False
        ), None


_NATIVE_WARMUP_REQUEST = re.compile(r"_warmup_[0-9]+_")


class GlmResidentTpPrefillWorker(Worker):
    """Attach native KPool/cache views at the initialized worker boundary."""

    _native_warmup_thread = None

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            raise ValueError("GLM resident TP P requires a text runner")
        return _ResidentTpK0Runner(self.vllm_config, self.device)

    def compile_or_warm_up_model(self):
        speculator = self.model_runner.speculator
        if (
            self._native_warmup_thread is not None
            or type(speculator) is not GlmK0MTP
            or speculator._native_boot_warmup_thread is not None
            or self._connector().source.runner is not self.model_runner
        ):
            raise RuntimeError("Resident TP P startup needs one bound native warmup")
        thread = get_ident()
        self._native_warmup_thread = speculator._native_boot_warmup_thread = thread
        try:
            return super().compile_or_warm_up_model()
        finally:
            self._native_warmup_thread = speculator._native_boot_warmup_thread = None

    def execute_model(self, scheduler_output):
        thread = self._native_warmup_thread
        if thread is not None:
            if (
                thread != get_ident()
                or type(scheduler_output) is not SchedulerOutput
                or scheduler_output.kv_connector_metadata is not None
                or scheduler_output.ec_connector_metadata is not None
                or scheduler_output.aux_output_connector_metadata is not None
            ):
                raise ValueError(
                    "Resident TP P warmup can only use unowned native work"
                )
            ids = (
                set(scheduler_output.num_scheduled_tokens)
                | {request.req_id for request in scheduler_output.scheduled_new_reqs}
                | set(scheduler_output.scheduled_cached_reqs.req_ids)
                | set(scheduler_output.finished_req_ids)
            )
            if not ids or any(
                _NATIVE_WARMUP_REQUEST.fullmatch(key) is None for key in ids
            ):
                raise ValueError(
                    "Resident TP P warmup cannot process a serving request"
                )
        elif type(scheduler_output.kv_connector_metadata) is GlmK0Metadata:
            reverse = self._connector().reverse_worker
            if reverse is not None:
                reverse.before_native_step(scheduler_output.kv_connector_metadata)
        return super().execute_model(scheduler_output)

    def _connector(self):
        connector = get_kv_transfer_group()
        if type(connector) is not GlmResidentTpPrefillMooncakeConnector:
            raise ValueError("Resident TP P worker has a different native connector")
        return connector

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        self._connector().bind_runner(self.model_runner)

    def kitepond_prepare_resident_tp_prefill(self, scope):
        source = self._connector().source
        return asyncio.run_coroutine_threadsafe(
            source.prepare_live(scope),
            source.worker.sender_loop,
        ).result(timeout=4)

    def kitepond_retire_resident_tp_prefill(self, attempt):
        source = self._connector().source
        return asyncio.run_coroutine_threadsafe(
            source.retire_offer(attempt),
            source.worker.sender_loop,
        ).result(timeout=4)

    def kitepond_prepare_mixed_tp_return(self, reservation):
        return self._connector().reverse_worker.prepare(reservation)

    def kitepond_start_mixed_tp_return(self, reservation, read, attempts):
        self._connector().reverse_worker.start(reservation, read, attempts)

    def kitepond_poll_mixed_tp_return(self, reservation):
        return self._connector().reverse_worker.poll(reservation)

    def kitepond_retire_mixed_tp_return(self, reservation, publish: bool = False):
        return self._connector().reverse_worker.retire(reservation, publish)

    def kitepond_cancel_mixed_tp_return(self, reservation):
        self._connector().reverse_worker.cancel(reservation)
