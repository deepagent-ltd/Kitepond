# SPDX-License-Identifier: Apache-2.0
"""Native reserved ingress for TP4/DCP4 prefill into one DP4 decode owner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from secrets import token_hex
from threading import get_ident
from time import monotonic_ns
from urllib.parse import urlsplit

from kitepond.integrations.mooncake.named_control import GlmWindowControlScope
from kitepond.models.glm5next.frontier import digest as digest_tokens
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from .glm_dcp_prefill_dp_decode import (
    GlmDcpPrefillDpDecodeReservation,
    GlmDcpPrefillDpDecodeScope,
    GlmDcpPrefillReady,
    GlmDcpPrefillSettlement,
)
from .glm_mixed_forward_control import NAMESPACE, GlmMixedForwardControl
from .glm_resident_dp_terminal_frames import PROFILE as FRAME_PROFILE
from .glm_resident_dp_terminal_frames import GlmResidentDpTerminalFrameScheduler
from .glm_resident_dp_terminal_writers import ResidentDpTerminalWriters
from .glm_reverse_terminal_control import (
    TERMINAL_WORKER_METHODS,
    ReverseTerminalControl,
)

INGRESS_PARAM = "kitepond_glm_dp_decode_ingress"
_START_METHOD = "kitepond_start_glm_dp_decode_ingress"
_POLL_METHOD = "kitepond_poll_glm_dp_decode_ingress"


@dataclass
class _Pending:
    scope: GlmDcpPrefillDpDecodeScope
    ready: GlmDcpPrefillReady
    external_request_id: str
    prompt_sha256: str
    nonce: str
    request: Request | None = None
    observed_blocks: tuple[tuple[int, ...], ...] | None = None
    reservation: GlmDcpPrefillDpDecodeReservation | None = None
    submitted: bool = False

    @property
    def tokens(self) -> int:
        return self.scope.layout.target_valid_tokens


def _matches_native_request(native: str, external: str) -> bool:
    if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
        return native == external
    prefix, _, suffix = native.rpartition("-")
    return (
        prefix == external
        and len(suffix) == 8
        and all(char in "0123456789abcdef" for char in suffix)
    )


class GlmDpDecodeIngressMooncakeConnector(MooncakeConnector):
    """Let the resident D transfer own only explicitly staged native requests."""

    _mixed_owner = None

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.terminal_transport = None
        if role is not KVConnectorRole.WORKER:
            return
        profile = vllm_config.additional_config[INGRESS_PARAM]
        if (
            profile.get("terminal_return") is not True
            or profile["decode_dp_owner"]
            != vllm_config.parallel_config.data_parallel_index
        ):
            return
        if (
            self.connector_worker is None
            or vllm_config.kv_transfer_config.kv_role != "kv_both"
        ):
            raise ValueError("Mixed D terminal needs a bidirectional native worker")
        # vLLM starts its listener during model-runner cache registration. Attach
        # all namespaces at connector creation before that registration can run.
        relay = GlmMixedForwardControl.from_file(profile["relay_file"])
        self.terminal_transport = ResidentDpTerminalWriters(
            self.connector_worker,
            tuple(
                replace(route, reverse=True, forward_abort=False)
                for route in relay.routes
            ),
            prefill_host=urlsplit(relay.bootstrap_address).hostname,
        )

    def bind_mixed_owner(self, scheduler) -> None:
        if self.connector_scheduler is None or self._mixed_owner is not None:
            raise ValueError("Mixed D ingress needs one native Mooncake scheduler")
        self._mixed_owner = scheduler

    def get_control_handler(self, namespace):
        owner = self._mixed_owner
        if (
            namespace == NAMESPACE
            and owner is not None
            and owner.mixed_relay is not None
        ):
            return owner.mixed_relay_operation
        return super().get_control_handler(namespace)

    def may_load_async(self, request):
        if self._mixed_owner is not None and self._mixed_owner.owns_ingress(request):
            return True
        return super().may_load_async(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        owner = self._mixed_owner
        if owner is not None and owner.owns_ingress(request):
            if num_computed_tokens:
                raise ValueError(
                    "Mixed D ingress requires an uncached native allocation"
                )
            return owner.mixed_ingress.tokens, True
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        owner = self._mixed_owner
        if owner is not None and owner.owns_ingress(request):
            owner.record_ingress_allocation(blocks, num_external_tokens)
            return
        super().update_state_after_alloc(request, blocks, num_external_tokens)


class GlmDpDecodeIngressScheduler(GlmResidentDpTerminalFrameScheduler):
    """Keep a DP replica's native pages parked until its own framed Mooncake receive settles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parallel = self.vllm_config.parallel_config
        transfer = self.vllm_config.kv_transfer_config
        profile = self.vllm_config.additional_config.get(INGRESS_PARAM)
        if (
            type(profile) is not dict
            or set(profile) - {"relay_file", "terminal_return"}
            != {"decode_engine_id", "decode_boot_id", "decode_dp_owner"}
            or any(
                type(profile[key]) is not str or not profile[key]
                for key in (
                    "decode_engine_id",
                    "decode_boot_id",
                )
            )
            or type(profile.get("terminal_return", False)) is not bool
            or type(profile["decode_dp_owner"]) is not int
            or not 0 <= profile["decode_dp_owner"] < 4
            or (
                parallel.tensor_parallel_size,
                parallel.data_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
            )
            != (1, 4, 1, 1, 1)
            or not parallel.enable_expert_parallel
            or self.vllm_config.num_speculative_tokens != 3
            or self.cache_config.enable_prefix_caching
            or self.scheduler_config.async_scheduling is not False
            or self.recompute_kv_load_failures
            or transfer is None
            or transfer.engine_id
            != f"{profile['decode_engine_id']}_dp{parallel.data_parallel_index}"
            or transfer.kv_role not in ("kv_consumer", "kv_both")
            or (
                profile.get("terminal_return", False)
                and (transfer.kv_role != "kv_both" or "relay_file" not in profile)
            )
            or type(self.connector) is not GlmDpDecodeIngressMooncakeConnector
        ):
            raise ValueError(
                "Mixed D ingress requires its exact resident DP4/EP4 MTP3 profile"
            )
        self._selected_owner = profile["decode_dp_owner"]
        self._decode_boot_id = profile["decode_boot_id"]
        self._owner_thread = get_ident()
        self._mixed_rpc = None
        self.mixed_relay: GlmMixedForwardControl | None = None
        self._mixed_offers: dict[str, int] = {}
        self.mixed_ingress: _Pending | None = None
        self._mixed_failed_receive_id: str | None = None
        self._terminal_control = None
        if self._selected_owner == parallel.data_parallel_index:
            self.connector.bind_mixed_owner(self)
            if "relay_file" in profile:
                self.bind_mixed_relay(
                    GlmMixedForwardControl.from_file(profile["relay_file"])
                )
            if profile.get("terminal_return") is True:
                if self.vllm_config.additional_config.get(FRAME_PROFILE) != {
                    "owner": self._selected_owner,
                    "boot_id": self._decode_boot_id,
                }:
                    raise ValueError(
                        "Resident D capture profile changed the native selected owner"
                    )
                self._terminal_control = ReverseTerminalControl(
                    self, self.mixed_relay, self._mixed_worker
                )

    def _require_owner(self) -> None:
        if (
            self._owner_thread != get_ident()
            or self._selected_owner
            != self.vllm_config.parallel_config.data_parallel_index
        ):
            raise ValueError("Mixed D ingress control is on a foreign replica")

    def bind_mixed_relay(self, relay: GlmMixedForwardControl) -> None:
        self._require_owner()
        if (
            type(relay) is not GlmMixedForwardControl
            or self.mixed_relay is not None
            or relay.identity[2:]
            != (
                self.vllm_config.kv_transfer_config.engine_id,
                self._decode_boot_id,
                self._selected_owner,
            )
        ):
            raise ValueError("Mixed D relay startup belongs to another boot or owner")
        self.mixed_relay = relay

    def mixed_relay_operation(self, operation, envelope):
        self._require_owner()
        relay = self.mixed_relay
        if operation.startswith("terminal-"):
            if self._terminal_control is None:
                raise ValueError("Mixed D native terminal control is disabled")
            return self._terminal_control.handle(operation, envelope)
        offer, ready, destination = relay.open(operation, envelope)
        pending = self.mixed_ingress
        same_offer = pending is not None and (
            pending.scope,
            pending.ready,
            pending.external_request_id,
            pending.prompt_sha256,
        ) == (offer.scope, ready, offer.external_request_id, offer.prompt_sha256)
        key = ready.attempt.lease_sha256
        if operation in {"arm", "reserve"}:
            now = monotonic_ns()
            for retired, expiry in tuple(self._mixed_offers.items()):
                if expiry <= now:
                    del self._mixed_offers[retired]
            if key in self._mixed_offers and not same_offer:
                raise ValueError("Mixed D relay rejected a retired P READY lease")
            if key not in self._mixed_offers and len(self._mixed_offers) >= 128:
                raise BufferError("Mixed D relay completed lease table is full")
            nonce = self.arm_mixed_ingress(
                offer.scope, ready, offer.external_request_id, offer.prompt_sha256
            )
            self._mixed_offers[key] = offer.scope.transfer.deadline_monotonic_ns
            return {"nonce": nonce, "decode_dp_owner": self._selected_owner}
        if not same_offer:
            raise ValueError("Mixed D relay no longer owns this P READY lease")
        reservation = pending.reservation
        if operation == "reservation":
            return {
                "reservation_sha256": (
                    None if reservation is None else reservation.destination_sha256
                )
            }
        if operation == "cancel":
            if pending.request is None:
                self.mixed_ingress = None
            else:
                self.finish_requests(
                    pending.request.request_id, RequestStatus.FINISHED_ABORTED
                )
            return {"cancelled": True, "awaiting_fence": pending.submitted}
        if reservation is None or reservation.destination_sha256 != destination:
            raise ValueError("Mixed D relay cannot start a foreign reservation")
        self.submit_mixed_ingress(
            reservation,
            relay.routes,
            relay.bootstrap_address,
            relay.timeout,
        )
        return {"submitted": True}

    def get_owner_worker_control_registration(self):
        if self._selected_owner != self.vllm_config.parallel_config.data_parallel_index:
            return None
        parent = super().get_owner_worker_control_registration()

        def bind(rpc):
            self._require_owner()
            if self._mixed_rpc is not None:
                raise ValueError("Mixed D ingress worker is already bound")
            if parent is not None:
                parent[1](rpc)
            self._mixed_rpc = rpc

        terminal = () if parent is None else (*parent[0], *TERMINAL_WORKER_METHODS)
        return (_START_METHOD, _POLL_METHOD, *terminal), bind

    def _mixed_worker(self, name, *args):
        replies = self._mixed_rpc(name, timeout=5, args=args)
        if type(replies) is not list or len(replies) != 1:
            raise ValueError("Mixed D terminal requires one appointed native worker")
        return replies[0]

    def arm_mixed_ingress(
        self,
        scope: GlmDcpPrefillDpDecodeScope,
        ready: GlmDcpPrefillReady,
        external_request_id: str,
        prompt_sha256: str,
    ) -> str:
        """EngineCore-owner control for one authenticated P offer and native D request."""
        self._require_owner()
        if (
            type(scope) is not GlmDcpPrefillDpDecodeScope
            or type(ready) is not GlmDcpPrefillReady
            or type(external_request_id) is not str
            or not external_request_id
            or type(prompt_sha256) is not str
            or len(prompt_sha256) != 64
            or any(char not in "0123456789abcdef" for char in prompt_sha256)
            or (scope.decode_engine_id, scope.decode_boot_id, scope.decode_dp_owner)
            != (
                self.vllm_config.kv_transfer_config.engine_id,
                self._decode_boot_id,
                self._selected_owner,
            )
            or not 0 < scope.layout.target_valid_tokens
            or monotonic_ns() >= scope.transfer.deadline_monotonic_ns
        ):
            raise ValueError("Mixed D ingress has an invalid or foreign offer")
        ready.verify(scope)
        previous = self.mixed_ingress
        if (
            previous is not None
            and previous.request is None
            and (monotonic_ns() >= previous.scope.transfer.deadline_monotonic_ns)
        ):
            self.mixed_ingress = previous = None
        if previous is not None:
            if (
                previous.scope,
                previous.ready,
                previous.external_request_id,
                previous.prompt_sha256,
            ) != (
                scope,
                ready,
                external_request_id,
                prompt_sha256,
            ):
                raise ValueError("Mixed D ingress already owns another offer")
            return previous.nonce
        self.mixed_ingress = _Pending(
            scope, ready, external_request_id, prompt_sha256, token_hex(32)
        )
        return self.mixed_ingress.nonce

    def owns_ingress(self, request: Request) -> bool:
        state = self.mixed_ingress
        return state is not None and state.request is request

    def add_request(self, request):
        params = request.kv_transfer_params or {}
        if INGRESS_PARAM not in params:
            return super().add_request(request)
        self._require_owner()
        state = self.mixed_ingress
        if (
            state is None
            or state.request is not None
            or params.keys() != {INGRESS_PARAM}
            or params[INGRESS_PARAM] != state.nonce
            or not _matches_native_request(
                request.request_id, state.external_request_id
            )
            or len(request.prompt_token_ids or ()) != state.tokens + 1
            or digest_tokens(list(request.prompt_token_ids)) != state.prompt_sha256
            or request.num_computed_tokens
            or monotonic_ns() >= state.scope.transfer.deadline_monotonic_ns
        ):
            raise ValueError(
                "Mixed D ingress requires its armed native request identity"
            )
        state.request = request
        try:
            return super().add_request(request)
        except BaseException:
            if self.requests.get(request.request_id) is not request:
                self.mixed_ingress = None
            raise

    def _private_blocks(self, blocks) -> tuple[tuple[int, ...], ...]:
        cache = self.kv_cache_manager.kv_cache_config
        groups = []
        if cache.host_group_ids or len(blocks.blocks) != len(cache.kv_cache_groups):
            raise ValueError(
                "Mixed D ingress needs a complete device-only native allocation"
            )
        for group, pages in zip(cache.kv_cache_groups, blocks.blocks, strict=True):
            live = tuple(page for page in pages if not page.is_null)
            if (
                not group.enable_kv_transfer
                or not live
                or any(page.ref_cnt != 1 for page in live)
                or len({page.block_id for page in live}) != len(live)
            ):
                raise ValueError(
                    "Mixed D ingress needs privately held native transfer pages"
                )
            groups.append(tuple(page.block_id for page in pages))
        return tuple(groups)

    def record_ingress_allocation(self, blocks, external_tokens) -> None:
        self._require_owner()
        state = self.mixed_ingress
        if (
            state is None
            or external_tokens != state.tokens
            or state.reservation is not None
        ):
            raise ValueError("Mixed D native allocation changed its imported frontier")
        observed = self._private_blocks(blocks)
        if state.observed_blocks is not None and observed != state.observed_blocks:
            raise ValueError("Mixed D native allocation replaced its live pages")
        state.observed_blocks = observed

    def schedule(self, *args, **kwargs):
        if self._terminal_control is not None:
            self._terminal_control.advance()
        self._advance_mixed_ingress()
        plan = super().schedule(*args, **kwargs)
        state = self.mixed_ingress
        if state is not None and state.request is not None and state.observed_blocks:
            request = state.request
            if (
                state.reservation is None
                and request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                if (
                    request.request_id in plan.num_scheduled_tokens
                    or self.requests.get(request.request_id) is not request
                    or state.observed_blocks != self._live_blocks(request)
                ):
                    raise ValueError(
                        "Mixed D planner did not preserve its waiting reservation"
                    )
                state.reservation = GlmDcpPrefillDpDecodeReservation(
                    state.scope,
                    state.ready,
                    request.request_id,
                    state.observed_blocks,
                    state.prompt_sha256,
                    state.nonce,
                )
        return plan

    def _live_blocks(self, request):
        return self._private_blocks(
            self.kv_cache_manager.get_blocks(request.request_id)
        )

    def mixed_ingress_reservation(self) -> GlmDcpPrefillDpDecodeReservation | None:
        self._require_owner()
        active = self.mixed_ingress
        return None if active is None else active.reservation

    def submit_mixed_ingress(
        self,
        reservation: GlmDcpPrefillDpDecodeReservation,
        controls: tuple[GlmWindowControlScope, ...],
        bootstrap_address: str,
        timeout: float,
    ) -> None:
        """Hold the native pages before the owner receives any writable Mooncake windows."""
        self._require_owner()
        state = self.mixed_ingress
        if (
            self._mixed_rpc is None
            or state is None
            or state.reservation != reservation
            or state.request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
            or reservation.block_ids != self._live_blocks(state.request)
            or monotonic_ns() >= state.scope.transfer.deadline_monotonic_ns
        ):
            raise ValueError("Mixed D submission does not own its live reservation")
        reservation.verify_routes(controls, bootstrap_address, timeout)
        if state.submitted:
            raise ValueError("Mixed D reservation already submitted")
        # An ambiguous RPC result may still mean the worker can write this
        # allocation. Retain its pages until the native worker proves settlement.
        state.submitted = True
        self._mixed_rpc(
            _START_METHOD,
            timeout=5,
            args=(reservation, controls, bootstrap_address, timeout),
        )

    def _advance_mixed_ingress(self) -> None:
        state = self.mixed_ingress
        if state is None:
            return
        if not state.submitted:
            if monotonic_ns() >= state.scope.transfer.deadline_monotonic_ns:
                if state.request is not None and not state.request.is_finished():
                    self.finish_requests(
                        state.request.request_id, RequestStatus.FINISHED_ABORTED
                    )
                self.mixed_ingress = None
            return
        self._require_owner()
        results = self._mixed_rpc(_POLL_METHOD, timeout=5, args=(state.reservation,))
        if len(results) != 1:
            raise ValueError(
                "Mixed D settlement needs its single selected native worker"
            )
        receipt = results[0]
        if receipt is None:
            return
        if (
            type(receipt) is not GlmDcpPrefillSettlement
            or receipt.destination_sha256 != state.reservation.destination_sha256
            or receipt.source_lease_sha256 != state.ready.attempt.lease_sha256
            or receipt.decode_dp_owner != self._selected_owner
            or receipt.decode_boot_id != self._decode_boot_id
            or state.reservation.block_ids != self._live_blocks(state.request)
        ):
            raise ValueError("Mixed D settlement does not match its live reservation")
        request = state.request
        if not request.is_finished() and (
            receipt.aborted
            or monotonic_ns() >= state.scope.transfer.deadline_monotonic_ns
        ):
            # The worker proved all four receiving fences. Route the failure
            # through vLLM's normal output path so the API also sees ERROR.
            assert self._mixed_failed_receive_id is None
            self._mixed_failed_receive_id = request.request_id
            self.mixed_ingress = None
            return
        if self._terminal_control is not None and not request.is_finished():
            self._terminal_control.attach(request, state.reservation)
        self.mixed_ingress = None
        super()._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={request.request_id})
        )

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        state = self.mixed_ingress
        if (
            state is not None
            and state.request is not None
            and state.request.is_finished()
        ):
            request_id = state.request.request_id
            if not state.submitted and request_id in self._aborted_kv_loads:
                self.mixed_ingress = None
                super()._update_from_kv_xfer_finished(
                    KVConnectorOutput(finished_recving={request_id})
                )
        return finished

    def _update_from_kv_xfer_finished(self, output):
        state = self.mixed_ingress
        if state is not None and state.request is not None:
            protected = {state.request.request_id}
            output = replace(
                output,
                finished_recving=set(output.finished_recving or ()) - protected,
                finished_sending=set(output.finished_sending or ()) - protected,
                failed_recving=set(output.failed_recving or ()) - protected,
            )
        return super()._update_from_kv_xfer_finished(output)

    def update_from_output(self, scheduler_output, model_runner_output):
        state = self.mixed_ingress
        selected = model_runner_output.kv_connector_output
        if (
            state is not None
            and state.observed_blocks is not None
            and selected is not None
            and selected.invalid_block_ids
            and any(
                selected.invalid_block_ids.intersection(group)
                for group in state.observed_blocks
            )
        ):
            raise ValueError(
                "Mixed D ingress needs request-scoped transfer failure evidence"
            )
        failed = self._mixed_failed_receive_id
        if failed is not None:
            transfer = selected if selected is not None else KVConnectorOutput()
            transfer = replace(
                transfer,
                failed_recving=set(transfer.failed_recving or ()) | {failed},
                finished_recving=set(transfer.finished_recving or ()) | {failed},
            )
            # The executor may return its shared empty output on this step.
            model_runner_output = replace(
                model_runner_output, kv_connector_output=transfer
            )
            self._mixed_failed_receive_id = None
        return super().update_from_output(scheduler_output, model_runner_output)

    def _free_blocks(self, request):
        if self.owns_ingress(request):
            if self.mixed_ingress.submitted:
                raise ValueError(
                    "Mixed D cannot release native pages before worker settlement"
                )
            self.mixed_ingress = None
        return super()._free_blocks(request)
