# SPDX-License-Identifier: Apache-2.0
"""Private warm ingress using the native GLM deployment signing and source owners."""

from dataclasses import asdict, dataclass

from kitepond.models.glm5next.frontier import digest as digest_tokens
from vllm.v1.request import Request, RequestStatus
from vllm.v1.token_buffer import TokenBuffer

from .glm_cold_prefill_admission import ColdPrefillControl, ColdPrefillPrompt
from .glm_mixed_prefill_transport import MixedPrefillCompletion
from .glm_mixed_return_state import MixedPrefillNeverOpened, MixedPrefillReservation
from .glm_private_mixed_prefill import GlmPrivateMixedPrefillScheduler
from .glm_terminal_manifest import GlmTerminalCheckpointVerifier
from .glm_terminal_return import GlmTerminalReturn
from .glm_warm_control import GlmWarmControl, TERM_PEER_ENROLL, TERM_PEER_LEASE
from .glm_warm_decode_scheduler import GlmDecodeWarmReturns


@dataclass
class _WarmTransfer:
    transfer: GlmTerminalReturn
    timeout: float
    admitted: bool = False
    aborted: bool = False
    completion: MixedPrefillCompletion | MixedPrefillNeverOpened | None = None


class GlmPrivateMixedWarmIngress:
    """Validate the real parked P request before passing its approved transfer."""

    def __init__(self, scheduler, control, verifier, *, peer=None):
        from .glm_private_terminal_peer import LocalTerminalPeerClient

        if (
            (peer is not None and type(peer) is not LocalTerminalPeerClient)
            or
            type(scheduler) is not GlmPrivateMixedPrefillScheduler
            or type(control) is not ColdPrefillControl
            or type(verifier) is not GlmTerminalCheckpointVerifier
        ):
            raise ValueError("Mixed P warm ingress needs the private native owners")
        role = scheduler._private_role
        if (
            not role.is_owner
            or control.p_boot_id != role.p_boot_id
            or control.d_identity != (role.d_engine_id, role.d_boot_id)
        ):
            raise ValueError("Mixed P warm ingress is scoped to its current native owner")
        self._scheduler, self._control, self._verifier = scheduler, control, verifier
        self.messages = GlmWarmControl(control, mixed_owner=(role.worker_engine_id, role.dp_rank))
        self._peer = peer
        self._transfers: dict[str, _WarmTransfer] = {}

    def handle(self, operation, payload):
        """Use the same scoped Core owner for destination, transfer, and retirement."""
        self._scheduler._private_early._require_owner()
        if type(payload) is not dict:
            raise ValueError("Invalid private mixed P control payload")
        if (
            operation == "warm_destination" and payload.keys() == {"request_id"}
            and type(payload["request_id"]) is str and payload["request_id"]
        ):
            return self._destination(payload["request_id"])
        if self._peer is None:
            raise ValueError("Private mixed P only exposes native warm destination lookup")
        if operation == "warm_submit" and payload.keys() == {"transfer", "timeout"}:
            transfer = self.messages.open("mixed_transfer", payload["transfer"])
            return self._submit(transfer, payload["timeout"])
        if operation not in {"warm_poll", "warm_cancel", "warm_release"} or payload.keys() != {"transfer"}:
            raise ValueError("Unsupported private mixed P warm control operation")
        transfer = self.messages.open("mixed_transfer", payload["transfer"], allow_expired=True)
        request_id = transfer.destination.request_id
        saved = self._transfers.get(request_id)
        if saved is None or saved.transfer != transfer:
            raise ValueError("Private mixed P control differs from the admitted native transfer")
        if operation == "warm_cancel":
            if saved.completion is None:
                self._scheduler.cancel_private_mixed_transfer(request_id)
            return self._status(saved)
        if operation == "warm_poll":
            return self._status(saved)
        if saved.completion is None or request_id in self._scheduler.requests:
            raise ValueError("Private mixed P still retains the native request or writer")
        del self._transfers[request_id]
        return {"released": True}

    def _destination(self, request_id):
        request = self._scheduler.requests.get(request_id)
        destination = (
            self._scheduler.private_mixed_prefill_reservation(request_id)
            if request is not None and request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            else None
        )
        return {
            "destination": None if destination is None else self.messages.seal(
                "mixed_destination", destination,
            ),
        }

    def _submit(self, transfer, timeout):
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("Private mixed P timeout must be bounded")
        destination = transfer.destination
        request_id = destination.request_id
        previous = self._transfers.get(request_id)
        if previous is not None:
            if previous.transfer != transfer or previous.timeout != timeout or not previous.admitted:
                raise ValueError("Private mixed P already holds a different or unconfirmed transfer")
            return {"submitted": True}
        if len(self._transfers) >= self._scheduler.scheduler_config.max_num_seqs:
            raise BufferError("Private mixed P has no room for another transfer receipt")
        self._peer.require_open_lease(
            transfer.lease, transfer.permit, destination_sha256=destination.sha256,
        )
        pending = _WarmTransfer(transfer, timeout)
        self._transfers[request_id] = pending
        try:
            # The native scheduler matches the originally signed source and offer
            # against this live parked request before it arms the worker.
            self._scheduler.stage_private_mixed_prefill(
                destination, transfer.lease, transfer.permit, transfer.manifest,
                self._verifier, timeout,
            )
        except Exception:
            if not self._scheduler.private_mixed_arm_unconfirmed(request_id):
                del self._transfers[request_id]
            raise
        pending.admitted = True
        return {"submitted": True}

    def observe_abort(self, request_id):
        self._scheduler._private_early._require_owner()
        saved = self._transfers.get(request_id)
        if saved is not None:
            saved.aborted = True

    def observe_completion(self, proof):
        self._scheduler._private_early._require_owner()
        saved = self._transfers.get(proof.request_id)
        if saved is None:
            return
        if (
            (proof.reservation_sha256, proof.permit_sha256)
            != (saved.transfer.destination.sha256, saved.transfer.permit.sha256)
            or saved.completion is not None and saved.completion != proof
        ):
            raise ValueError("Private mixed P completion changed the admitted transfer")
        saved.completion = proof

    def _status(self, saved):
        proof = saved.completion
        if type(proof) is MixedPrefillNeverOpened:
            return {"status": "unopened", "unopened": self.messages.seal("mixed_unopened", proof)}
        if type(proof) is MixedPrefillCompletion:
            return {
                "status": "ready" if proof.ready and not saved.aborted else "aborted",
                "ranks": [asdict(rank) for rank in proof.ranks],
            }
        return {"status": "pending" if saved.admitted else "arm_unconfirmed"}

    def stage(self, request_id, source_wire, offer_wire, transfer_wire, timeout):
        transfer = self.messages.open("mixed_transfer", transfer_wire)
        source = self.messages.open("source", source_wire)
        destination = transfer.destination
        request = self._scheduler.requests.get(request_id)
        if (
            type(request) is not Request or request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
            or destination.request_id != request_id
            or (source.lease, source.manifest) != (transfer.lease, transfer.manifest)
        ):
            raise ValueError("Mixed P warm ingress changed the actual native request source")
        boundary = transfer.lease.requested_common_tokens
        if (
            type(request.prompt_token_ids) not in (list, TokenBuffer)
            or request.prompt_embeds is not None or request.prompt_is_token_ids is not None
            or request.resumable or type(request.kv_transfer_params) is not dict
            or len(request.prompt_token_ids) != request.num_prompt_tokens
        ):
            raise ValueError("Mixed P warm ingress needs one native raw-token request")
        tokens = list(request.prompt_token_ids)
        prompt = None
        if getattr(self._scheduler, "_private_producer", False):
            prompt = self._scheduler.connector.admitted_producer_prompt(request)
        if prompt is None:
            prompt = ColdPrefillPrompt.from_tokens(
                request_id, request.kv_transfer_params.get("transfer_id"),
                transfer.lease.identity.epoch + 1, tokens,
            )
        offer = self._control.open_offer(offer_wire, prompt)
        if (
            offer.attempt != destination.forward_attempt
            or not 0 < boundary < prompt.tokens - 1
            or digest_tokens(tokens[:boundary]) != transfer.lease.prefix_sha256
            or tokens[boundary] != transfer.lease.next_token_id
        ):
            raise ValueError("Mixed P warm ingress changed the native continuation frontier")
        return self._scheduler.stage_private_mixed_prefill(
            destination, transfer.lease, transfer.permit, transfer.manifest, self._verifier, timeout,
        )

    def cancel_unopened(self, request_id):
        proof = self._scheduler.cancel_private_mixed_unopened(request_id)
        return None if not proof else self.messages.seal("mixed_unopened", proof)


class GlmPrivateMixedWarmDecodeControl:
    """Reuse the registered D owner, existing warm namespace and actual host grant."""

    worker_methods = ("kitepond_withdraw_unopened_terminal_return",)

    def bind_terminal_settlement(self) -> None:
        """Enroll as the D lease verifier before opening any native source hops."""
        self._scheduler.bind_terminal_transport_settlement(self.loop.settlements.verify)

    def __init__(self, scheduler, rpc, control, *, p_engine_id, p_dp_owner):
        if (
            type(control) is not ColdPrefillControl
            or getattr(scheduler, "_cold_decode_authority", None) is None
            or getattr(scheduler, "_cold_decode_offered", None) is None
        ):
            raise ValueError("Mixed D warm control needs its live native host authority")
        self._scheduler = scheduler
        self._owner = (p_engine_id, p_dp_owner)
        self._boot = control.p_boot_id
        self.messages = GlmWarmControl(control, mixed_owner=self._owner)
        self.loop = GlmDecodeWarmReturns(scheduler, rpc, self.require_destination)

        from .glm_private_terminal_peer import LocalTerminalPeerIssuer, configured_port

        self._terminal_peer = None
        if configured_port(scheduler.vllm_config) is not None:
            self._terminal_peer = LocalTerminalPeerIssuer(
                scheduler._terminal_startup, self.messages, p_engine_id, p_dp_owner,
                require_destination=self.loop.require_peer_destination,
            )

    def require_destination(self, destination):
        if type(destination) is not MixedPrefillReservation or (
            destination.engine_id, destination.owner, destination.boot_id
        ) != (*self._owner, self._boot):
            raise ValueError("Mixed D warm target does not match the appointed P owner")
        offer = self._scheduler._cold_decode_offered.get(destination.request_id)
        if (
            offer is None or offer.attempt != destination.forward_attempt
            or not self._scheduler._cold_decode_authority.retains(offer.grant)
        ):
            raise ValueError("Mixed D warm target has no live forward host offer")

    def handle(self, operation, payload):
        if operation in {TERM_PEER_ENROLL, TERM_PEER_LEASE}:
            if self._terminal_peer is None:
                raise ValueError("Private mixed D terminal peer is not enabled")
            return self._terminal_peer.handle(operation, payload)
        if operation == "warm_prepare" and payload.keys() == {"source", "destination"}:
            source = self.messages.open("source", payload["source"])
            destination = self.messages.open("mixed_destination", payload["destination"])
            return {"transfer": self.messages.seal("mixed_transfer", self.loop.prepare(source, destination))}
        if operation == "warm_cancel" and payload.keys() == {"transfer", "unopened"}:
            transfer = self.messages.open("mixed_transfer", payload["transfer"], allow_expired=True)
            proof = self.messages.open("mixed_unopened", payload["unopened"])
            return asdict(self.loop.withdraw_unopened(transfer, proof))
        if operation in {"warm_poll", "warm_release"} and payload.keys() == {"transfer"}:
            transfer = self.messages.open("mixed_transfer", payload["transfer"], allow_expired=True)
            if operation == "warm_poll":
                return asdict(self.loop.poll(transfer))
            self.loop.retire(transfer)
            return {"released": True}
        raise ValueError("Unsupported private mixed warm control operation")
