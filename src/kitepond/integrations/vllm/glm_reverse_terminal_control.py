# SPDX-License-Identifier: Apache-2.0
"""Boot-scoped native reverse terminal control on one appointed D EngineCore."""

from dataclasses import asdict, replace
from hmac import compare_digest
from time import monotonic_ns

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.window import manifest_digest
from vllm.v1.core.sched.interface import SynchronousStepRPC

from .checkpoint import CheckpointReadReceipt
from .glm_mixed_forward_control import GlmMixedForwardControl, _mac
from .glm_resident_dp_terminal_writers import (
    ResidentDpTerminalOwner,
    ResidentDpTerminalRead,
    ResidentDpTerminalRetirement,
)
from .glm_tp_return_wire import release_body, seal_origin
from .terminal_checkpoint import TerminalReadPermit, TerminalTransferIdentity

P_BASE = frozenset({"ready", "cancel"})
D_BASE = frozenset({"reserve", "arm", "reservation", "start", "cancel"})
D_TERMINAL_OPERATIONS = frozenset(
    {
        "terminal-offer",
        "terminal-open",
        "terminal-status",
        "terminal-publish",
        "terminal-cancel",
        "terminal-release",
    }
)
P_TERMINAL_OPERATIONS = frozenset(
    {
        "terminal-arm",
        "terminal-prepare",
        "terminal-start",
        "terminal-publish",
        "terminal-ledger",
        "terminal-cancel",
    }
)
_BIND = "kitepond_bind_mixed_dp_terminal"
_OPEN = "kitepond_open_mixed_dp_terminal"
_REPORT = "kitepond_report_mixed_dp_terminal"
_STOP = "kitepond_stop_mixed_dp_terminal"
_DROP_UNUSED = "kitepond_discard_unused_mixed_dp_terminal"
_WITHDRAW = "kitepond_withdraw_unopened_mixed_dp_terminal"
TERMINAL_WORKER_METHODS = (_BIND, _OPEN, _REPORT, _STOP, _DROP_UNUSED, _WITHDRAW)


def seal_terminal(relay, operation, body):
    """Use the historical authenticated wire purpose across the new ownership."""
    if (
        operation not in D_TERMINAL_OPERATIONS | P_TERMINAL_OPERATIONS
        or type(body) is not dict
    ):
        raise ValueError("Invalid native reverse terminal control")
    return {
        "body": body,
        "mac": _mac(relay.key, f"mixed-return-{operation}", relay.identity, body),
    }


def open_terminal(relay, operation, envelope):
    if (
        type(envelope) is not dict
        or envelope.keys() != {"body", "mac"}
        or not _digest(envelope["mac"])
        or not compare_digest(
            seal_terminal(relay, operation, envelope["body"])["mac"], envelope["mac"]
        )
    ):
        raise ValueError(
            "Native reverse terminal control differs from its appointed boots"
        )
    return envelope["body"]


class ReverseTerminalControl:
    """Bind the source lease only to the already admitted, committed local frame."""

    def __init__(
        self, scheduler, relay: GlmMixedForwardControl, worker: SynchronousStepRPC
    ):
        if type(relay) is not GlmMixedForwardControl:
            raise TypeError("Resident D requires the native startup relay")
        self.scheduler, self.relay, self._worker = scheduler, relay, worker
        self._capture = None
        self._frame = None
        self._read = None
        self._completed = None
        self._released = None
        _, _, _, boot, owner = relay.identity
        self._custody = ResidentDpTerminalOwner(
            scheduler,
            source_boot_id=boot,
            dp_owner=owner,
            verify_checkpoint=self._verify_terminal_manifest,
        )
        scheduler.bind_resident_frame_capture(
            verify_ingress=self._verified_imported_boundary,
            observe_frame=self._accept_frame,
        )

    def attach(self, request, reservation):
        scope, prior = reservation.scope, reservation.scope.transfer
        identity = TerminalTransferIdentity(
            request.request_id,
            f"{prior.transfer_id}.return",
            prior.epoch,
            scope.decode_engine_id,
            scope.decode_boot_id,
            prior.model_fingerprint,
            prior.config_fingerprint,
            prior.deadline_monotonic_ns,
        )
        if (
            self._frame is not None
            or self._capture is not None
            or self._completed is not None
        ):
            raise ValueError("Resident D still retains the previous native transaction")
        if self._worker(_BIND, reservation) is not True:
            raise ValueError("Resident D did not bind its admitted source")
        self._capture = (
            identity,
            scope.layout.target_valid_tokens,
            reservation.destination_sha256,
        )
        try:
            self.scheduler.arm_resident_frame(request, identity)
        except BaseException:
            if self._worker("kitepond_drop_resident_dp_frame", identity) is True:
                self._capture = None
            raise

    def _verified_imported_boundary(self, identity):
        if self._capture is None or self._capture[0] != identity:
            raise ValueError("Resident D terminal has no verified source reservation")
        return self._capture[1]

    def _accept_frame(self, frame):
        capture, offer = self._capture, frame.material_offer
        if (
            capture is None
            or self._frame is not None
            or offer is None
            or capture
            != (frame.lease.identity, frame.imported, offer.forward_destination_sha256)
        ):
            raise ValueError(
                "Resident D terminal differs from the verified native source"
            )
        self._frame = frame
        self._capture = None

    def _verify_terminal_manifest(self, lease, proof):
        frame = self._frame
        if (
            frame is None
            or frame.lease is not lease
            or proof is None
            or proof
            not in (frame.material_offer.full_sha256, frame.material_offer.delta_sha256)
        ):
            raise ValueError("Resident D source has no matching native manifest")
        return proof

    def _offer(self):
        frame = self._frame
        if frame is None:
            return None
        return {
            "lease": asdict(frame.lease),
            "full_sha256": frame.material_offer.full_sha256,
            "delta_sha256": frame.material_offer.delta_sha256,
            "prefix_4096_sha256": manifest_digest(frame.visible[:4096]),
        }

    def _open(self, body):
        if self._read is not None:
            raise ValueError("Resident D source already has a native read permit")
        frame = self._frame
        local = body["local_tokens"]
        if (
            type(local) is not int
            or local not in (0, 4096)
            or local >= frame.lease.requested_common_tokens
        ):
            raise ValueError("Resident D source changed the exact local prefix")
        expected = manifest_digest(frame.visible[:local])
        if body["prefix_sha256"] != expected:
            raise ValueError("Resident D source changed the exact local prefix")
        offer = frame.material_offer
        digest = offer.full_sha256 if not local else offer.delta_sha256
        example = ResidentDpTerminalRead(
            TerminalReadPermit(frame.lease.sha256, digest),
            tuple(body["destinations"]),
        )
        permit = self._custody.owner.begin_reads(frame.lease, digest)
        self._read = replace(example, permit=permit)
        # A failed/timed-out worker RPC may have exposed native windows.
        # The Core records its permit before remote control is submitted.
        attempts = self._worker(_OPEN, frame.lease, self._read, local, expected)
        if type(attempts) is not tuple or len(attempts) != 4:
            raise ValueError("Resident D source has incomplete native rank attempts")
        return {
            "read": {
                **asdict(self._read),
                "local_tokens": local,
                "local_prefix_sha256": expected,
            },
            "attempts": [asdict(attempt) for attempt in attempts],
        }

    def _finish(self, receipt, origin=None):
        self._completed = (self._frame.lease.sha256, receipt, origin)
        self._frame = self._read = None

    def _poll(self):
        if self._read is None:
            return None
        result = self._worker(_REPORT, self._read)
        if result is None:
            return None
        if type(result) is not ResidentDpTerminalRetirement:
            raise ValueError("Resident D cannot publish an incomplete native fence")
        body = release_body(
            self._frame.lease,
            self._read,
            result.attempts,
            tuple(item.outcome for item in result.dispositions),
        )
        origin = seal_origin(self.relay, "release", body)
        self._custody.settle(
            self._frame.lease,
            read=self._read,
            attempts=result.attempts,
            worker_retirement=result,
        )
        receipt = CheckpointReadReceipt(**body["receipt"])
        self._finish(receipt, origin)
        return receipt

    def _cancel(self):
        lease = self._frame.lease
        if self._read is None:
            if self._worker(_DROP_UNUSED, lease) is not True:
                raise ValueError("Resident D still retains unproved producer work")
            self._custody.owner.cancel(lease)
            self._finish(None)
            return {"cancelled": True, "awaiting_fence": False}
        if self._worker(_STOP, self._read) is True:
            self._custody.owner.cancel(lease)
            return {"cancelled": True, "awaiting_fence": True}
        opened = self._read
        proof = self._worker(_WITHDRAW, lease, opened)
        self._custody.settle_unopened(lease, read=opened, worker_proof=proof)
        self._finish(CheckpointReadReceipt(opened.permit.sha256, 0, "abort_settled", 0))
        return {"cancelled": True, "awaiting_fence": False}

    def advance(self):
        if self._frame is None:
            if self._capture is not None:
                identity = self._capture[0]
                current = self.scheduler.requests.get(identity.request_id)
                if (
                    current is None
                    or current.is_finished()
                    or identity.deadline_monotonic_ns <= monotonic_ns()
                ):
                    retired = self.scheduler.drop_resident_frame(identity)
                    if (
                        retired
                        or self._worker("kitepond_drop_resident_dp_frame", identity)
                        is True
                    ):
                        self._capture = None
            return
        self._poll()
        if (
            self._frame is not None
            and self._frame.lease.identity.deadline_monotonic_ns <= monotonic_ns()
        ):
            self._cancel()

    @staticmethod
    def _published_result(final):
        _, receipt, origin = final
        result = {"receipt": None if receipt is None else asdict(receipt)}
        if origin is not None:
            result["release_proof"] = origin
        return result

    def handle(self, operation, envelope):
        if operation not in D_TERMINAL_OPERATIONS:
            raise ValueError("Resident D control cannot serve a different role")
        body = open_terminal(self.relay, operation, envelope)
        if operation == "terminal-offer" and not body:
            source = self._offer()
            if source is None:
                return {"source": None}
            return {
                "source": source,
                "source_proof": seal_origin(self.relay, "source", source),
            }
        fields = {"lease_sha256", "local_tokens", "prefix_sha256", "destinations"}
        if body.keys() != (
            fields if operation == "terminal-open" else {"lease_sha256"}
        ) or not _digest(body["lease_sha256"]):
            raise ValueError("Resident D reverse operation has invalid exact fields")
        key = body["lease_sha256"]
        final = self._completed
        if operation == "terminal-release":
            if self._released == key:
                return {"released": True}
            if final is None or final[0] != key:
                raise ValueError(
                    "Resident D release needs its original native final state"
                )
            self._completed, self._released = None, key
            return {"released": True}
        if (
            operation in ("terminal-status", "terminal-publish")
            and final is not None
            and final[0] == key
        ):
            return self._published_result(final)
        if self._frame is None or self._frame.lease.sha256 != key:
            raise ValueError("Resident D request changed its native active lease")
        if operation == "terminal-open":
            return self._open(body)
        if operation == "terminal-cancel":
            return self._cancel()
        if operation in ("terminal-status", "terminal-publish"):
            receipt = self._poll()
            return (
                {"receipt": None}
                if receipt is None
                else self._published_result(self._completed)
            )
        raise ValueError("Resident D named terminal operation is unavailable")
