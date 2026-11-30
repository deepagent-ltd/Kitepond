# SPDX-License-Identifier: Apache-2.0
"""Boot-scoped control for resident TP prefill to one native DP decode owner."""

import os
import stat
from dataclasses import asdict, dataclass, field
from hmac import compare_digest, digest
from json import dumps, loads
from time import monotonic_ns

from kitepond.core.readiness import ReadyAttempt, ReadyReceipt, _digest
from kitepond.integrations.mooncake.named_control import GlmWindowControlScope
from kitepond.models.glm5next.layout import Glm5NextPDLayout

from .glm_dcp_prefill_dp_decode import GlmDcpPrefillDpDecodeScope, GlmDcpPrefillReady
from .terminal_checkpoint import TerminalTransferIdentity

NAMESPACE = "kitepond.glm-tp-prefill-dp-decode.v1"
PREFILL_NAMESPACE = "kitepond.glm-tp-prefill-admission.v1"
TP_PREFILL_PARAM = "kitepond_glm_resident_tp_prefill"
_OPERATIONS = frozenset({"arm", "reserve", "reservation", "start", "cancel"})
_RANKS = (0, 1, 2, 3)
_MAX_PACKET_BYTES = 16_384


def _mac(key: bytes, purpose: str, identity: tuple, body: dict) -> str:
    packet = dumps(
        (NAMESPACE, purpose, identity, body),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    if len(packet) > _MAX_PACKET_BYTES:
        raise ValueError("Mixed GLM control packet exceeds its bound")
    return digest(key, packet, "sha256").hex()


def _rank_identity(route, scope):
    transfer = scope.transfer
    if (
        type(route) is not GlmWindowControlScope
        or route.reverse
        or not route.forward_abort
        or (route.source_boot_id, route.decode_boot_id, route.decode_dp_owner)
        != (transfer.source_boot_id, scope.decode_boot_id, scope.decode_dp_owner)
    ):
        raise ValueError("Mixed GLM rank attestation has a foreign boot or owner")
    return (
        transfer.source_engine_id,
        route.source_boot_id,
        scope.decode_engine_id,
        (
            route.decode_boot_id,
            route.decode_dp_owner,
            route.rank,
        ),
    )


@dataclass(frozen=True)
class GlmResidentRankReady:
    receipt: ReadyReceipt
    manifest_sha256: str
    mac: str

    @staticmethod
    def _body(scope, receipt, manifest_sha256, prompt_sha256):
        if not _digest(manifest_sha256) or not _digest(prompt_sha256):
            raise ValueError("Mixed GLM rank needs exact manifest and prompt digests")
        return {
            "scope": asdict(scope),
            "receipt": asdict(receipt),
            "manifest_sha256": manifest_sha256,
            "prompt_sha256": prompt_sha256,
        }

    @classmethod
    def from_fenced_source(cls, route, scope, receipt, manifest_sha256, prompt_sha256):
        if type(receipt) is not ReadyReceipt or receipt.rank != route.rank:
            raise ValueError("Mixed GLM source may only sign its own native READY")
        signature = _mac(
            route.key,
            "rank-ready",
            _rank_identity(route, scope),
            cls._body(scope, receipt, manifest_sha256, prompt_sha256),
        )
        return cls(receipt, manifest_sha256, signature)

    def verify(self, route, scope, prompt_sha256):
        expected = _mac(
            route.key,
            "rank-ready",
            _rank_identity(route, scope),
            self._body(scope, self.receipt, self.manifest_sha256, prompt_sha256),
        )
        if self.receipt.rank != route.rank or not compare_digest(self.mac, expected):
            raise ValueError("Mixed GLM rank READY is not authenticated")


@dataclass(frozen=True)
class GlmResidentPrefillOffer:
    scope: GlmDcpPrefillDpDecodeScope
    ranks: tuple[GlmResidentRankReady, ...]
    external_request_id: str
    prompt_sha256: str

    def ready(self, routes) -> GlmDcpPrefillReady:
        if tuple(rank.receipt.rank for rank in self.ranks) != _RANKS:
            raise ValueError(
                "Mixed GLM admission requires four ordered native READY proofs"
            )
        if (
            type(self.external_request_id) is not str
            or not 0 < len(self.external_request_id) <= 128
        ):
            raise ValueError("Mixed GLM admission needs the selected native request ID")
        for route, rank in zip(routes, self.ranks, strict=True):
            rank.verify(route, self.scope, self.prompt_sha256)
        receipts = tuple(rank.receipt for rank in self.ranks)
        ready = GlmDcpPrefillReady(
            receipts[0].attempt,
            receipts,
            tuple((item.rank, item.region_sha256) for item in receipts),
            tuple(item.manifest_sha256 for item in self.ranks),
        )
        ready.verify(self.scope)
        return ready


@dataclass(frozen=True)
class GlmResidentPrefillCommand:
    prefill_request_id: str
    decode_request_id: str
    transfer_id: str
    epoch: int
    original_tokens: int
    prompt_sha256: str
    deadline_monotonic_ns: int

    def __post_init__(self):
        if (
            any(
                type(value) is not str
                or not 0 < len(value) <= 120
                or not value.isascii()
                or not value.replace("-", "")
                .replace("_", "")
                .replace(".", "")
                .isalnum()
                for value in (
                    self.prefill_request_id,
                    self.decode_request_id,
                    self.transfer_id,
                )
            )
            or type(self.epoch) is not int
            or not 0 <= self.epoch < 2**63
            or type(self.original_tokens) is not int
            or self.original_tokens not in (4097, 4101)
            or not _digest(self.prompt_sha256)
            or type(self.deadline_monotonic_ns) is not int
            or not 0 < self.deadline_monotonic_ns < 2**63
        ):
            raise ValueError(
                "Resident TP prefill needs its qualified initial or one-token continuation prompt"
            )


def _decode_offer(raw):
    value = dict(raw)
    scope = dict(value.pop("scope"))
    scope["transfer"] = TerminalTransferIdentity(**scope["transfer"])
    scope["layout"] = Glm5NextPDLayout(**scope["layout"])
    ranks = []
    for rank in value.pop("ranks"):
        item = dict(rank)
        receipt = dict(item["receipt"])
        receipt["attempt"] = ReadyAttempt(**receipt["attempt"])
        item["receipt"] = ReadyReceipt(**receipt)
        ranks.append(GlmResidentRankReady(**item))
    return GlmResidentPrefillOffer(
        GlmDcpPrefillDpDecodeScope(**scope), tuple(ranks), **value
    )


@dataclass(frozen=True)
class GlmMixedForwardControl:
    """Trusted launcher's identity and all four P-to-D Mooncake routes."""

    prefill_engine_id: str
    decode_engine_id: str
    routes: tuple[GlmWindowControlScope, ...]
    key: bytes = field(repr=False)
    bootstrap_address: str
    timeout: float

    @classmethod
    def from_file(cls, filename):
        if type(filename) is not str or not os.path.isabs(filename):
            raise ValueError(
                "Mixed GLM relay needs an absolute startup credentials file"
            )
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        with os.fdopen(os.open(filename, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) not in (0o400, 0o600)
                or not 0 < info.st_size <= _MAX_PACKET_BYTES
            ):
                raise ValueError("Mixed GLM relay startup credentials must be private")
            cfg = loads(handle.read(_MAX_PACKET_BYTES + 1))
        if (
            type(cfg) is not dict
            or cfg.keys()
            != {
                "schema",
                "prefill_engine_id",
                "prefill_boot_id",
                "decode_engine_id",
                "decode_boot_id",
                "decode_dp_owner",
                "rank_keys",
                "key",
                "bootstrap_address",
                "timeout",
            }
            or cfg["schema"] != NAMESPACE
            or type(cfg["rank_keys"]) is not list
            or len(cfg["rank_keys"]) != 4
            or not all(_digest(key) for key in (*cfg["rank_keys"], cfg["key"]))
        ):
            raise ValueError(
                "Mixed GLM relay startup credentials do not match the schema"
            )
        return cls(
            cfg["prefill_engine_id"],
            cfg["decode_engine_id"],
            tuple(
                GlmWindowControlScope(
                    cfg["prefill_boot_id"],
                    cfg["decode_boot_id"],
                    rank,
                    bytes.fromhex(key),
                    forward_abort=True,
                    decode_dp_owner=cfg["decode_dp_owner"],
                )
                for rank, key in enumerate(cfg["rank_keys"])
            ),
            bytes.fromhex(cfg["key"]),
            cfg["bootstrap_address"],
            cfg["timeout"],
        )

    def __post_init__(self):
        if (
            type(self.routes) is not tuple
            or tuple(route.rank for route in self.routes) != _RANKS
            or len(
                {
                    (route.source_boot_id, route.decode_boot_id, route.decode_dp_owner)
                    for route in self.routes
                }
            )
            != 1
            or any(
                route.reverse
                or not route.forward_abort
                or route.decode_dp_owner is None
                for route in self.routes
            )
            or len({route.key for route in self.routes}) != 4
            or type(self.key) is not bytes
            or len(self.key) != 32
            or self.key in {route.key for route in self.routes}
            or not all(
                type(value) is str and 0 < len(value) <= 128
                for value in (self.prefill_engine_id, self.decode_engine_id)
            )
        ):
            raise ValueError(
                "Mixed GLM relay needs four independent native rank routes"
            )

    @property
    def identity(self):
        route = self.routes[0]
        return (
            self.prefill_engine_id,
            route.source_boot_id,
            self.decode_engine_id,
            route.decode_boot_id,
            route.decode_dp_owner,
        )

    def _check_offer(self, offer, *, allow_expired=False):
        scope = offer.scope
        if (
            scope.transfer.source_engine_id,
            scope.transfer.source_boot_id,
            scope.decode_engine_id,
            scope.decode_boot_id,
            scope.decode_dp_owner,
        ) != self.identity or (
            not allow_expired and monotonic_ns() >= scope.transfer.deadline_monotonic_ns
        ):
            raise ValueError(
                "Mixed GLM relay offer belongs to a foreign or expired boot"
            )
        return offer.ready(self.routes)

    def seal_prefill(self, operation: str, command: GlmResidentPrefillCommand):
        if operation not in ("admit", "ready", "cancel"):
            raise ValueError("Invalid resident TP prefill operation")
        body = asdict(command)
        return {
            "body": body,
            "mac": _mac(self.key, f"prefill-{operation}", self.identity, body),
        }

    def open_prefill(self, operation, envelope) -> GlmResidentPrefillCommand:
        if (
            operation not in ("admit", "ready", "cancel")
            or type(envelope) is not dict
            or envelope.keys() != {"body", "mac"}
            or type(envelope["body"]) is not dict
            or not _digest(envelope["mac"])
            or not compare_digest(
                envelope["mac"],
                _mac(self.key, f"prefill-{operation}", self.identity, envelope["body"]),
            )
        ):
            raise ValueError("Resident TP prefill operation is not authenticated")
        command = GlmResidentPrefillCommand(**envelope["body"])
        if operation != "cancel" and monotonic_ns() >= command.deadline_monotonic_ns:
            raise ValueError("Resident TP prefill operation expired")
        return command

    def seal(
        self, operation: str, offer: GlmResidentPrefillOffer, reservation_sha256=None
    ):
        if (
            operation not in _OPERATIONS
            or (
                _digest(reservation_sha256)
                if operation == "start"
                else reservation_sha256 is None
            )
            is False
        ):
            raise ValueError("Mixed GLM relay operation has no exact reservation")
        body = {"offer": asdict(offer), "reservation_sha256": reservation_sha256}
        return {"body": body, "mac": _mac(self.key, operation, self.identity, body)}

    def open(self, operation, envelope):
        if (
            operation not in _OPERATIONS
            or type(envelope) is not dict
            or envelope.keys() != {"body", "mac"}
            or not _digest(envelope["mac"])
            or type(envelope["body"]) is not dict
            or not compare_digest(
                envelope["mac"],
                _mac(self.key, operation, self.identity, envelope["body"]),
            )
        ):
            raise ValueError("Mixed GLM relay message is not authenticated")
        body = envelope["body"]
        if (
            body.keys() != {"offer", "reservation_sha256"}
            or (
                _digest(body["reservation_sha256"])
                if operation == "start"
                else body["reservation_sha256"] is None
            )
            is False
        ):
            raise ValueError("Mixed GLM relay operation has no exact reservation")
        offer = _decode_offer(body["offer"])
        return (
            offer,
            self._check_offer(offer, allow_expired=operation == "cancel"),
            body["reservation_sha256"],
        )
