# SPDX-License-Identifier: Apache-2.0
"""Exact D-origin offers and release records for one private TP return."""

from dataclasses import asdict, dataclass, replace
from hmac import compare_digest

from kitepond.core.readiness import _digest
from kitepond.integrations.mooncake.window import manifest_digest

from .checkpoint import CheckpointReadReceipt
from .glm_mixed_forward_control import _mac
from .terminal_checkpoint import (
    TerminalCacheGroup,
    TerminalPinLease,
    TerminalReadPermit,
    TerminalTransferIdentity,
)


def reverse_routes(relay):
    return tuple(
        replace(route, reverse=True, forward_abort=False) for route in relay.routes
    )


@dataclass(frozen=True)
class GlmMixedTerminalOffer:
    lease: TerminalPinLease
    full_sha256: str
    delta_sha256: str
    prefix_4096_sha256: str

    def __post_init__(self):
        if type(self.lease) is not TerminalPinLease or not all(
            _digest(x)
            for x in (self.full_sha256, self.delta_sha256, self.prefix_4096_sha256)
        ):
            raise ValueError(
                "Resident TP return requires a full and incremental accepted D offer"
            )


@dataclass(frozen=True)
class GlmMixedTerminalRead:
    permit: TerminalReadPermit
    local_tokens: int
    local_prefix_sha256: str
    destinations: tuple[str, ...]

    def __post_init__(self):
        if (
            type(self.permit) is not TerminalReadPermit
            or type(self.local_tokens) is not int
            or self.local_tokens not in (0, 4096)
            or not _digest(self.local_prefix_sha256)
            or type(self.destinations) is not tuple
            or len(self.destinations) != 4
            or len(set(self.destinations)) != 4
            or not all(_digest(x) for x in self.destinations)
        ):
            raise ValueError(
                "Resident TP return requires one exact read with four destinations"
            )


def seal_origin(relay, kind, body):
    if kind not in ("source", "release") or type(body) is not dict:
        raise ValueError("Invalid reverse D origin record")
    message = _mac(relay.key, f"native-d-origin-{kind}", relay.identity, body)
    return {"body": body, "mac": message}


def open_origin(relay, kind, value):
    if (
        type(value) is not dict
        or value.keys() != {"body", "mac"}
        or not _digest(value["mac"])
        or not compare_digest(
            value["mac"], seal_origin(relay, kind, value["body"])["mac"]
        )
    ):
        raise ValueError("Resident TP return lacks its exact D-origin attestation")
    return value["body"]


def decode_offer(value):
    value = dict(value)
    lease = dict(value.pop("lease"))
    lease["identity"] = TerminalTransferIdentity(**lease["identity"])
    lease["groups"] = tuple(
        TerminalCacheGroup(
            group["group_id"],
            group["location"],
            tuple(group["layer_names"]),
            tuple(group["block_ids"]),
        )
        for group in lease["groups"]
    )
    return GlmMixedTerminalOffer(lease=TerminalPinLease(**lease), **value)


def decode_read(value):
    value = dict(value)
    value["permit"] = TerminalReadPermit(**value["permit"])
    value["destinations"] = tuple(value["destinations"])
    return GlmMixedTerminalRead(**value)


def release_body(source, read, attempts, statuses):
    statuses = tuple(statuses)
    if (
        len(attempts) != 4
        or len(statuses) != 4
        or any(status not in ("acked", "abort_settled") for status in statuses)
    ):
        raise ValueError(
            "Resident TP release requires four actual native writer fences"
        )
    outcome = "acked" if statuses == ("acked",) * 4 else "abort_settled"
    return {
        "lease_sha256": source.sha256,
        "permit_sha256": read.permit.sha256,
        "destinations": list(read.destinations),
        "attempt_sha256": manifest_digest([asdict(attempt) for attempt in attempts]),
        "rank_statuses": list(statuses),
        "receipt": asdict(CheckpointReadReceipt(read.permit.sha256, 0, outcome, 0)),
    }
