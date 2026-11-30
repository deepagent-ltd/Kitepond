# SPDX-License-Identifier: Apache-2.0
"""Authenticate the current local D owner without passing native objects across processes."""

from contextlib import closing
from dataclasses import asdict
from hmac import compare_digest
from http.client import HTTPConnection, HTTPException
import json
import os
from secrets import token_hex
from time import monotonic_ns

from kitepond.core.readiness import _digest
from kitepond.models.glm5next.import_recipe import part_identity

from .cold_prefill_http import (
    TOKEN_ENV,
    WARM_CONTROL_PATH,
    _invalid_constant,
    _json_object,
    is_control_token,
)
from .glm_terminal_bootstrap import (
    _ENROLLMENT_SCHEMA,
    _KEY_FILE_ENV,
    _read_terminal_credentials,
    GlmTerminalStartup,
    TerminalStartupIdentity,
)
from .glm_terminal_manifest import GlmTerminalCheckpointVerifier, TerminalRankSigner
from .glm_warm_control import TERM_PEER_ENROLL, TERM_PEER_LEASE


PORT_CONFIG = "kitepond_glm_private_terminal_peer_port"
_MAX_RESPONSE = 1024 * 1024
_TIMEOUT = 3


def configured_port(config):
    value = config.additional_config.get(PORT_CONFIG)
    if value is not None and (type(value) is not int or not 1024 <= value <= 65535):
        raise ValueError("Private GLM terminal peer requires a loopback service port")
    return value


class _PeerWire:
    """Use the existing boot-scoped cold-control key with a distinct domain."""

    def __init__(self, messages, identity, p_engine_id, owner):
        self.messages = messages
        self.scope = {
            "decode": asdict(identity),
            "prefill_engine_id": p_engine_id,
            "prefill_boot_id": messages._cold.p_boot_id,
            "prefill_owner": owner,
        }
        if (
            messages._cold.d_identity != (identity.engine_id, identity.boot_id)
            or messages._mixed_owner != (p_engine_id, owner)
        ):
            raise ValueError("Private terminal peer does not match the configured boots and owner")

    def seal(self, operation, direction, challenge, data):
        body = {"scope": self.scope, "challenge": challenge, "data": data}
        return {"body": body, "mac": self.messages._mac(f"native-peer:{operation}:{direction}", body)}

    def open(self, operation, direction, envelope):
        if type(envelope) is not dict or envelope.keys() != {"body", "mac"}:
            raise ValueError("Invalid private terminal peer envelope")
        body = envelope["body"]
        mac = envelope["mac"]
        if (
            type(body) is not dict
            or body.keys() != {"scope", "challenge", "data"}
            or body["scope"] != self.scope
            or not _digest(body["challenge"])
            or type(body["data"]) is not dict
            or not _digest(mac)
            or not compare_digest(mac, self.messages._mac(f"native-peer:{operation}:{direction}", body))
        ):
            raise ValueError("Private terminal peer message failed the current scope or authentication")
        return body["challenge"], body["data"]


class LocalTerminalPeerIssuer:
    def __init__(self, startup, messages, p_engine_id, owner, *, require_destination=None):
        if type(startup) is not GlmTerminalStartup:
            raise ValueError("Private terminal peer issuer requires the native D startup")
        identity, reports, rows = startup.local_peer_enrollment()
        if rows != 528:
            raise ValueError("Private mixed terminal peer requires native compact528 MLA")
        self._startup = startup
        self._require_destination = require_destination
        self._wire = _PeerWire(messages, identity, p_engine_id, owner)
        self._reports = {"rank_reports": [
            {"proof": report.signed_message(), "signature": report.signature} for report in reports
        ], "mla_row_bytes": rows}

    def handle(self, operation, payload):
        challenge, query = self._wire.open(operation, "request", payload)
        if operation == TERM_PEER_ENROLL and not query:
            self._startup.local_peer_enrollment()
            answer = self._reports
        elif (
            operation == TERM_PEER_LEASE
            and query.keys() in (
                {"request_id", "lease_sha256"},
                {"request_id", "lease_sha256", "destination_sha256"},
            )
            and type(query["request_id"]) is str and query["request_id"]
            and _digest(query["lease_sha256"])
        ):
            lease, permit = self._startup.require_peer_lease(query["request_id"], query["lease_sha256"])
            answer = {
                "lease_sha256": lease.sha256,
                "deadline_monotonic_ns": lease.identity.deadline_monotonic_ns,
                "permit_sha256": permit.sha256,
                "manifest_sha256": permit.manifest_sha256,
            }
            if "destination_sha256" in query:
                destination = query["destination_sha256"]
                if not _digest(destination) or self._require_destination is None:
                    raise ValueError("Private terminal peer requires the live destination authority")
                self._require_destination(lease, permit, destination)
                answer["destination_sha256"] = destination
        else:
            raise ValueError("Invalid private terminal peer operation")
        return self._wire.seal(operation, "response", challenge, answer)


class LocalTerminalPeerClient:
    def __init__(self, port, identity, messages, p_engine_id, owner):
        self._port = port
        self._identity = identity
        self._wire = _PeerWire(messages, identity, p_engine_id, owner)
        self._token = os.environ.get(TOKEN_ENV)
        if not is_control_token(self._token):
            raise ValueError("Private terminal peer requires its startup-only local control token")
        self._credentials = _read_terminal_credentials(os.environ.get(_KEY_FILE_ENV))
        if self._credentials.identity != identity:
            raise ValueError("Private terminal peer credentials belong to another D boot or representation")

    def _call(self, operation, data):
        challenge = token_hex(32)
        payload = self._wire.seal(operation, "request", challenge, data)
        body = json.dumps({"operation": operation, "payload": payload}, allow_nan=False).encode()
        with closing(HTTPConnection("127.0.0.1", self._port, timeout=_TIMEOUT)) as conn:
            try:
                conn.request("POST", WARM_CONTROL_PATH, body, {
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                })
                response = conn.getresponse()
                if response.status != 200:
                    raise ValueError("Private terminal peer declined current native state")
                raw = response.read(_MAX_RESPONSE + 1)
            except (OSError, HTTPException) as error:
                raise ConnectionError("Private terminal peer is unavailable on loopback") from error
        if len(raw) > _MAX_RESPONSE:
            raise ValueError("Private terminal peer response exceeds the native bound")
        envelope = json.loads(raw, object_pairs_hook=_json_object, parse_constant=_invalid_constant)
        actual, answer = self._wire.open(operation, "response", envelope)
        if actual != challenge:
            raise ValueError("Private terminal peer response changed its fresh challenge")
        return answer

    def verifier(self) -> GlmTerminalCheckpointVerifier:
        answer = self._call(TERM_PEER_ENROLL, {})
        reports = answer.get("rank_reports")
        if (
            answer.keys() != {"rank_reports", "mla_row_bytes"}
            or answer["mla_row_bytes"] != 528
            or type(reports) is not list or len(reports) != 4
        ):
            raise ValueError("Private terminal peer did not return a native compact rank quorum")
        expected = asdict(self._identity)
        roles, layout, enrollment_challenge = None, None, None
        regions = {}
        for rank, raw in enumerate(reports):
            if type(raw) is not dict or raw.keys() != {"proof", "signature"}:
                raise ValueError("Invalid native peer rank report")
            proof = raw["proof"]
            signature = raw["signature"]
            signer = TerminalRankSigner(rank, self._credentials.rank_keys[rank])
            if (
                type(proof) is not dict or proof.get("schema") != _ENROLLMENT_SCHEMA
                or proof.get("identity") != expected
                or type(proof.get("rank")) is not int or proof["rank"] != rank
                or not _digest(proof.get("host_layout_sha256"))
                or not _digest(proof.get("region_sha256"))
                or not _digest(proof.get("challenge"))
                or type(proof.get("roles")) is not list
                or not _digest(signature) or not compare_digest(signer._sign(proof), signature)
            ):
                raise ValueError("Private terminal peer failed native rank enrollment proof")
            if rank == 0:
                roles, layout, enrollment_challenge = proof["roles"], proof["host_layout_sha256"], proof["challenge"]
            if (proof["roles"], proof["host_layout_sha256"], proof["challenge"]) != (roles, layout, enrollment_challenge):
                raise ValueError("Private terminal peer enrollment ranks disagree")
            regions[rank] = proof["region_sha256"]
        return GlmTerminalCheckpointVerifier(
            dict(enumerate(self._credentials.rank_keys)), regions, self.require_open_lease,
            tuple(part_identity(name) for name in roles),
            representation_sha256=self._identity.representation_sha256, mla_row_bytes=528,
        )

    def require_open_lease(self, lease, permit=None, *, destination_sha256=None):
        identity = lease.identity
        if (
            (identity.source_engine_id, identity.source_boot_id)
            != (self._identity.engine_id, self._identity.boot_id)
            or identity.deadline_monotonic_ns <= monotonic_ns()
        ):
            raise ValueError("Private terminal peer lease is stale or scoped to another boot")
        query = {"request_id": identity.request_id, "lease_sha256": lease.sha256}
        expected = {"lease_sha256", "deadline_monotonic_ns", "permit_sha256", "manifest_sha256"}
        if destination_sha256 is not None:
            if permit is None or not _digest(destination_sha256):
                raise ValueError("Private terminal peer requires the exact permit and destination")
            query["destination_sha256"] = destination_sha256
            expected.add("destination_sha256")
        report = self._call(TERM_PEER_LEASE, query)
        if (
            report.keys() != expected
            or report.get("destination_sha256") != destination_sha256
            or report["lease_sha256"] != lease.sha256
            or report["deadline_monotonic_ns"] != identity.deadline_monotonic_ns
            or identity.deadline_monotonic_ns <= monotonic_ns()
            or not _digest(report["permit_sha256"]) or not _digest(report["manifest_sha256"])
            or permit is not None and (
                report["permit_sha256"], report["manifest_sha256"]
            ) != (permit.sha256, permit.manifest_sha256)
        ):
            raise ValueError("Private terminal peer read permit differs from the native D state")
