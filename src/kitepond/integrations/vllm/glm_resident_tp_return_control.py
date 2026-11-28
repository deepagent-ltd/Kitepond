# SPDX-License-Identifier: Apache-2.0
"""Authenticated native TP warm destination using the D release record."""

from kitepond.integrations.mooncake.live_receive import RankWindowAttempt

from .glm_mixed_forward_control import GlmResidentPrefillCommand
from .glm_reverse_terminal_control import open_terminal
from .glm_tp_return_wire import decode_offer, decode_read, open_origin


def prefill_terminal_control(owner, relay, operation, envelope):
    body = open_terminal(relay, operation, envelope)
    if operation == "terminal-arm" and body.keys() == {
        "command",
        "source_proof",
        "use_prefix",
    }:
        source = decode_offer(open_origin(relay, "source", body["source_proof"]))
        owner.arm(
            GlmResidentPrefillCommand(**body["command"]),
            source,
            use_prefix=body["use_prefix"],
        )
        return {"armed": True}
    if operation == "terminal-prepare" and not body:
        result = owner.prepare()
        return {"destinations": None if result is None else result[1]}
    if operation == "terminal-start" and body.keys() == {"read", "attempts"}:
        owner.start(
            decode_read(body["read"]),
            tuple(RankWindowAttempt(**a) for a in body["attempts"]),
        )
        return {"submitted": True}
    if operation == "terminal-publish" and body.keys() == {"release_proof"}:
        loaded = owner.publish(body["release_proof"])
        return {"loaded": loaded, "ledger": owner.ledger}
    if operation == "terminal-cancel" and body.keys() == {"request_id"}:
        return owner.cancel(body["request_id"])
    if operation == "terminal-ledger" and not body:
        return {"ledger": owner.ledger}
    raise ValueError("Resident TP P control changed its exact role fields")
