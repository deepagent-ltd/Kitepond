# SPDX-License-Identifier: Apache-2.0
"""Route the historical local reverse P/D HTTP endpoint to one native Core."""

from functools import partial
from importlib.metadata import version

from .cold_prefill_http import (
    TOKEN_ENV,
    _reject,
    parse_control_envelope,
    private_control_ingress,
)
from .control_transport import ConnectorControlTransport, ConnectorControlUnavailable
from .glm_dp_decode_ingress import INGRESS_PARAM
from .glm_mixed_forward_control import NAMESPACE, PREFILL_NAMESPACE, TP_PREFILL_PARAM
from .glm_reverse_terminal_control import (
    D_BASE,
    D_TERMINAL_OPERATIONS,
    P_BASE,
    P_TERMINAL_OPERATIONS,
)

CONTROL_PATH = "/_kitepond/glm-resident-tp-control"
_NATIVE_RANKS = (0, 1, 2, 3)


def _configuration(config):
    config = getattr(config, "additional_config", None)
    if type(config) is not dict:
        return None
    roles = [name for name in (INGRESS_PARAM, TP_PREFILL_PARAM) if name in config]
    if len(roles) != 1 or type(config[roles[0]]) is not dict:
        return None
    if roles[0] == TP_PREFILL_PARAM:
        return "prefill", None
    owner = config[INGRESS_PARAM].get("decode_dp_owner")
    return ("decode", owner) if type(owner) is int and owner in _NATIVE_RANKS else None


class _DecodeOwnerTransport:
    def __init__(self, client, *, namespace, owner):
        from vllm.v1.engine.core_client import DPLBAsyncMPClient

        if (
            version("vllm") != "0.34.0"
            or type(client) is not DPLBAsyncMPClient
            or namespace != NAMESPACE
            or _configuration(client.vllm_config) != ("decode", owner)
            or tuple(client.engine_ranks_managed) != _NATIVE_RANKS
            or tuple(client.core_engines)
            != tuple(rank.to_bytes(2, "little") for rank in _NATIVE_RANKS)
            or not callable(client._call_utility_async)
        ):
            raise ConnectorControlUnavailable("No exact native reverse DP owner route")
        self._client, self._engine = client, client.core_engines[owner]

    async def call(self, operation, payload):
        if self._engine not in self._client.core_engines:
            raise ConnectorControlUnavailable(
                "The appointed reverse DP owner is no longer managed"
            )
        return await self._client._call_utility_async(
            "kv_connector_control", NAMESPACE, operation, payload, engine=self._engine
        )


def _parse(raw, operations):
    operation, payload = parse_control_envelope(raw)
    if operation not in operations:
        raise ValueError("Invalid native reverse control role operation")
    return operation, payload


async def resident_tp_control(request, call_next):
    if request.scope["path"] != CONTROL_PATH:
        return await call_next(request)
    client = getattr(request.app.state, "engine_client", None)
    core = getattr(client, "engine_core", None)
    selected = _configuration(getattr(core, "vllm_config", None))
    if selected is None:
        return _reject(503, "resident_tp_control_role_unavailable")
    role, owner = selected
    if role == "decode":
        namespace = NAMESPACE
        operations = D_BASE | D_TERMINAL_OPERATIONS
        factory = partial(_DecodeOwnerTransport, owner=owner)
    else:
        namespace = PREFILL_NAMESPACE
        options = core.vllm_config.additional_config[TP_PREFILL_PARAM]
        operations = (
            P_BASE | P_TERMINAL_OPERATIONS if "decode_bootstrap" in options else P_BASE
        )
        factory = ConnectorControlTransport
    return await private_control_ingress(
        request,
        call_next,
        path=CONTROL_PATH,
        namespace=namespace,
        token_env=TOKEN_ENV,
        parse_body=partial(_parse, operations=operations),
        byte_limit=32768,
        control_factory=factory,
    )
