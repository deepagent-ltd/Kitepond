# SPDX-License-Identifier: Apache-2.0
"""Private P ingress bound to the launch-selected resident DP owner."""

import os
from functools import partial
from importlib.metadata import version

from .cold_prefill_http import (
    TOKEN_ENV,
    WARM_CONTROL_PATH,
    _WARM_CONTROL_BYTES,
    _is_direct_local,
    _reject,
    parse_control_envelope,
    private_control_ingress,
)
from .control_transport import ConnectorControlUnavailable
from .glm_warm_control import NAMESPACE

_OWNER_ENV = "KITEPOND_GLM_MIXED_PREFILL_OWNER"
_NATIVE_RANKS = (0, 1, 2, 3)
_P_OPERATIONS = {
    "warm_destination": {"request_id"},
    "warm_submit": {"transfer", "timeout"},
    "warm_poll": {"transfer"},
    "warm_release": {"transfer"},
    "warm_cancel": {"transfer"},
}


def _appointed_owner(config):
    from .glm_private_mixed_prefill import _PRODUCER

    options = getattr(config, "additional_config", None)
    if type(options) is not dict or options.get(_PRODUCER) is not True:
        return None
    window = options.get("kitepond_glm_window")
    owner = window.get("prefill_dp_owner") if type(window) is dict else None
    return owner if type(owner) is int and owner in _NATIVE_RANKS else None


class _OwnerTransport:
    def __init__(self, client, *, namespace, owner):
        from vllm.v1.engine.core_client import DPLBAsyncMPClient

        if (
            version("vllm") != "0.34.0"
            or type(client) is not DPLBAsyncMPClient
            or namespace != NAMESPACE
            or type(owner) is not int
            or owner not in _NATIVE_RANKS
            or _appointed_owner(client.vllm_config) != owner
            or tuple(client.engine_ranks_managed) != _NATIVE_RANKS
            or tuple(client.core_engines)
            != tuple(rank.to_bytes(2, "little") for rank in _NATIVE_RANKS)
            or not callable(client._call_utility_async)
        ):
            raise ConnectorControlUnavailable("No exact vLLM DP4 P owner route")
        self._client = client
        self._engine = client.core_engines[owner]

    async def call(self, operation, payload):
        _require_p_operation(operation, payload)
        if self._engine not in self._client.core_engines:
            raise ConnectorControlUnavailable("The appointed P engine is no longer managed")
        return await self._client._call_utility_async(
            "kv_connector_control", NAMESPACE, operation, payload, engine=self._engine,
        )


def _require_p_operation(operation, payload):
    fields = _P_OPERATIONS.get(operation)
    if fields is None or type(payload) is not dict or payload.keys() != fields:
        raise ValueError("Invalid private P control operation or fields")


def _parse_owner_control(raw):
    operation, payload = parse_control_envelope(raw)
    _require_p_operation(operation, payload)
    return operation, payload


async def mixed_prefill_ingress(request, call_next):
    path = request.scope["path"]
    if path != WARM_CONTROL_PATH and (path, request.method) != ("/v1/completions", "POST"):
        return await call_next(request)

    value = os.environ.get(_OWNER_ENV)
    if value not in {"0", "1", "2", "3"}:
        return _reject(503, "mixed_prefill_owner_unavailable")
    engine = getattr(request.app.state, "engine_client", None)
    if _appointed_owner(getattr(engine, "vllm_config", None)) != int(value):
        return _reject(503, "mixed_prefill_owner_unavailable")
    if path == "/v1/completions":
        if not _is_direct_local(request):
            return _reject(404, "not_found")
        if request.headers.getlist("x-data-parallel-rank") != [value]:
            return _reject(400, "mixed_prefill_owner_required")
        return await call_next(request)

    return await private_control_ingress(
        request, call_next, path=WARM_CONTROL_PATH, namespace=NAMESPACE,
        token_env=TOKEN_ENV, parse_body=_parse_owner_control,
        byte_limit=_WARM_CONTROL_BYTES,
        control_factory=partial(_OwnerTransport, owner=int(value)),
    )
