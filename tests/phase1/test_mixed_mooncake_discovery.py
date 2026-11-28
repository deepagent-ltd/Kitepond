# SPDX-License-Identifier: Apache-2.0
"""Verify scoped discovery against the packaged native Mooncake callback."""

import asyncio
from dataclasses import replace

import pytest
import zmq
import zmq.asyncio

from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.mooncake.named_control import (
    GlmWindowControlScope,
    connect_glm_window_peer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorWorker,
)


class _RegistryWorker(MooncakeConnectorWorker):
    def shutdown(self):
        # This fixture owns no listener thread or transfer engine.
        pass


def worker(loop, context, *, dp, tp, rank, remotes):
    result = object.__new__(_RegistryWorker)
    result.receiver_loop = loop
    result.async_zmq_ctx = context
    result.is_kv_producer = False
    result.tp_size = tp
    result.tp_rank = rank
    result.dp_rank = dp
    result.pp_rank = 0
    result.hostname = "127.0.0.1"
    result.rpc_port = 38994
    result._remote_agents = remotes
    result._pending_bootstrap_queries = {}
    return result


def test_mixed_mooncake_owner_uses_actual_distinct_native_rank_routes():
    async def check():
        loop = asyncio.get_running_loop()
        context = zmq.asyncio.Context()
        bootstrap = "http://127.0.0.1:38995"
        reverse_addrs = [f"tcp://127.0.0.1:{38996 + i}" for i in range(4)]
        remote = {"d": {i: {0: addr} for i, addr in enumerate(reverse_addrs)}}
        p = worker(loop, context, dp=2, tp=1, rank=0, remotes=remote)
        wrong_p = worker(loop, context, dp=1, tp=1, rank=0, remotes=remote)
        try:
            assert await p.resolve_named_control_peer("d", bootstrap) == reverse_addrs[0]
            assert (
                await p.resolve_named_control_peer("d", bootstrap, remote_tp_rank=3)
                == reverse_addrs[3]
            )
            for bad in (True, -1):
                with pytest.raises(ValueError, match="valid producer TP rank"):
                    await p.resolve_named_control_peer("d", bootstrap, remote_tp_rank=bad)

            reverse = GlmWindowControlScope(
                "p-boot", "d-boot", 0, b"x" * 32,
                reverse=True, prefill_dp_owner=2,
            )
            for rank, address in enumerate(reverse_addrs):
                scope = replace(reverse, rank=rank)
                assert scope.namespace.endswith(f".p2.d{rank}")
                d = worker(
                    loop, context, dp=0, tp=4, rank=rank,
                    remotes={"p_dp2": {0: {0: reverse_addrs[0]}}},
                )
                assert scope.matches_source(d)
                assert scope.matches_destination(p)
                assert not scope.matches_destination(wrong_p)
                async with connect_glm_window_peer(p, "d", bootstrap, scope) as peer:
                    assert peer._socket.getsockopt(zmq.LAST_ENDPOINT).decode() == address
                with pytest.raises(ValueError, match="native bootstrap route"):
                    async with connect_glm_window_peer(wrong_p, "d", bootstrap, scope):
                        pytest.fail("wrong P replica opened a native rank route")

                forward = replace(scope, reverse=False)
                assert forward.matches_source(p)
                async with connect_glm_window_peer(d, "p_dp2", bootstrap, forward) as peer:
                    assert (
                        peer._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
                        == reverse_addrs[0]
                    )
                assert not forward._allows_op("prepare_mla")

                attempt = RankWindowAttempt(
                    "p-next", "d-transfer", 2, rank, "d-boot",
                    "1" * 64, "2" * 64, "3" * 64,
                )
                scope.check_attempt(attempt)
                with pytest.raises(ValueError, match="qualified source rank"):
                    scope.check_attempt(replace(attempt, source_boot_id="d-old"))
                with pytest.raises(ValueError, match="qualified source rank"):
                    scope.check_attempt(replace(attempt, rank=(rank + 1) % 4))

            # The older homogeneous route retains its same-rank discovery.
            homogeneous = GlmWindowControlScope("p-boot", "d-boot", 3, b"x" * 32)
            legacy = worker(loop, context, dp=0, tp=4, rank=3, remotes=remote)
            async with connect_glm_window_peer(legacy, "d", bootstrap, homogeneous) as peer:
                assert peer._socket.getsockopt(zmq.LAST_ENDPOINT).decode() == reverse_addrs[3]
            assert homogeneous._allows_op("prepare_mla")
        finally:
            context.destroy(linger=0)

    asyncio.run(check())
