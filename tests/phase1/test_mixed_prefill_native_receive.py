# SPDX-License-Identifier: Apache-2.0
"""Exercise native mixed GLM rank traffic without claiming a CUDA fence."""

import asyncio
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from kitepond.core.readiness import ReadyAttempt
from kitepond.integrations.mooncake.live_receive import (
    NativeRankWindowWriter,
    RankWindowAttempt,
    mooncake_receive_pool,
)
from kitepond.integrations.mooncake.named_control import GlmWindowControlHandler, GlmWindowControlScope
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.integrations.vllm.glm_mixed_prefill_receive import _PrefillCopy, _PrefillRankSink
from kitepond.integrations.vllm.glm_mixed_prefill_state_restore import TerminalStatePlan
from kitepond.integrations.vllm.glm_mixed_prefill_transport import receive_mixed_prefill_windows
from kitepond.integrations.vllm.glm_mixed_return_state import MixedPrefillReservation
from kitepond.integrations.vllm.terminal_checkpoint import TerminalReadPermit
from kitepond.models.glm5next.dp_prefill_restore import DpPrefillRestore
from kitepond.models.glm5next.dp_prefill_source import DpPrefillLayer, DpPrefillSource
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole, Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import rank_window_records

from test_glm_reverse_tcp import _native
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import MooncakeBootstrapServer


def layers(block):
    specs = (
        (CacheRole.MLA, (3, 1, 32, 528), torch.uint8),
        (CacheRole.INDEXER, (3, 1, 32, 132), torch.uint8),
        (CacheRole.KDA_CONV, (3, 24576, 6), torch.bfloat16),
        (CacheRole.KDA_RECURRENT, (3, 64, 128, 128), torch.float32),
        (CacheRole.KPOOL_TAIL, (3, 2, 8, 128), torch.bfloat16),
    )
    for i, (kind, shape, dtype) in enumerate(specs):
        backing = torch.zeros(shape, dtype=dtype)
        if block == 2:
            page = backing[block].view(torch.uint8)
            # Signal distinct native FP32/BF16 bits for each head, Q/K/V and byte.
            page.copy_(torch.arange(page.numel(), dtype=torch.int32)
                       .mul(31).add(i).remainder(127).to(torch.uint8).reshape(page.shape))
        view = backing.transpose(1, 2) if kind is CacheRole.KDA_CONV else backing
        yield DpPrefillLayer(CacheIdentity(f"layer.{i}", kind, "target"), view,
                            (block,), 8 if kind is CacheRole.INDEXER else None)


@pytest.mark.parametrize("case", ["complete", "cancel_before_scatter", "cross_rank_tail"])
def test_mixed_p_four_real_mooncake_rank_windows(case):
    scopes = tuple(
        GlmWindowControlScope("P-boot", "D-boot", rank, b"s" * 32,
                              reverse=True, prefill_dp_owner=2)
        for rank in range(4)
    )
    model = Glm5NextPDLayout("mixed-p", "b" * 64, "c" * 64, 2, 11, 20, 20, 0, "decode_ready")
    source_layers, target_layers = tuple(layers(2)), tuple(layers(1))
    sources = tuple(DpPrefillSource(model, 2, rank, source_layers) for rank in range(4))
    target = DpPrefillRestore(model, 2, target_layers)
    permit = TerminalReadPermit("a" * 64, "7" * 64)
    reservation = MixedPrefillReservation(
        model.request_id, "P_dp2", "P-boot", 2, permit.lease_sha256, 20, (),
        ReadyAttempt(model.request_id, "forward", 12, "d" * 64),
    )
    records = tuple(
        rank_window_records(tuple(("final", part) for part in plan.manifest()))
        for plan in sources
    )
    attempts = tuple(
        RankWindowAttempt(model.request_id, "reverse", 11, rank, "D-boot",
                          permit.sha256, reservation.sha256, manifest_digest(records[rank]))
        for rank in range(4)
    )
    plan = TerminalStatePlan(reservation, attempts, ())
    p = _native(scopes[0], "P_dp2")
    p.tp_size, p.dp_rank = 1, 2
    pool = mooncake_receive_pool(p.engine, 2)
    d_workers, d_pools, listeners, settlements, released, timeline = [], [], [], [], [], []
    stop = Event()
    signaled = Event()
    bootstrap = MooncakeBootstrapServer("127.0.0.1", 0)
    bootstrap.start(timeout=10)
    address = "127.0.0.1:" + str(bootstrap.port)

    def scatter(sink, window, payload):
        assert p.receiver_loop.is_running()
        assert window.nbytes > 0 and sink.rank in range(4)
        if case == "cancel_before_scatter":
            assert sink.rank == 0
            assert signaled.is_set() and stop.is_set()
        return original_scatter(sink, window, payload)

    def fence(sink):
        # CUDA stream completion is deliberately replaced for this CPU run only.
        timeline.append(("receiver-fence", sink.rank))

    original_scatter = _PrefillRankSink.scatter
    try:
        for rank, (scope, attempt, record, source) in enumerate(
            zip(scopes, attempts, records, sources, strict=True)
        ):
            d = _native(scope, "D")
            d_workers.append(d)
            d_pool = mooncake_receive_pool(d.engine, 1)
            d_pools.append(d_pool)
            d.vllm_config.kv_transfer_config.kv_connector_extra_config[
                "bootstrap_server_address"
            ] = address

            def pack(window, payload, source=source):
                offset = 0
                for part in source.manifest()[window.first_chunk : window.end_chunk]:
                    raw = source.read_chunk(part)
                    if case == "cross_rank_tail" and source.rank == 1 and "kpool_tail" in part.role:
                        raw[0] ^= 1
                    payload[offset : offset + part.nbytes].copy_(raw)
                    offset += part.nbytes
                if case == "cancel_before_scatter" and source.rank == 0:
                    # Arrange owner cancel while the first registered window is in flight.
                    assert pool.leased_slots == 1
                    stop.set()
                    signaled.set()
                return offset

            async def record_settlement(proof, rank=rank):
                assert released.count(rank) == 1
                assert ("receiver-fence", rank) in timeline
                settlements.append((rank, proof.outcome))

            writer = NativeRankWindowWriter(
                attempt, record, d.engine, d_pool,
                destination=(p.hostname, p.rpc_port, pool.pool_id), pack=pack,
                release_source=lambda rank=rank: released.append(rank), timeout=8,
            )
            GlmWindowControlHandler(
                d, scope, {attempt: writer}.get, settled=record_settlement,
            )
            started = Event()
            listener = asyncio.run_coroutine_threadsafe(
                d._mooncake_sender_listener(started), d.sender_loop,
            )
            listeners.append(listener)
            assert started.wait(12), listener.exception(timeout=0)

        copy = _PrefillCopy(target, object(), stop.is_set)
        with (
            patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext()),
            patch.object(_PrefillRankSink, "scatter", scatter),
            patch.object(_PrefillRankSink, "fence", fence),
        ):
            result = asyncio.run_coroutine_threadsafe(
                receive_mixed_prefill_windows(
                    p, plan=plan, permit=permit, records=records, scopes=scopes,
                    source_engine_id="D", source_bootstrap="http://" + address,
                    pool=pool, copy=copy, cancelled=stop.is_set, timeout=8,
                ),
                p.receiver_loop,
            ).result(timeout=90)
        outcomes = {
            "complete": ["acked"] * 4,
            "cancel_before_scatter": ["abort_settled"] * 4,
            "cross_rank_tail": ["acked", "abort_settled", "abort_settled", "abort_settled"],
        }[case]
        assert settlements == list(enumerate(outcomes))
        assert [proof.outcome for proof in result.ranks] == outcomes
        assert result.ready is (case == "complete")
        assert pool.leased_slots == pool.quarantined_slots == 0
        assert all(d_pool.leased_slots == d_pool.quarantined_slots == 0 for d_pool in d_pools)
        assert not torch.cuda.is_initialized()
        for source, dest in zip(source_layers, target_layers, strict=True):
            assert torch.count_nonzero(dest.tensor[0].contiguous().view(torch.uint8)) == 0
            assert torch.count_nonzero(dest.tensor[2].contiguous().view(torch.uint8)) == 0
            if case == "cancel_before_scatter":
                assert torch.count_nonzero(dest.tensor[1].contiguous().view(torch.uint8)) == 0
            if case == "complete" and source.identity.cache_role in (
                CacheRole.KDA_CONV, CacheRole.KDA_RECURRENT, CacheRole.KPOOL_TAIL,
            ):
                assert torch.equal(
                    source.tensor[2].contiguous().view(torch.uint8),
                    dest.tensor[1].contiguous().view(torch.uint8),
                )
    finally:
        while d_pools:
            d_pools.pop().close()
        pool.close()
        for worker in [p, *d_workers]:
            worker.shutdown()
            worker.sender_loop.close()
            worker.receiver_loop.close()
        bootstrap.shutdown()


def test_completed_native_copy_does_not_resample_the_owner_stop_signal():
    stop_samples = []

    def stop_requested():
        stop_samples.append(True)
        return True

    copy = _PrefillCopy(SimpleNamespace(complete=True), object(), stop_requested)
    assert copy.complete
    assert not stop_samples
