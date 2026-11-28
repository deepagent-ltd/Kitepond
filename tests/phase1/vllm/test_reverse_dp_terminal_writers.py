# SPDX-License-Identifier: Apache-2.0
"""Real v0.34 scheduler and named sender callback, with CPU byte-copy boundary."""

import asyncio
import ctypes
from dataclasses import replace
import json

import pytest
import torch

from kitepond.integrations.mooncake.live_receive import FencedRankWindows
from kitepond.integrations.mooncake.named_control import GlmWindowControlScope
from kitepond.integrations.mooncake.window import RegisteredWindowPool, manifest_digest, plan_windows
from kitepond.integrations.vllm import glm_resident_dp_terminal_writers as reverse
from kitepond.models.glm5next.dp_prefill_source import DpPrefillLayer, DpPrefillSource
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole, Glm5NextPDLayout
from kitepond.models.glm5next.live_windows import GlmRankWindowPlan

from test_reverse_dp_resident_terminal import _native_control_worker, _scheduler
from test_stock_terminal_checkpoint import counts, submit


class CpuTransfer:
    def __init__(self):
        self.registered = {}
        self.writes = []
        self.fail = False

    def batch_register_memory(self, pointers, lengths):
        for address, length in zip(pointers, lengths, strict=True):
            assert address not in self.registered
            self.registered[address] = length
        return 0

    def batch_unregister_memory(self, pointers):
        for address in pointers:
            del self.registered[address]
        return 0

    def batch_transfer_sync_write(self, peer, local, remote, widths):
        if self.fail:
            return -1
        for source, destination, nbytes in zip(local, remote, widths, strict=True):
            assert self.registered[source] >= nbytes
            ctypes.memmove(destination, source, nbytes)
        self.writes.append(peer)
        return 0


def scopes():
    return tuple(GlmWindowControlScope("P-boot", "D-boot", rank, bytes([rank + 1]) * 32,
                 reverse=True, decode_dp_owner=2) for rank in range(4))


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(reverse, "monotonic_ns", lambda: 1)
    scheduler = _scheduler(tmp_path)
    def verify(lease, proof):
        assert proof == lease.sha256
        return material.verify_checkpoint_document()
    custody = reverse.ResidentDpTerminalOwner(scheduler, source_boot_id="D-boot",
                                              dp_owner=2, verify_checkpoint=verify, clock=lambda: 1)
    request, step, output = submit(scheduler, custody.owner)
    original = counts(scheduler, request)
    scheduler.update_from_output(step, output)
    lease = custody.owner.lease_for(request.request_id)
    assert counts(scheduler, request) == [[value + 1 for value in original[0]]]
    identity = lease.identity
    layout = Glm5NextPDLayout(identity.request_id, identity.model_fingerprint, identity.config_fingerprint,
                              2, identity.epoch, lease.requested_common_tokens, lease.requested_common_tokens,
                              0, "decode_ready")
    tensor = torch.zeros(32, 1, 16, 528, dtype=torch.uint8)
    ids = lease.groups[0].block_ids
    for block in ids:
        tensor[block, 0] = torch.arange(16, dtype=torch.uint8)[:, None]
    binding = DpPrefillLayer(CacheIdentity("device", CacheRole.MLA, "target"), tensor, ids)
    plans = tuple(GlmRankWindowPlan(DpPrefillSource(layout, 2, rank, (binding,)), 0) for rank in range(4))
    doc = {
        "lease": lease.sha256, "forward": {"verified_forward_fixture": True}, "layout": layout.to_metadata(),
        "accepted_native_row": 0, "local_tokens": 0, "local_prefix_sha256": manifest_digest([]),
        "rank_manifests": [plan.manifest() for plan in plans],
    }
    material = reverse.ResidentDpTerminalMaterial(lease, plans, json.dumps(doc).encode())
    permit = custody.owner.begin_reads(lease, lease.sha256)
    read = reverse.ResidentDpTerminalRead(permit, tuple(str(i + 1) * 64 for i in range(4)))
    return scheduler, custody, request, material, read


async def worker_for():
    worker = _native_control_worker(1, 0, 2, producer=True)
    worker.sender_loop = asyncio.get_running_loop()
    worker.engine_id = "D"
    worker.engine = CpuTransfer()
    bind = reverse.ResidentDpTerminalWriters(worker, scopes(), prefill_host="127.0.0.1")
    assert len(worker._named_control_handlers) == 4
    return worker, bind


async def signed(worker, scope, attempt, operation, n, args):
    packet = scope.seal(b"fetcher", attempt, operation, n, args)
    callback = worker._named_control_handlers[scope.namespace]
    reply = await callback(packet)
    a, op, seq, result = scope.open(b"writer", reply)
    assert (a, op, seq) == (attempt, operation, n)
    return result


def test_four_independent_real_writer_fences_before_allocator_release(tmp_path, monkeypatch):
    scheduler, custody, request, material, read = fixture(tmp_path, monkeypatch)

    async def actual():
        wk, bind = await worker_for()
        attempts = await bind.begin(material, read)
        with pytest.raises(ValueError, match="lacks its native writer"):
            await bind.record(FencedRankWindows(attempts[0], "acked"))
        for rank in (2, 0, 3, 1):
            scope = scopes()[rank]
            destination_pool = RegisteredWindowPool(2, lambda _: None, lambda _: None)
            scratch = await destination_pool.acquire(1)
            address = ("127.0.0.1", 24000 + rank, scratch.pool_id)
            plan = material.plans[rank]
            window, = plan_windows(plan.manifest())
            args = {"recipe": window.to_metadata(), "descriptor": scratch.descriptor(),
                    "previous_consumed": -1, "destination": list(address)}
            reply = await signed(wk, scope, attempts[rank], "fetch", 1, args)
            assert reply["descriptor"] == scratch.descriptor()
            assert scratch.tensor[:4*528].view(4, 528)[:, 0].tolist() == list(range(rank*4, rank*4+4))
            assert (await signed(wk, scope, attempts[rank], "commit", 2, {"last_sequence": 0})
                    == {"consumed_sequence": 0})
            assert request.request_id in scheduler.requests
            assert await signed(wk, scope, attempts[rank], "settle", 3, {"outcome": "acked"}) == {"outcome": "acked"}
            with pytest.raises(ValueError, match="replay"):
                await signed(wk, scope, attempts[rank], "settle", 3, {"outcome": "acked"})
            await destination_pool.release(scratch, writes_settled=True)
            destination_pool.close()
            if rank != 1:
                with pytest.raises(ValueError, match="all four"):
                    await bind.retire(read, await bind.proofs(read))
                assert custody.owner.lease_for(request.request_id) is material.lease
        proofs = await bind.proofs(read)
        assert tuple(item.attempt.rank for item in proofs) == (0, 1, 2, 3)
        native = await bind.retire(read, proofs)
        assert await bind.retire(read, proofs) is native
        assert len(wk.engine.writes) == 4 and not wk.engine.registered
        assert custody.settle(material.lease, read=read, attempts=attempts, worker_retirement=native)
        assert custody.owner.lease_for(request.request_id) is None
        assert request.request_id not in scheduler.requests
        with pytest.raises(ValueError, match="stale"):
            await bind.begin(material, read)

    asyncio.run(actual())


def test_cancel_closes_fetch_and_uses_four_native_abort_fences(tmp_path, monkeypatch):
    scheduler, custody, request, material, read = fixture(tmp_path, monkeypatch)

    async def actual():
        wk, bind = await worker_for()
        attempts = await bind.begin(material, read)
        assert custody.owner.cancel(material.lease) is False
        await bind.stop(read)
        for rank, (scope, attempt) in enumerate(zip(scopes(), attempts, strict=True)):
            address = ["127.0.0.1", 24000 + rank, str(rank)]
            with pytest.raises(ValueError, match="draining"):
                await signed(wk, scope, attempt, "fetch", 1, {})
            assert await signed(wk, scope, attempt, "abort", 1, {"destination": address}) == {"closed": True}
            assert await signed(wk, scope, attempt, "settle", 2, {"outcome": "abort_settled"}) == {
                "outcome": "abort_settled"}
            assert request.request_id in scheduler.requests
        retired = await bind.retire(read, await bind.proofs(read))
        assert not wk.engine.writes and not wk.engine.registered
        assert custody.settle(material.lease, read=read, attempts=attempts, worker_retirement=retired)
        assert request.request_id not in scheduler.requests

    asyncio.run(actual())


def test_failed_write_quarantines_and_preserves_native_pin(tmp_path, monkeypatch):
    scheduler, custody, request, material, read = fixture(tmp_path, monkeypatch)

    async def actual():
        wk, bind = await worker_for()
        wk.engine.fail = True
        attempts = await bind.begin(material, read)
        pool = RegisteredWindowPool(2, lambda _: None, lambda _: None)
        lease = await pool.acquire(1)
        endpoint = ["127.0.0.1", 24000, lease.pool_id]
        window, = plan_windows(material.plans[0].manifest())
        arguments = {"recipe": window.to_metadata(), "descriptor": lease.descriptor(),
                     "previous_consumed": -1, "destination": endpoint}
        with pytest.raises(ValueError, match="did not settle"):
            await signed(wk, scopes()[0], attempts[0], "fetch", 1, arguments)
        with pytest.raises(RuntimeError, match="cannot abandon"):
            await signed(wk, scopes()[0], attempts[0], "abort", 2, {"destination": endpoint})
        assert await bind.proofs(read) == ()
        with pytest.raises(ValueError, match="all four"):
            await bind.retire(read, ())
        assert request.request_id in scheduler.requests and custody.owner.cancel(material.lease) is False
        assert custody.owner.lease_for(request.request_id) is material.lease

    asyncio.run(actual())


def test_foreign_owner_or_replicated_view_refused(tmp_path, monkeypatch):
    _, _, _, material, _ = fixture(tmp_path, monkeypatch)
    original = material.plans[1].final
    separated = tuple(replace(layer, tensor=layer.tensor.clone()) for layer in original.layers.values())
    trial = list(material.plans)
    trial[1] = GlmRankWindowPlan(DpPrefillSource(original.layout, 2, 1, separated), 0)
    with pytest.raises(ValueError, match="share the same"):
        replace(material, plans=tuple(trial))
    stale_document = json.loads(material.checkpoint_json)
    stale_document["rank_manifests"].reverse()
    with pytest.raises(ValueError, match="changed its native rank plans"):
        replace(material, checkpoint_json=json.dumps(stale_document).encode())
    wrong = _native_control_worker(1, 0, 1, producer=True)
    wrong.sender_loop = asyncio.new_event_loop()
    try:
        with pytest.raises(ValueError, match="selected native"):
            reverse.ResidentDpTerminalWriters(wrong, scopes(), prefill_host="127.0.0.1")
        assert not wrong._named_control_handlers
    finally:
        wrong.sender_loop.close()
