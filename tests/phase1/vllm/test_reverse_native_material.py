# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_glm_terminal_manifest import BOUNDARY, Fence, make_runner
from test_reverse_dp_resident_terminal import _native_control_worker, _scheduler
from test_reverse_dp_terminal_writers import CpuTransfer, signed, worker_for
from test_stock_terminal_checkpoint import counts, identity
from vllm import SamplingParams
from vllm.models.glm5next.common.attention import Glm5NextTailCache
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from kitepond.core.readiness import ReadyAttempt, ReadyReceipt
from kitepond.integrations.mooncake.live_receive import (
    AbortedRankWindows,
    NativeRankWindowWriter,
)
from kitepond.integrations.mooncake.named_control import GlmWindowControlScope
from kitepond.integrations.mooncake.window import (
    RegisteredWindowPool,
    manifest_digest,
    plan_windows,
)
from kitepond.integrations.vllm import (
    glm_dcp_prefill_dp_decode as ingress,
)
from kitepond.integrations.vllm import glm_resident_dp_terminal_frames as frames
from kitepond.integrations.vllm import (
    glm_resident_dp_terminal_writers as writer,
)
from kitepond.integrations.vllm.glm_resident_dp_kpool import ResidentTerminalMTP
from kitepond.integrations.vllm.glm_resident_dp_terminal_material import (
    ResidentDpAcceptedSource,
)
from kitepond.integrations.vllm.terminal_checkpoint import (
    StockTerminalCheckpointScheduler,
)
from kitepond.models.glm5next.layout import Glm5NextPDLayout

BLOCK = 256
KDA = tuple(f"kda.{i}" for i in range(34))
TAILS = tuple(f"tail.{i}" for i in range(12))


def native_layout():
    mamba = MambaSpec(
        block_size=BLOCK,
        shapes=((6, 24576), (64, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        num_speculative_blocks=3,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        state_alignment=256,
    )
    tail = CircularBufferSpec(
        block_size=8,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    mla = MLAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        state_content_bytes=528,
    )
    indexer = replace(
        mla,
        cache_dtype_str=None,
        head_size=132,
        tokens_per_state=4,
        state_content_bytes=132,
        cache_role=SparseCacheRole.INDEXER,
    )

    groups = []
    for name, spec in (("mla", mla), ("indexer", indexer), ("tail", tail)):
        groups.append(KVCacheGroupSpec([f"{name}.{i}" for i in range(11)], spec))
        groups.append(KVCacheGroupSpec([f"{name}.11"], replace(spec, is_draft=True)))
    groups.append(KVCacheGroupSpec(list(KDA), mamba))
    return KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)


def model_views(cache, config, tables):
    # Each layer has its own backing. KDA conv/recurrent subviews alias the
    # same real Scheduler-group block, exactly as in the native model.
    ctx, native = {}, {}
    for group, block_ids in zip(cache.kv_cache_groups, tables, strict=True):
        spec = group.kv_cache_spec
        count = max(block_ids) + 1
        for name in group.layer_names:
            if isinstance(spec, MambaSpec):
                row = spec.state_content_size_bytes
                packed = torch.zeros((count, 1, 1, row), dtype=torch.uint8)
                conv = (
                    packed.view(count, row)[:, : 6 * 24576 * 2]
                    .view(torch.bfloat16)
                    .view(count, 6, 24576)
                )
                rec = (
                    packed.view(count, row)[:, 6 * 24576 * 2 :]
                    .view(torch.float32)
                    .view(count, 64, 128, 128)
                )
                values = (conv, rec)
            elif isinstance(spec, CircularBufferSpec):
                packed = torch.zeros((count, 2, 8, 128), dtype=torch.bfloat16)
                values = packed
            else:
                width = spec.state_content_size_bytes
                packed = torch.zeros(
                    (count, 1, spec.num_states, width), dtype=torch.uint8
                )
                values = (
                    packed[:, 0]
                    if spec.cache_role is SparseCacheRole.INDEXER
                    else packed
                )
            if isinstance(spec, CircularBufferSpec):
                layer = Glm5NextTailCache.__new__(Glm5NextTailCache)
                torch.nn.Module.__init__(layer)
                layer.kv_cache = values
                layer.kpool_write_positions = None
                layer.kpool_valid_query_rows = None
            else:
                layer = SimpleNamespace(kv_cache=values)
            ctx[name] = layer
            native[name] = packed

    return SimpleNamespace(
        vllm_config=config,
        kv_cache_config=cache,
        kv_caches_by_layer=native,
        compilation_config=SimpleNamespace(static_forward_context=ctx),
        block_tables=SimpleNamespace(cp_size=1),
    )


def source_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "monotonic_ns", lambda: 1)
    cfg = _scheduler(tmp_path).vllm_config
    cache = native_layout()
    scheduler = StockTerminalCheckpointScheduler(
        vllm_config=cfg,
        kv_cache_config=cache,
        block_size=BLOCK,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(cfg),
    )
    # The CPU fixture schedules one terminal prefill. Mark the installed
    # runner's MTP3 geometry after native scheduler initialization.
    cfg.speculative_config = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=3,
        max_num_new_slots_for_drafting=0,
    )
    cfg.additional_config[frames.PROFILE] = {"owner": 2, "boot_id": "D-boot"}
    monkeypatch.setattr(frames, "monotonic_ns", lambda: 1)
    authorized = {}
    owner = writer.ResidentDpTerminalOwner(
        scheduler,
        source_boot_id="D-boot",
        dp_owner=2,
        clock=lambda: 1,
        verify_checkpoint=lambda _, proof: authorized[proof],
    )
    prompt = [i % 61 + 1 for i in range(BOUNDARY)]
    req = Request(
        request_id="r",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    current = identity("r", transfer="forward.return")
    scheduler.add_request(req)
    owner.owner.arm(req, current)
    step = scheduler.schedule()
    initial = counts(scheduler, req)
    scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[33]])
    )
    lease = owner.owner.lease_for("r")
    assert lease is not None and counts(scheduler, req) == [
        [n + 1 for n in group] for group in initial
    ]
    tables = tuple(group.block_ids for group in lease.groups)
    runner = model_views(cache, cfg, tables)
    old = replace(
        current, transfer_id="forward", source_engine_id="P", source_boot_id="P-boot"
    )
    layout = Glm5NextPDLayout(
        "r",
        current.model_fingerprint,
        current.config_fingerprint,
        0,
        current.epoch,
        32,
        32,
        0,
        "decode_ready",
    )
    forward = ingress.GlmDcpPrefillDpDecodeScope(old, layout, "D", "D-boot", 2)
    attempt = ReadyAttempt("r", "forward", current.epoch, "f" * 64)
    regions = tuple((r, str(r + 1) * 64) for r in range(4))
    ready = ingress.GlmDcpPrefillReady(
        attempt,
        tuple(
            ReadyReceipt(attempt, rank, region, 32, 32, 1) for rank, region in regions
        ),
        regions,
    )
    reservation = ingress.GlmDcpPrefillDpDecodeReservation(
        forward, ready, "r", tables, manifest_digest(prompt), "known fixture allocation"
    )
    receiver = ingress.GlmDcpPrefillDpDecode.from_reservation(
        reservation, runner, "D-boot"
    )
    return scheduler, owner, req, lease, runner, receiver, reservation, authorized


class CpuPeer:
    def __init__(self, source):
        self.source = source

    async def fetch(self, *args):
        return await self.source.fetch(*args)

    async def commit(self, *args):
        return await self.source.commit(*args)

    async def abort(self, attempt, pool_id):
        await self.source.abandon()
        return AbortedRankWindows(attempt)

    async def settle(self, proof):
        await self.source.fenced_settlement(proof.attempt, proof.outcome)


async def native_ingress(receiver, reservation, n, monkeypatch, *, start=0):
    transport = CpuTransfer()
    from kitepond.integrations.mooncake.live_receive import mooncake_receive_pool

    source_pool = mooncake_receive_pool(transport, 2)
    target_pool = RegisteredWindowPool(2, lambda _: None, lambda _: None)
    actual = _native_control_worker(1, 0, 2, producer=False)
    actual.engine_id = "D"
    outcomes = []

    @asynccontextmanager
    async def connect(worker, engine, bootstrap, route, **_):
        assert (worker, engine) == (actual, "P")
        ready = reservation.ready
        a = receiver.rank_attempt(
            route, ready.attempt, ready.receipts, dict(ready.enrolled_regions)
        )
        from kitepond.integrations.mooncake.window import TransferWindow
        from kitepond.models.glm5next.live_windows import rank_window_records

        manifest = rank_window_records(
            tuple(("final", part) for part in receiver.manifest(route.rank))
        )

        def pack(window: TransferWindow, payload):
            payload.fill_(0)
            return window.nbytes

        yield CpuPeer(
            NativeRankWindowWriter(
                a,
                manifest,
                transport,
                source_pool,
                destination=("127.0.0.1", 24100, target_pool.pool_id),
                pack=pack,
                release_source=lambda: None,
                timeout=20,
            )
        )

    monkeypatch.setattr(ingress, "connect_glm_window_peer", connect)
    ready = reservation.ready
    for rank in range(start, n):
        route = GlmWindowControlScope(
            "P-boot",
            "D-boot",
            rank,
            bytes([rank + 1]) * 32,
            decode_dp_owner=2,
            forward_abort=True,
        )
        await receiver.receive_ready_rank(
            actual,
            route,
            "http://127.0.0.1:1",
            target_pool,
            ready.attempt,
            ready.receipts,
            dict(ready.enrolled_regions),
            stream=None,
            observe=outcomes.append,
            timeout=20,
        )
    assert outcomes == ["loaded"] * (n - start)
    source_pool.close()
    target_pool.close()


def capture_native(lease, runner, req, receiver, writers):
    # CPU fixture stands in for scheduled GPU writes. The production class
    # takes its actual event, sampler arrays, token sequence and tail stamps.
    kda_group = next(group for group in lease.groups if group.layer_names[0] == KDA[0])
    proof = make_runner(
        lease, list(req.prompt_token_ids) + [33], Fence(), kda_group.block_ids
    )
    samples = proof._frames["r"].gdn_selectors["kda"]
    proof._frames["r"] = replace(
        proof._frames["r"], gdn_selectors={name: samples for name in KDA}
    )
    selected = frames.GlmSelectedDpTerminalRunner.__new__(
        frames.GlmSelectedDpTerminalRunner
    )
    selected.__dict__.update(runner.__dict__)
    selected.__dict__.update(proof.__dict__)
    selected.drop_imported_frontier = lambda _: None
    selected.speculator = ResidentTerminalMTP.__new__(ResidentTerminalMTP)
    selected.speculator.kpool_valid_query_rows = torch.ones(128, dtype=torch.bool)
    selected.extensible_kv_cache = None
    selected.bind_resident_kpool()
    selected.bind_resident_material(receiver, writers, clock=lambda: 1)
    worker = frames.GlmSelectedDpTerminalWorker.__new__(
        frames.GlmSelectedDpTerminalWorker
    )
    worker.model_runner = selected
    assert worker.kitepond_arm_resident_dp_frame(lease.identity, 32)
    selected._resident_kpool.before_step(
        replace(SchedulerOutput.make_empty(), num_scheduled_tokens={"r": 1})
    )
    for group in lease.groups:
        for name in set(group.layer_names).intersection(TAILS):
            layer = runner.compilation_config.static_forward_context[name]
            layer.kpool_write_positions[group.block_ids[0], :2] = torch.tensor([64, 65])
            layer.kv_cache[group.block_ids[0], :, :2].fill_(5)
    for role in KDA:
        conv, rec = runner.compilation_config.static_forward_context[role].kv_cache
        conv[kda_group.block_ids[0]][1:4].fill_(2)
        rec[kda_group.block_ids[1]].fill_(3)
    return worker.kitepond_take_resident_dp_frame(
        lease, 32
    ), selected


def test_real_admitted_source_through_four_native_writer_fences(tmp_path, monkeypatch):
    scheduler, custody, req, lease, runner, rx, res, allowed = source_terminal(
        tmp_path, monkeypatch
    )

    async def actual():
        await native_ingress(rx, res, 3, monkeypatch)
        with pytest.raises(ValueError, match="four completed"):
            rx.admitted_source()
        await native_ingress(rx, res, 4, monkeypatch, start=3)
        work, writers = await worker_for()
        frame, selected = capture_native(lease, runner, req, rx, writers)
        pending = selected._resident_material
        offer = frame.material_offer
        assert offer is not None and len(frame.kpool_stamps) == 12
        with pytest.raises(ValueError, match="exact committed native ingress"):
            ResidentDpAcceptedSource(runner, rx, frame, clock=lambda: 100)
        with pytest.raises(ValueError, match="exact committed native ingress"):
            ResidentDpAcceptedSource(
                runner,
                rx,
                replace(
                    frame,
                    material_offer=None,
                    lease=replace(
                        frame.lease,
                        identity=replace(frame.lease.identity, source_boot_id="old"),
                    ),
                ),
                clock=lambda: 1,
            )
        assert offer.forward_destination_sha256 == res.destination_sha256
        assert offer.lease_sha256 == lease.sha256 and offer.delta_sha256 is None
        allowed[offer] = offer.full_sha256
        permit = custody.owner.begin_reads(lease, offer)
        read = writer.ResidentDpTerminalRead(
            permit, tuple(str(i + 1) * 64 for i in range(4))
        )
        assert not await pending.discard_unopened(replace(lease, nonce="wrong"))
        with pytest.raises(ValueError, match="retained native prefix"):
            await pending.open(
                lease, read, local_tokens=0, local_prefix_sha256="0" * 64
            )
        with pytest.raises(ValueError, match="no longer belongs"):
            await pending.open(
                replace(lease, nonce="wrong"),
                read,
                local_tokens=0,
                local_prefix_sha256=manifest_digest([]),
            )
        acks = await pending.open(
            lease, read, local_tokens=0, local_prefix_sha256=manifest_digest([])
        )
        assert not await pending.discard_unopened(lease)
        for n, attempt in enumerate(acks):
            pool = RegisteredWindowPool(2, lambda _: None, lambda _: None)
            plan = writers._active.material.plans[n]
            scope = writers.routes[n]
            if n == 0:
                # Material uses source state cloned for this one accepted step.
                recurrent_role = next(
                    layer
                    for layer in plan.final.layers
                    if f":{KDA[0]}:" in layer and "recurrent" in layer
                )
                raw = next(
                    part for _, part in plan._parts if part.role == recurrent_role
                )
                before = plan.final.read_chunk(raw)
                runner.compilation_config.static_forward_context[KDA[0]].kv_cache[
                    1
                ].zero_()
                assert before.view(torch.float32).unique().tolist() == [3.0]
                assert torch.equal(before, plan.final.read_chunk(raw))
                # The normalized tail is also frozen. MLA and Indexer remain
                # one retained physical view shared by all four native ranks.
                tail_raw = next(
                    part for _, part in plan._parts if ":tail.0:" in part.role
                )
                accepted = plan.final.read_chunk(tail_raw)
                runner.compilation_config.static_forward_context[
                    "tail.0"
                ].kv_cache.zero_()
                assert torch.equal(accepted, plan.final.read_chunk(tail_raw))
                assert 5.0 in accepted.view(torch.bfloat16).unique().tolist()
                views = plan.final.layers
                assert all(
                    all(
                        other.final.layers[key] is layer for key, layer in views.items()
                    )
                    for other in writers._active.material.plans
                )
            address = ("127.0.0.1", 24000 + n, pool.pool_id)
            for window in plan_windows(plan.manifest()):
                slot = await pool.acquire(5)
                args = {
                    "recipe": window.to_metadata(),
                    "descriptor": slot.descriptor(),
                    "previous_consumed": window.sequence - 1,
                    "destination": list(address),
                }
                result = await signed(
                    work, scope, attempt, "fetch", window.sequence + 1, args
                )
                assert result["descriptor"] == slot.descriptor()
                await pool.release(slot, writes_settled=True)
            last = len(plan_windows(plan.manifest())) - 1
            await signed(
                work, scope, attempt, "commit", last + 2, {"last_sequence": last}
            )
            await signed(work, scope, attempt, "settle", last + 3, {"outcome": "acked"})
            pool.close()
            if n < 3:
                with pytest.raises(ValueError, match="all four"):
                    await pending.retire(read, await writers.proofs(read))
                assert custody.owner.lease_for("r") is lease
        done = await pending.retire(read, await writers.proofs(read))
        assert custody.settle(lease, read=read, attempts=acks, worker_retirement=done)
        assert "r" not in scheduler.requests and not work.engine.registered
        with pytest.raises(ValueError, match="already consumed"):
            pending.capture(frame)
        with pytest.raises(ValueError, match="fresh admitted"):
            selected.bind_resident_material(rx, writers)
        # A second verified forward transaction on the same selected D
        # process permits owner reuse only after original lane retirement.
        prior = res.scope.transfer
        next_scope = replace(
            res.scope,
            transfer=replace(
                prior, request_id="r2", transfer_id="next", epoch=prior.epoch + 1
            ),
            layout=replace(res.scope.layout, request_id="r2", epoch=prior.epoch + 1),
        )
        attempt = replace(
            res.ready.attempt,
            request_id="r2",
            transfer_id="next",
            epoch=prior.epoch + 1,
        )
        next_ready = replace(
            res.ready,
            attempt=attempt,
            receipts=tuple(replace(r, attempt=attempt) for r in res.ready.receipts),
        )
        next_res = replace(
            res, scope=next_scope, ready=next_ready, native_request_id="r2"
        )
        next_rx = ingress.GlmDcpPrefillDpDecode.from_reservation(
            next_res, runner, "D-boot"
        )
        await native_ingress(next_rx, next_res, 4, monkeypatch)
        selected.bind_resident_material(next_rx, writers, clock=lambda: 1)
        assert selected._resident_material is not pending
        with pytest.raises(ValueError, match="no longer"):
            await pending.open(
                lease, read, local_tokens=0, local_prefix_sha256=manifest_digest([])
            )

    asyncio.run(actual())


def test_fence_precedes_source_open_and_expiry_remains_fail_closed(
    tmp_path, monkeypatch
):
    from test_reverse_dp_terminal_writers import fixture

    scheduler, custody, req, source, read = fixture(tmp_path, monkeypatch)
    now = [1]
    monkeypatch.setattr(writer, "monotonic_ns", lambda: now[0])

    async def actual():
        work, writers = await worker_for()

        def expires_in_fence():
            assert writers._active is None and not work.engine.registered
            assert custody.owner.lease_for(req.request_id) is source.lease
            now[0] = source.lease.identity.deadline_monotonic_ns

        with pytest.raises(ValueError, match="expired before its producer event"):
            await writers.begin(replace(source, wait_ready=expires_in_fence), read)
        assert writers._active is None and not work.engine.registered
        assert custody.owner.lease_for(req.request_id) is source.lease
        # The scheduler already gave a permit. Expiry alone cannot drop
        # the pin before the elected writer proves it opened no native lane.
        assert not custody.owner.cancel(source.lease)
        assert req.request_id in scheduler.requests
        unopened = await writers.withdraw_unopened(source.lease, read)
        assert await writers.withdraw_unopened(source.lease, read) == unopened
        with pytest.raises(ValueError, match="original unopened worker proof"):
            custody.settle_unopened(
                source.lease, read=read, worker_proof=replace(unopened, dp_owner=0)
            )
        assert req.request_id in scheduler.requests
        assert custody.settle_unopened(source.lease, read=read, worker_proof=unopened)
        assert req.request_id not in scheduler.requests and not work.engine.registered
        now[0] = 1
        with pytest.raises(ValueError, match="stale"):
            await writers.begin(source, read)

    asyncio.run(actual())
