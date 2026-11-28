# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import asdict, replace
from time import monotonic_ns

import pytest
from test_reverse_native_control import engine_for, http_client, make_scheduler, post
from vllm import SamplingParams
from vllm.v1.request import Request, RequestStatus

from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.integrations.vllm import glm_tp_return_native as native
from kitepond.integrations.vllm import glm_tp_return_scheduler as roles
from kitepond.integrations.vllm.checkpoint import CheckpointReadReceipt
from kitepond.integrations.vllm.glm_mixed_forward_control import (
    TP_PREFILL_PARAM,
    GlmResidentPrefillCommand,
)
from kitepond.integrations.vllm.glm_reverse_terminal_control import seal_terminal
from kitepond.integrations.vllm.glm_tp_return_wire import (
    GlmMixedTerminalOffer,
    GlmMixedTerminalRead,
    release_body,
    seal_origin,
)
from kitepond.integrations.vllm.terminal_checkpoint import (
    TerminalPinLease,
    TerminalReadPermit,
    TerminalTransferIdentity,
)
from kitepond.models.glm5next.fingerprint import config_fingerprint


class ParkedWorkers:
    """The CPU seam supplies the accelerator rank replies, not native allocator state."""

    destinations = tuple(str(i + 1) * 64 for i in range(4))

    def __init__(self):
        self.rows = []
        self.retire = []
        self.prepares = []
        self.active = None

    def __call__(self, name, timeout, args, kwargs):
        self.retire += [args] if name == roles.RETIRE_RETURN else []
        if name == roles.PREPARE_RETURN:
            (reservation,) = args
            assert type(reservation) is native.GlmResidentTpReturnReservation
            self.prepares.append(reservation)
            return list(enumerate(self.destinations))
        if name == roles.START_RETURN:
            self.active = args
            return [None] * 4
        if name == roles.POLL_RETURN:
            assert self.active[0] == args[0]
            return self.rows
        if name == "kitepond_retire_resident_tp_prefill":
            # No P producer writes ran before cancel. Only the receiving
            # destination was prepared.
            return [False] * 4
        if name == roles.RETIRE_RETURN:
            if not hasattr(self, "few"):
                return [True] * 4
            return [True] * 3 if self.few else [True] * 4
        raise AssertionError(name)


def typed_request(relay, cfg, *, epoch=3, src_boot="D-boot", lease_nonce="valid"):
    tokens = [1 + k % 61 for k in range(4101)]
    boundary = 4099
    deadline = monotonic_ns() + 55_000_000_000
    ident = TerminalTransferIdentity(
        "d",
        "flow.return",
        epoch,
        relay.decode_engine_id,
        src_boot,
        "b" * 64,
        config_fingerprint(cfg.model_config.hf_text_config.to_dict()),
        deadline,
    )
    source = GlmMixedTerminalOffer(
        TerminalPinLease(
            ident,
            12,
            boundary,
            boundary + 1,
            manifest_digest(tokens[:boundary]),
            tokens[boundary],
            (),
            lease_nonce,
        ),
        "d" * 64,
        "e" * 64,
        manifest_digest(tokens[:4096]),
    )
    command = GlmResidentPrefillCommand(
        "p-warm",
        "d-next",
        "flow-next",
        epoch + 1,
        len(tokens),
        manifest_digest(tokens),
        deadline,
    )
    req = Request(
        request_id=command.prefill_request_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
        pooling_params=None,
    )
    req.kv_transfer_params = {
        TP_PREFILL_PARAM: relay.seal_prefill("admit", command),
        "do_remote_decode": True,
        "transfer_id": command.transfer_id,
    }
    return req, source, command


def typed_window(source, hosts):
    permit = TerminalReadPermit(source.lease.sha256, source.full_sha256)
    read = GlmMixedTerminalRead(permit, 0, manifest_digest([]), tuple(hosts))
    ident = source.lease.identity
    attempts = tuple(
        RankWindowAttempt(
            ident.request_id,
            ident.transfer_id,
            ident.epoch,
            rank,
            ident.source_boot_id,
            permit.sha256,
            host,
            str(rank + 5) * 64,
        )
        for rank, host in enumerate(hosts)
    )
    return read, attempts


async def activate(client, relay, request, source, command, scheduler):
    async def control(operation, body):
        return await post(client, operation, seal_terminal(relay, operation, body))

    payload = {
        "command": asdict(command),
        "source_proof": seal_origin(relay, "source", asdict(source)),
        "use_prefix": False,
    }
    bad = {**payload, "source_proof": {**payload["source_proof"], "mac": "0" * 64}}
    assert (await control("terminal-arm", bad)).status_code == 502
    assert scheduler.native_return.pending is None
    older = replace(
        source,
        lease=replace(source.lease, identity=replace(source.lease.identity, epoch=2)),
    )
    assert (
        await control(
            "terminal-arm",
            {**payload, "source_proof": seal_origin(relay, "source", asdict(older))},
        )
    ).status_code == 502
    wrong_model = replace(
        source,
        lease=replace(
            source.lease,
            identity=replace(
                source.lease.identity,
                model_fingerprint="f" * 64,
            ),
        ),
    )
    wrong = {
        **payload,
        "source_proof": seal_origin(relay, "source", asdict(wrong_model)),
    }
    assert (await control("terminal-arm", wrong)).status_code == 502
    expired = replace(
        source,
        lease=replace(
            source.lease,
            identity=replace(
                source.lease.identity,
                deadline_monotonic_ns=monotonic_ns() - 1,
            ),
        ),
    )
    rollback = {
        **payload,
        "source_proof": seal_origin(relay, "source", asdict(expired)),
    }
    assert (await control("terminal-arm", rollback)).status_code == 502
    assert (await control("terminal-arm", payload)).json() == {"armed": True}
    assert (await control("terminal-prepare", {})).json() == {"destinations": None}

    scheduler.add_request(request)
    assert len(request.prompt_token_ids) == 4100  # Native Mooncake withheld last token.
    plan = scheduler.schedule()
    assert request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id not in plan.num_scheduled_tokens
    tracked = scheduler.native_return.pending
    assert tracked.reservation is not None
    return control, tracked


def test_signed_parked_p_needs_its_four_receipts_and_exact_native_d_release(
    tmp_path, monkeypatch
):
    scheduler, relay = make_scheduler(
        tmp_path, monkeypatch, role="prefill", p_warm=True
    )
    workers = ParkedWorkers()
    core = engine_for(scheduler, on_call=workers)
    http, _ = http_client(core, monkeypatch, role="prefill")
    request, source, command = typed_request(relay, scheduler.vllm_config)

    async def run():
        async with http:
            control, pending = await activate(
                http, relay, request, source, command, scheduler
            )
            if pending.reservation is None:
                raise AssertionError("No privately held native P pages")
            table = pending.reservation.block_ids
            from kitepond.integrations.vllm.glm_tp_return_pages import (
                NativeTpPrefixHold,
            )
            from kitepond.models.glm5next.layout import Glm5NextPDLayout

            groups = scheduler.kv_cache_manager.get_blocks(request.request_id).blocks
            native = {
                page.block_id: page
                for group in groups
                for page in group
                if not page.is_null
            }
            refcounts = {page_id: page.ref_cnt for page_id, page in native.items()}
            layout = Glm5NextPDLayout(
                "cold", "b" * 64, "c" * 64, 0, 3, 4096, 4096, 0, "decode_ready"
            )
            hold = NativeTpPrefixHold(
                scheduler.kv_cache_manager,
                request.request_id,
                layout,
                source.prefix_4096_sha256,
                command.deadline_monotonic_ns,
            )
            assert hold.prefix.block_ids == table
            assert all(
                page.ref_cnt == refcounts[page_id] + 1
                for page_id, page in native.items()
            )
            hold.release()
            assert all(
                page.ref_cnt == refcounts[page_id] for page_id, page in native.items()
            )
            ready = await control("terminal-prepare", {})
            assert tuple(ready.json()["destinations"]) == workers.destinations
            read, attempts = typed_window(source, workers.destinations)
            malformed = (replace(attempts[0], epoch=2), *attempts[1:])
            assert (
                await control(
                    "terminal-start",
                    {"read": asdict(read), "attempts": [asdict(x) for x in malformed]},
                )
            ).status_code == 502
            assert workers.active is None and pending.read is None
            start = await control(
                "terminal-start",
                {"read": asdict(read), "attempts": [asdict(x) for x in attempts]},
            )
            assert (
                start.json() == {"submitted": True}
                and workers.active[0] is pending.reservation
            )

            local = [
                (CheckpointReadReceipt(read.permit.sha256, rank, "acked", 0), 0, 1088)
                for rank in range(4)
            ]
            matched = release_body(source.lease, read, attempts, ("acked",) * 4)
            proof = seal_origin(relay, "release", matched)
            workers.rows[:] = local[:3] + [None]
            incomplete = await control("terminal-publish", {"release_proof": proof})
            assert incomplete.json() == {"loaded": False, "ledger": None}
            assert not pending.published and scheduler.native_return._live_pages()
            assert scheduler.native_return.pending.reservation.block_ids == table
            assert not workers.retire

            workers.rows[:] = local
            wrong = seal_origin(
                relay, "release", {**matched, "permit_sha256": "a" * 64}
            )
            bad = await control("terminal-publish", {"release_proof": wrong})
            assert bad.status_code == 502 and scheduler.native_return._live_pages()
            forged = await control(
                "terminal-publish", {"release_proof": {**proof, "mac": "f" * 64}}
            )
            assert forged.status_code == 502 and not workers.retire

            workers.few = True
            short = await control("terminal-publish", {"release_proof": proof})
            assert short.status_code == 502 and not pending.published
            assert scheduler.native_return._live_pages()
            workers.few = False
            success = await control("terminal-publish", {"release_proof": proof})
            assert success.status_code == 200 and success.json()["loaded"]
            assert success.json()["ledger"]["wire_bytes"] == 4352
            assert success.json()["ledger"]["imported"] == 4099
            assert pending.published
            next_plan = scheduler.schedule()
            assert next_plan.num_scheduled_tokens == {request.request_id: 1}
            assert scheduler.native_return.ledger["first_native_read"] == (4099, 1)
            assert (
                await control("terminal-publish", {"release_proof": proof})
            ).status_code == 502
            print(
                "NATIVE_P_WARM_FAULT three_rank_acks keeps_pages=true wrong_D_release keeps_pages=true partial_retirement keeps_pages=true scheduler_ready_after_four=true"
            )

    asyncio.run(run())


def test_p_cancel_before_open_only_retires_native_unused_destination(
    tmp_path, monkeypatch
):
    scheduler, relay = make_scheduler(
        tmp_path, monkeypatch, role="prefill", p_warm=True
    )
    workers = ParkedWorkers()
    core = engine_for(scheduler, on_call=workers)
    http, _ = http_client(core, monkeypatch, role="prefill")
    request, source, command = typed_request(relay, scheduler.vllm_config)

    async def run():
        async with http:
            control, pending = await activate(
                http, relay, request, source, command, scheduler
            )
            assert (await control("terminal-prepare", {})).status_code == 200
            assert pending.prepare_started and pending.read is None
            cancelled = await control(
                "terminal-cancel", {"request_id": request.request_id}
            )
            assert cancelled.json() == {"cancelled": True, "awaiting_fence": False}
            assert request.request_id not in scheduler.requests
            assert scheduler.native_return.pending is None
            assert workers.active is None and len(workers.retire) == 1
            print(
                "NATIVE_P_WARM_FAULT cancel_before_native_open no_source_reads=true native_destination_released=true"
            )

    asyncio.run(run())


def test_native_tp_tiles_cow_then_delta_scatter_and_tail_seed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch
    from test_reverse_dp_terminal_writers import CpuTransfer
    from test_reverse_native_material import CpuPeer, native_layout
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        MambaSpec,
        SparseCacheRole,
    )

    from kitepond.integrations.mooncake.live_receive import (
        NativeRankWindowWriter,
        mooncake_receive_pool,
    )
    from kitepond.integrations.mooncake.window import RegisteredWindowPool
    from kitepond.integrations.vllm.glm_resident_tp_prefill import (
        bind_resident_tp_terminal_destination,
    )
    from kitepond.integrations.vllm.glm_resident_tp_return import (
        GlmResidentTpTerminalDestination,
    )
    from kitepond.integrations.vllm.glm_tp_return_pages import copy_native_tp_prefix
    from kitepond.integrations.vllm.glm_tp_return_wire import reverse_routes
    from kitepond.models.glm5next.cold_restore import _indexer_rows
    from kitepond.models.glm5next.import_recipe import part_identity
    from kitepond.models.glm5next.layout import CacheRole, Glm5NextPDLayout

    scheduler, relay = make_scheduler(
        tmp_path, monkeypatch, role="prefill", p_warm=True
    )
    config = scheduler.vllm_config
    config.cache_config.kv_cache_layout = "BLHNC"
    cache = native_layout()
    cache.kv_cache_layout = "BLHNC"
    cache.num_blocks = 12
    layers, by_layer, stamps = {}, {}, {}
    source_ids, dest_ids = [], []
    for group in cache.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            source_ids.append((1, 2, 3, 4))
            dest_ids.append((6, 7, 8, 9))
        elif isinstance(spec, CircularBufferSpec):
            source_ids.append((1,))
            dest_ids.append((6,))
        else:
            group.kv_cache_spec = spec = replace(spec, dcp_sharded=True)
            source_ids.append((1, 2, 3, 4, 5))
            dest_ids.append((6, 7, 8, 9, 10))
        for name in group.layer_names:
            if isinstance(spec, MambaSpec):
                native_state = (
                    torch.zeros(12, 6, 6144, dtype=torch.bfloat16),
                    torch.zeros(12, 16, 128, 128, dtype=torch.float32),
                )
            elif isinstance(spec, CircularBufferSpec):
                native_state = torch.zeros(12, 2, 8, 128, dtype=torch.bfloat16)
                stamps[name] = torch.full((12, 8), -1, dtype=torch.int32)
            else:
                native_state = torch.zeros(
                    12,
                    1,
                    spec.num_states,
                    spec.state_content_size_bytes,
                    dtype=torch.uint8,
                )
                by_layer[name] = native_state
                if spec.cache_role is SparseCacheRole.INDEXER:
                    # Deliberately use multiple kernel tiles per native manager block.
                    native_state = native_state.view(
                        12 * (spec.num_states // 32), 32, 132
                    )
            layers[name] = SimpleNamespace(
                kv_cache=native_state, is_draft_layer=spec.is_draft
            )

    runner = SimpleNamespace(
        vllm_config=config,
        kv_cache_config=cache,
        block_tables=SimpleNamespace(cp_rank=0, cp_size=4, cp_interleave=4),
        kv_caches_by_layer=by_layer,
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    source_ids, dest_ids = tuple(source_ids), tuple(dest_ids)
    origin = Glm5NextPDLayout(
        "cold", "b" * 64, "c" * 64, 0, 3, 4096, 4096, 0, "decode_ready"
    )
    final = replace(
        origin,
        request_id="d",
        producer_owner=2,
        target_valid_tokens=4099,
        draft_valid_tokens=4099,
    )
    scope = reverse_routes(relay)[0]
    source = bind_resident_tp_terminal_destination(
        runner, origin, 0, source_ids, stamps
    )
    destination = GlmResidentTpTerminalDestination(
        runner,
        final,
        scope,
        dest_ids,
        stamps,
        request_id="p-warm",
        transfer_id="flow.return",
        engine_id="P",
        boot_id="P-boot",
        local_tokens=4096,
        local_prefix_sha256="a" * 64,
    )
    for part in source.manifest():
        if part_identity(part.role).cache_role is CacheRole.INDEXER:
            layer, (pages, _, rows) = source._select(part)
            keys, scales, indices = _indexer_rows(layer, pages, rows)
            keys[indices] = 17
            scales[indices] = 99
    before = {
        part.role: source.read_chunk(part)
        for part in source.manifest()
        if part_identity(part.role).cache_role is CacheRole.INDEXER
    }
    copied = copy_native_tp_prefix(source, destination.plan.final)
    assert copied > 0
    for part in source.manifest():
        if part.role in before:
            assert torch.equal(source.read_chunk(part), before[part.role])
            assert torch.equal(
                destination.plan.final.read_chunk(part), before[part.role]
            )
    with pytest.raises(ValueError, match="disjoint"):
        copy_native_tp_prefix(source, source)

    attempt = RankWindowAttempt(
        "d",
        "flow.return",
        3,
        0,
        "D-boot",
        "a" * 64,
        destination.sha256,
        manifest_digest(destination.plan.manifest()),
    )
    wire = CpuTransfer()

    async def run():
        source_pool = mooncake_receive_pool(wire, 2)
        receiver_pool = RegisteredWindowPool(2, lambda _: None, lambda _: None)

        def pack(window, payload):
            payload.fill_(0)
            return window.nbytes

        sender = NativeRankWindowWriter(
            attempt,
            destination.plan.manifest(),
            wire,
            source_pool,
            destination=("127.0.0.1", 31000, receiver_pool.pool_id),
            pack=pack,
            release_source=lambda: None,
            timeout=10,
        )
        scopes = []
        initially_registered = dict(wire.registered)
        with pytest.raises(ValueError, match="admitted native destination"):
            await destination.receive(
                replace(attempt, epoch=2),
                receiver_pool,
                CpuPeer(sender),
                scopes.append,
                timeout=10,
            )
        assert not scopes and not wire.writes
        assert wire.registered == initially_registered
        await destination.receive(
            attempt, receiver_pool, CpuPeer(sender), scopes.append, timeout=10
        )
        assert scopes == ["loaded"] and sender._fenced_settlement.outcome == "acked"
        for stamp in stamps.values():
            assert stamp[6].tolist() == [4096, 4097, 4098, -1, -1, -1, -1, -1]
            assert stamp[1].tolist() == [-1] * 8
        for part in source.manifest():
            if part.role in before:
                assert torch.equal(
                    destination.plan.final.read_chunk(part), before[part.role]
                )
        source_pool.close()
        receiver_pool.close()
        print(
            "NATIVE_P_WARM_PACK native_tiled_indexer_cow bytes_preserved=true delta_readback=true tail_stamps=12"
        )

    asyncio.run(run())
