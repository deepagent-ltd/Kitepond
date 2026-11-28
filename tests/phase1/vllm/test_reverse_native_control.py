# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace
from json import dumps
from time import monotonic_ns
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from test_reverse_dp_resident_terminal import _scheduler
from vllm import SamplingParams
from vllm.config import KVTransferConfig, VllmConfig
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import AsyncMPClient, DPLBAsyncMPClient
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from kitepond.core.readiness import ReadyAttempt, ReadyReceipt
from kitepond.integrations.mooncake.window import manifest_digest
from kitepond.integrations.vllm import glm_dp_decode_ingress as decode
from kitepond.integrations.vllm import glm_resident_tp_launch as prefill
from kitepond.integrations.vllm.cold_prefill_http import TOKEN_ENV
from kitepond.integrations.vllm.glm_dcp_prefill_dp_decode import (
    GlmDcpPrefillDpDecodeScope,
)
from kitepond.integrations.vllm.glm_k0_routes import K0_CONFIG
from kitepond.integrations.vllm.glm_mixed_forward_control import (
    NAMESPACE,
    PREFILL_NAMESPACE,
    TP_PREFILL_PARAM,
    GlmMixedForwardControl,
    GlmResidentPrefillCommand,
    GlmResidentPrefillOffer,
    GlmResidentRankReady,
)
from kitepond.integrations.vllm.glm_resident_tp_http import (
    CONTROL_PATH,
    resident_tp_control,
)
from kitepond.integrations.vllm.terminal_checkpoint import TerminalTransferIdentity
from kitepond.models.glm5next.layout import Glm5NextPDLayout

TOKEN = "9" * 64
PROMPT = tuple(i % 61 + 1 for i in range(33))


def relay_file(tmp_path):
    target = tmp_path / "native-control.json"
    target.write_text(
        dumps(
            {
                "schema": NAMESPACE,
                "prefill_engine_id": "P",
                "prefill_boot_id": "P-boot",
                "decode_engine_id": "D_dp2",
                "decode_boot_id": "D-boot",
                "decode_dp_owner": 2,
                "rank_keys": [str(index + 1) * 64 for index in range(4)],
                "key": "a" * 64,
                "bootstrap_address": "http://127.0.0.1:31000",
                "timeout": 10,
            }
        )
    )
    target.chmod(0o600)
    return target, GlmMixedForwardControl.from_file(str(target))


def sign_ranks(relay, scope, ready, prompt_sha):
    return tuple(
        GlmResidentRankReady.from_fenced_source(
            route,
            scope,
            ReadyReceipt(
                ready,
                route.rank,
                str(route.rank + 1) * 64,
                scope.layout.target_valid_tokens,
                scope.layout.draft_valid_tokens,
                monotonic_ns(),
            ),
            str(route.rank + 5) * 64,
            prompt_sha,
        )
        for route in relay.routes
    )


def signed_offer(relay, *, transfer="hop", expiry=None):
    deadline = monotonic_ns() + 45_000_000_000 if expiry is None else expiry
    identity = TerminalTransferIdentity(
        "p", transfer, 1, "P", "P-boot", "b" * 64, "c" * 64, deadline
    )
    layout = Glm5NextPDLayout("p", "b" * 64, "c" * 64, 0, 1, 32, 32, 0, "decode_ready")
    scope = GlmDcpPrefillDpDecodeScope(identity, layout, "D_dp2", "D-boot", 2)
    ready = ReadyAttempt("p", transfer, 1, "d" * 64)
    prompt_sha = manifest_digest(PROMPT)
    return GlmResidentPrefillOffer(
        scope, sign_ranks(relay, scope, ready, prompt_sha), "d", prompt_sha
    )


def engine_for(scheduler, *, on_call):
    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.async_scheduling = False
    core.batch_queue = None
    core.model_executor = SimpleNamespace(
        supports_timed_collective_rpc=True,
        collective_rpc=on_call,
    )
    core._configure_synchronous_step_callback()
    core._bind_owner_worker_controls()
    return core


def http_client(core, monkeypatch, *, role):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    cfg = core.scheduler.vllm_config
    client_cls = DPLBAsyncMPClient if role == "decode" else AsyncMPClient
    client = client_cls.__new__(client_cls)
    client.vllm_config = cfg
    calls = []
    if role == "decode":
        client.engine_ranks_managed = list(range(4))
        client.core_engines = [rank.to_bytes(2, "little") for rank in range(4)]

        async def wire(utility, namespace, op, payload, *, engine):
            assert utility == "kv_connector_control"
            calls.append((namespace, op, engine))
            return core.kv_connector_control(namespace, op, payload)

        client._call_utility_async = wire
    else:

        async def wire(namespace, op, payload):
            calls.append((namespace, op, None))
            return core.kv_connector_control(namespace, op, payload)

        client.kv_connector_control_async = wire

    app = FastAPI()
    app.state.engine_client = SimpleNamespace(engine_core=client)
    app.middleware("http")(resident_tp_control)

    @app.get("/normal")
    async def normal():
        return {"normal": True}

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 31235))
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1"), calls


async def post(client, op, body, *, bearer=TOKEN):
    return await client.post(
        CONTROL_PATH,
        json={"operation": op, "payload": body},
        headers={"Authorization": f"Bearer {bearer}"},
    )


def make_scheduler(tmp_path, monkeypatch, *, role, p_warm=False):
    stock = _scheduler(tmp_path)
    cfg = stock.vllm_config
    file, relay = relay_file(tmp_path)
    # CPU model contains neither real GLM weights nor an MTP GPU speculator.
    # Assert the checked profile using the real installed config and scheduler.
    monkeypatch.setattr(VllmConfig, "num_speculative_tokens", property(lambda _: 3))
    parallel = cfg.parallel_config
    expected = prefill.GlmResidentTpPrefillScheduler
    connector = prefill.GlmResidentTpPrefillMooncakeConnector
    if role == "decode":
        expected = decode.GlmDpDecodeIngressScheduler
        connector = decode.GlmDpDecodeIngressMooncakeConnector
        cfg.additional_config[decode.INGRESS_PARAM] = {
            "decode_engine_id": "D",
            "decode_boot_id": "D-boot",
            "decode_dp_owner": 2,
            "relay_file": str(file),
        }
        engine_id, kv_role, extra = "D_dp2", "kv_consumer", {}
    else:
        parallel.tensor_parallel_size = parallel.decode_context_parallel_size = 4
        parallel.cp_kv_cache_interleave_size = 4
        parallel.data_parallel_size = parallel.data_parallel_size_local = 1
        parallel.data_parallel_rank = parallel.data_parallel_index = 0
        cfg.additional_config.update(
            {
                TP_PREFILL_PARAM: {"relay_file": str(file), "decode_host": "127.0.0.1"},
                K0_CONFIG: {"model_sha256": "b" * 64},
            }
        )
        # P profile inspects the method; the native CPU scheduler creation
        # sees no speculator to initialize, as on the D fixture.
        original = prefill._Profile.from_config.__func__

        def profile(cls, cfg):
            prior = cfg.speculative_config
            cfg.speculative_config = SimpleNamespace(method="mtp")
            try:
                return original(cls, cfg)
            finally:
                cfg.speculative_config = prior

        monkeypatch.setattr(prefill._Profile, "from_config", classmethod(profile))
        if p_warm:
            cfg.additional_config[TP_PREFILL_PARAM]["decode_bootstrap"] = (
                "http://127.0.0.1:31100"
            )
            cfg.scheduler_config.max_model_len = 4608
            cfg.scheduler_config.max_num_batched_tokens = 4160
        engine_id, kv_role = "P", "kv_both" if p_warm else "kv_producer"
        extra = {"bootstrap_server_address": "127.0.0.1:31000"}

    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector=connector.__name__,
        kv_connector_module_path=connector.__module__,
        kv_role=kv_role,
        engine_id=engine_id,
        kv_connector_extra_config=extra,
        kv_load_failure_policy="fail",
    )
    cache = stock.kv_cache_manager.kv_cache_config
    if role == "prefill":
        # Native Mooncake truncates the withheld prefill token only with a
        # recurrent group. Give the actual scheduler the GLM-like group ABI.
        from test_reverse_native_material import native_layout

        cache = native_layout()
        cache.hash_block_size = 16
        if p_warm:
            cache.num_blocks = 256
            cfg.cache_config.num_gpu_blocks = cache.num_blocks
    return expected(
        vllm_config=cfg,
        kv_cache_config=cache,
        structured_output_manager=StructuredOutputManager(cfg),
        log_stats=False,
        block_size=256 if role == "prefill" else 16,
    ), relay


def test_decode_http_uses_only_one_selected_core_and_holds_failed_open(
    tmp_path, monkeypatch
):
    scheduler, relay = make_scheduler(tmp_path, monkeypatch, role="decode")
    trace = []

    def worker(name, timeout, args, kwargs):
        trace.append((name, args[0].destination_sha256))
        if name == decode._START_METHOD:
            raise TimeoutError("CPU fixture lost actual worker start reply")
        return [None]

    core = engine_for(scheduler, on_call=worker)
    client, calls = http_client(core, monkeypatch, role="decode")

    async def actual():
        async with client:
            assert (await client.get("/normal")).json() == {"normal": True}
            offer = signed_offer(relay)
            envelope = relay.seal("arm", offer)
            assert (
                await post(client, "reserve", envelope, bearer="0" * 64)
            ).status_code == 401
            assert (await post(client, "ready", envelope)).status_code == 400
            foreign = replace(
                relay,
                routes=tuple(
                    replace(r, decode_boot_id="prior-D") for r in relay.routes
                ),
            )
            assert (
                await post(client, "arm", foreign.seal("arm", offer))
            ).status_code == 502
            assert scheduler.mixed_ingress is None
            assert (await post(client, "reserve", envelope)).status_code == 502
            opened = await post(client, "reserve", relay.seal("reserve", offer))
            assert opened.status_code == 200
            nonce = opened.json()["nonce"]
            assert opened.json()["decode_dp_owner"] == 2
            assert (await post(client, "arm", envelope)).json()["nonce"] == nonce
            req = Request(
                request_id="d-1234abcd",
                prompt_token_ids=list(PROMPT),
                sampling_params=SamplingParams(max_tokens=1),
                pooling_params=None,
            )
            req.kv_transfer_params = {decode.INGRESS_PARAM: "foreign"}
            with pytest.raises(ValueError, match="armed native"):
                scheduler.add_request(req)
            assert req.request_id not in scheduler.requests
            req.kv_transfer_params = {decode.INGRESS_PARAM: nonce}
            scheduler.add_request(req)
            plan = scheduler.schedule()
            active = scheduler.mixed_ingress
            assert req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            assert req.request_id not in plan.num_scheduled_tokens
            state = (
                await post(client, "reservation", relay.seal("reservation", offer))
            ).json()
            destination = state["reservation_sha256"]
            assert destination == active.reservation.destination_sha256
            wrong = await post(client, "start", relay.seal("start", offer, "e" * 64))
            assert wrong.status_code == 502 and not trace
            fault = await post(client, "start", relay.seal("start", offer, destination))
            assert fault.status_code == 504 and active.submitted
            assert req.request_id in scheduler.requests and active.reservation.block_ids
            repeat = await post(
                client, "start", relay.seal("start", offer, destination)
            )
            assert repeat.status_code == 502 and len(trace) == 1
            cancel = await post(client, "cancel", relay.seal("cancel", offer))
            assert cancel.json() == {"cancelled": True, "awaiting_fence": True}
            assert (
                req.request_id in scheduler.requests
                and scheduler.mixed_ingress is active
            )
            assert {target for _, _, target in calls} == {b"\x02\x00"}
            print("NATIVE_D_FAULT after_start_rpc_ambiguous park=true cancel_wait=true")

    asyncio.run(actual())


def test_prefill_signed_four_native_receipts_are_required(tmp_path, monkeypatch):
    scheduler, relay = make_scheduler(tmp_path, monkeypatch, role="prefill")
    issued = []
    trace = []

    def worker(name, timeout, args, kwargs):
        trace.append(name)
        assert name == prefill._PREPARE
        return list(issued)

    core = engine_for(scheduler, on_call=worker)
    client, calls = http_client(core, monkeypatch, role="prefill")

    async def actual():
        tokens = [i % 61 + 1 for i in range(4097)]
        command = GlmResidentPrefillCommand(
            "p",
            "d",
            "forward",
            1,
            len(tokens),
            manifest_digest(tokens),
            monotonic_ns() + 45_000_000_000,
        )
        request = Request(
            request_id="p",
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            pooling_params=None,
        )
        request.kv_transfer_params = {
            TP_PREFILL_PARAM: relay.seal_prefill("admit", command),
            "do_remote_decode": True,
            "transfer_id": "forward",
        }
        scheduler.add_request(request)
        payload = relay.seal_prefill("ready", command)
        async with client:
            assert (await post(client, "ready", payload)).json() == {"arm": None}
            assert not trace
            pending = scheduler._active
            scheduler.complete_native_prefill(request, True)
            rows = sign_ranks(
                relay, pending.scope, pending.ticket.attempt, command.prompt_sha256
            )
            issued[:] = rows[:3]
            assert (await post(client, "ready", payload)).status_code == 502
            assert scheduler._active.offer is None
            issued[:] = [*rows[:3], replace(rows[3], mac="0" * 64)]
            assert (await post(client, "ready", payload)).status_code == 502
            assert scheduler._active.offer is None
            issued[:] = [rows[2], rows[0], rows[3], rows[1]]
            done = await post(client, "ready", payload)
            assert done.status_code == 200
            arm = done.json()["arm"]
            offer, ready, _ = relay.open("arm", arm)
            assert ready.attempt == pending.ticket.attempt
            assert tuple(row.receipt.rank for row in offer.ranks) == (0, 1, 2, 3)
            assert (await post(client, "ready", payload)).json()["arm"] == arm
            assert {namespace for namespace, _, _ in calls} == {PREFILL_NAMESPACE}
            assert len(trace) == 3
            print(
                "NATIVE_P_FAULT before_four_fences no_ready=true foreign_rank no_ready=true"
            )

    asyncio.run(actual())


def test_decode_terminal_cancel_withdraw_and_release_use_same_native_permit(
    tmp_path, monkeypatch
):
    from vllm.v1.outputs import ModelRunnerOutput

    from kitepond.integrations.mooncake.live_receive import (
        FencedRankWindows,
        RankWindowAttempt,
    )
    from kitepond.integrations.vllm import glm_resident_dp_terminal_frames as frames
    from kitepond.integrations.vllm import glm_reverse_terminal_control as terminal
    from kitepond.integrations.vllm.glm_resident_dp_terminal_material import (
        ResidentDpTerminalOffer,
    )
    from kitepond.integrations.vllm.glm_resident_dp_terminal_writers import (
        ResidentDpTerminalRetirement,
        ResidentDpUnopenedRead,
    )

    scheduler, relay = make_scheduler(tmp_path, monkeypatch, role="decode")
    cfg = scheduler.vllm_config
    cfg.additional_config[frames.PROFILE] = {"owner": 2, "boot_id": "D-boot"}
    # No GPU MTP process exists in this fixture. Initialize its real
    # Core owner using the topology/profile guard, then service native
    # scheduler requests with the already initialized CPU cache.
    cfg.speculative_config = SimpleNamespace(
        method="mtp", num_speculative_tokens=3, max_num_new_slots_for_drafting=0
    )
    reverse = terminal.ReverseTerminalControl(scheduler, relay, scheduler._mixed_worker)
    scheduler._terminal_control = reverse
    observed = []
    original = {}

    def worker(name, timeout, args, kwargs):
        observed.append(name)
        if name == terminal._OPEN:
            lease, read = args[:2]
            original["read"] = read
            if lease.identity.request_id == "next":
                original["attempts"] = tuple(
                    RankWindowAttempt(
                        lease.identity.request_id,
                        lease.identity.transfer_id,
                        lease.identity.epoch,
                        rank,
                        lease.identity.source_boot_id,
                        read.permit.sha256,
                        destination,
                        str(rank + 5) * 64,
                    )
                    for rank, destination in enumerate(read.destinations)
                )
                return [original["attempts"]]
            raise TimeoutError("CPU fixture timeout before the producer opens a rank")
        if name == terminal._REPORT:
            if original.get("reported_lanes", 0) < 4:
                return [None]
            attempts = original["attempts"]
            return [
                ResidentDpTerminalRetirement(
                    args[0],
                    attempts,
                    tuple(FencedRankWindows(x, "acked") for x in attempts),
                )
            ]
        if name == terminal._STOP:
            assert args[0] == original["read"]
            return [False]
        if name == terminal._WITHDRAW:
            source, active = args
            assert active == original["read"]
            proof = ResidentDpUnopenedRead(active, source.sha256, "D_dp2", "D-boot", 2)
            if len([name for name in observed if name == terminal._WITHDRAW]) == 1:
                proof = replace(proof, dp_owner=3)
            return [proof]
        raise AssertionError(name)

    core = engine_for(scheduler, on_call=worker)
    client, calls = http_client(core, monkeypatch, role="decode")
    request = Request(
        request_id="term",
        prompt_token_ids=list(PROMPT),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    identity = TerminalTransferIdentity(
        "term",
        "ret.return",
        2,
        "D_dp2",
        "D-boot",
        "b" * 64,
        "c" * 64,
        monotonic_ns() + 45_000_000_000,
    )
    scheduler.add_request(request)
    reverse._custody.owner.arm(request, identity)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=["term"], sampled_token_ids=[[33]])
    )
    lease = reverse._custody.owner.lease_for("term")
    assert lease is not None
    # A sealed material test exercises actual sender-loop events separately.
    # This HTTP/IPC seam substitutes only its GPU-built frame and replies.
    reverse._frame = SimpleNamespace(
        lease=lease,
        visible=tuple(PROMPT) + (33,),
        material_offer=ResidentDpTerminalOffer(lease.sha256, "d" * 64, "e" * 64, None),
    )

    async def actual():
        async with client:
            native = {"lease_sha256": lease.sha256}
            operation = "terminal-open"
            body = {
                **native,
                "local_tokens": 0,
                "prefix_sha256": manifest_digest([]),
                "destinations": [str(i + 1) * 64 for i in range(4)],
            }
            messages = {
                op: terminal.seal_terminal(relay, op, native)
                for op in (
                    "terminal-status",
                    "terminal-publish",
                    "terminal-cancel",
                    "terminal-release",
                )
            }
            assert (
                await post(client, "terminal-release", messages["terminal-release"])
            ).status_code == 502
            assert (
                await post(
                    client, operation, terminal.seal_terminal(relay, operation, body)
                )
            ).status_code == 504
            assert reverse._read.permit is reverse._custody.owner.active_read_permit(
                lease
            )
            assert (
                await post(
                    client, operation, terminal.seal_terminal(relay, operation, body)
                )
            ).status_code == 502
            failed = await post(client, "terminal-cancel", messages["terminal-cancel"])
            assert failed.status_code == 502
            assert (
                reverse._custody.owner.lease_for("term") is lease
                and request.request_id in scheduler.requests
            )
            cancelled = await post(
                client, "terminal-cancel", messages["terminal-cancel"]
            )
            assert cancelled.json() == {"cancelled": True, "awaiting_fence": False}
            assert request.request_id not in scheduler.requests
            assert reverse._custody.owner.lease_for("term") is None
            final = (
                await post(client, "terminal-publish", messages["terminal-publish"])
            ).json()
            assert final["receipt"]["status"] == "abort_settled"
            assert observed.count(terminal._OPEN) == 1
            assert (
                await post(client, "terminal-release", messages["terminal-release"])
            ).json() == {"released": True}
            assert (
                await post(client, "terminal-release", messages["terminal-release"])
            ).json() == {"released": True}
            # The same Core can accept a fresh transaction and must keep
            # its allocation through three acknowledged native lanes.
            next_req = Request(
                request_id="next",
                prompt_token_ids=list(PROMPT),
                sampling_params=SamplingParams(max_tokens=1),
                pooling_params=None,
            )
            scheduler.add_request(next_req)
            new_identity = replace(
                identity, request_id="next", transfer_id="next.return", epoch=3
            )
            reverse._custody.owner.arm(next_req, new_identity)
            step = scheduler.schedule()
            scheduler.update_from_output(
                step, ModelRunnerOutput(req_ids=["next"], sampled_token_ids=[[33]])
            )
            lease2 = reverse._custody.owner.lease_for("next")
            assert lease2 is not None
            reverse._frame = SimpleNamespace(
                lease=lease2,
                visible=tuple(PROMPT) + (33,),
                material_offer=ResidentDpTerminalOffer(
                    lease2.sha256, "c" * 64, "f" * 64, None
                ),
            )
            payload = {**body, "lease_sha256": lease2.sha256}
            opened = await post(
                client, operation, terminal.seal_terminal(relay, operation, payload)
            )
            assert opened.status_code == 200 and len(opened.json()["attempts"]) == 4
            publish = terminal.seal_terminal(
                relay, "terminal-publish", {"lease_sha256": lease2.sha256}
            )
            original["reported_lanes"] = 3
            assert (await post(client, "terminal-publish", publish)).json() == {
                "receipt": None
            }
            assert reverse._custody.owner.lease_for("next") is lease2
            original["reported_lanes"] = 4
            published = (await post(client, "terminal-publish", publish)).json()
            assert published["receipt"]["status"] == "acked"
            from kitepond.integrations.vllm.glm_tp_return_wire import open_origin

            signed_release = open_origin(relay, "release", published["release_proof"])
            assert signed_release["rank_statuses"] == ["acked"] * 4
            assert signed_release["lease_sha256"] == lease2.sha256
            assert signed_release["permit_sha256"] == original["read"].permit.sha256
            assert signed_release["destinations"] == body["destinations"]
            assert reverse._custody.owner.lease_for("next") is None
            print(
                "NATIVE_D_FAULT after_three_writer_fences held=true fourth released=true"
            )
            assert {target for _, _, target in calls} == {b"\x02\x00"}
            print(
                "NATIVE_D_FAULT already_permitted_rpc_timeout held=true foreign_withdrawal held=true exact_withdrawal released=true"
            )

    asyncio.run(actual())


def test_exact_private_startup_binds_both_native_roles_without_public_change(tmp_path):
    from kitepond.integrations.vllm import glm_resident_dp_terminal_frames as frames
    from kitepond.integrations.vllm import glm_resident_tp_service as service

    config = _scheduler(tmp_path).vllm_config
    file, _ = relay_file(tmp_path)
    native = config.parallel_config
    native.worker_cls = "auto"
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnector",
        engine_id="D",
        kv_role="kv_both",
        kv_load_failure_policy="fail",
    )
    decode_cfg = service.configure_resident_tp_service(
        config, role="decode", relay_file=str(file)
    )
    assert decode_cfg.additional_config[frames.PROFILE] == {
        "owner": 2,
        "boot_id": "D-boot",
    }
    assert decode_cfg.parallel_config.worker_cls.endswith(".GlmDpDecodeIngressWorker")
    assert decode_cfg.scheduler_config.scheduler_cls.endswith(
        ".GlmDpDecodeIngressScheduler"
    )
    assert decode.INGRESS_PARAM not in config.additional_config
    assert config.kv_transfer_config.kv_connector == "MooncakeConnector"
    with pytest.raises(ValueError, match="idle"):
        service.configure_resident_tp_service(
            decode_cfg, role="decode", relay_file=str(file)
        )
    with pytest.raises(ValueError, match="TP4 DCP4"):
        service.configure_resident_tp_service(
            config,
            role="prefill",
            relay_file=str(file),
            model_sha256="b" * 64,
            decode_host="127.0.0.1",
        )

    native.tensor_parallel_size = native.decode_context_parallel_size = 4
    native.cp_kv_cache_interleave_size = 4
    native.data_parallel_size = native.data_parallel_size_local = 1
    native.data_parallel_index = native.data_parallel_rank = 0
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnector",
        engine_id="P",
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={
            "bootstrap_server_address": "127.0.0.1:31000",
        },
    )
    prefill_cfg = service.configure_resident_tp_service(
        config,
        role="prefill",
        relay_file=str(file),
        model_sha256="b" * 64,
        decode_host="127.0.0.1",
    )
    assert prefill_cfg.parallel_config.worker_cls.endswith(
        ".GlmResidentTpPrefillWorker"
    )
    assert prefill_cfg.scheduler_config.scheduler_cls.endswith(
        ".GlmResidentTpPrefillScheduler"
    )
    profile = prefill._Profile.from_config(prefill_cfg)
    assert profile.relay.identity[-1] == 2
    assert TP_PREFILL_PARAM not in config.additional_config
    assert service.MIDDLEWARE.endswith(".resident_tp_control")
