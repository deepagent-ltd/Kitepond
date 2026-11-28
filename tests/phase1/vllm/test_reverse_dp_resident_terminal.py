# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch
from kitepond.integrations.mooncake import named_control
from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.vllm.terminal_checkpoint import StockTerminalCheckpointScheduler

from vllm.config import CacheConfig, KVTransferConfig, ModelConfig, ParallelConfig, VllmConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorWorker,
)
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheGroupSpec,
)
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from test_stock_terminal_checkpoint import counts, receipt, submit


class _ControlWorker(MooncakeConnectorWorker):
    def shutdown(self):
        # The control-plane fixture never creates transport threads or tensors.
        pass


def _native_control_worker(tp_size, tp_rank, dp_rank, *, producer):
    worker = _ControlWorker.__new__(_ControlWorker)
    worker.tp_size = tp_size
    worker.tp_rank = tp_rank
    worker.dp_rank = dp_rank
    worker.pp_rank = 0
    worker.is_kv_producer = producer
    worker.is_kv_consumer = not producer
    worker.side_channel_port = 0
    worker._named_control_handlers = {}
    worker._named_control_only = False
    return worker


def test_reverse_uses_native_four_lane_bind_and_discovery(monkeypatch):
    boot_scope = named_control.GlmWindowControlScope(
        "P-boot", "D-boot", 0, b"k" * 32, decode_dp_owner=2
    )
    d2 = _native_control_worker(1, 0, 2, producer=True)
    d_wrong = _native_control_worker(1, 0, 1, producer=True)
    p_sources = [_native_control_worker(4, rank, 0, producer=True) for rank in range(4)]
    d_receive = _native_control_worker(1, 0, 2, producer=False)
    p_receivers = [
        _native_control_worker(4, rank, 0, producer=False) for rank in range(4)
    ]

    async def verify_fence(proof):
        raise AssertionError("Control binding cannot synthesize writer fences")

    @contextmanager
    def check_resolved_endpoint(worker, address, scope):
        yield address

    monkeypatch.setattr(named_control, "bind_glm_window_peer", check_resolved_endpoint)

    async def check_routes():
        loop = asyncio.get_running_loop()
        d_receive.receiver_loop = loop
        p_addrs = {rank: {0: f"tcp://127.0.0.1:{10000 + rank}"} for rank in range(4)}
        d_addr = "tcp://127.0.0.1:10034"
        d_receive._remote_agents = {"P": p_addrs}

        for rank in range(4):
            push = replace(boot_scope, rank=rank)
            pull = replace(push, reverse=True)
            assert push.namespace == f"kitepond.glm-dp-decode-forward-v1.p{rank}.d2"
            assert pull.namespace == f"kitepond.glm-dp-decode-reverse-v1.p{rank}.d2"
            named_control.GlmWindowControlHandler(p_sources[rank], push, lambda _: None)
            named_control.GlmWindowControlHandler(
                d2, pull, lambda _: None, settled=verify_fence
            )
            with pytest.raises(ValueError, match="sender control"):
                named_control.GlmWindowControlHandler(
                    d_wrong, pull, lambda _: None, settled=verify_fence
                )
            with pytest.raises(ValueError, match="sender control"):
                named_control.GlmWindowControlHandler(
                    p_sources[(rank + 1) % 4], push, lambda _: None
                )
            async with named_control.connect_glm_window_peer(
                d_receive, "P", "http://127.0.0.1:1", push
            ) as address:
                assert address == p_addrs[rank][0]
            receiver = p_receivers[rank]
            receiver.receiver_loop = loop
            receiver._remote_agents = {"D2": {0: {0: d_addr}}}
            async with named_control.connect_glm_window_peer(
                receiver, "D2", "http://127.0.0.1:1", pull
            ) as address:
                assert address == d_addr

            attempt = RankWindowAttempt(
                "req", "transfer", 3, rank, "D-boot", "1" * 64, "2" * 64, "3" * 64
            )
            packet = pull.seal(b"request", attempt, "fetch", 1, {})
            assert pull.open(b"request", packet) == (attempt, "fetch", 1, {})
            for foreign in (
                replace(pull, rank=(rank + 1) % 4),
                replace(pull, decode_dp_owner=1),
                replace(pull, source_boot_id="prior-P-boot"),
                replace(pull, reverse=False),
            ):
                with pytest.raises(ValueError):
                    foreign.open(b"request", packet)
            with pytest.raises(ValueError, match="source rank"):
                pull.seal(b"request", replace(attempt, source_boot_id="old-D"), "fetch", 1, {})

    asyncio.run(check_routes())
    assert set(d2._named_control_handlers) == {
        f"kitepond.glm-dp-decode-reverse-v1.p{rank}.d2" for rank in range(4)
    }
    with pytest.raises(ValueError, match="local key"):
        replace(boot_scope, prefill_dp_owner=0)


def _scheduler(tmp_path, *, local_rank=2, use_hisparse_group=False,
               scheduler_type=StockTerminalCheckpointScheduler):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "mixtral",
        "architectures": ["MixtralForCausalLM"],
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "head_dim": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 128,
        "pad_token_id": 0,
    }))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128,
            dtype="bfloat16", enforce_eager=True,
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        parallel_config=ParallelConfig(
            data_parallel_size=4, data_parallel_size_local=4, data_parallel_rank=local_rank,
            enable_expert_parallel=True, distributed_executor_backend="uni",
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=128, max_num_batched_tokens=128, max_num_seqs=2,
            async_scheduling=False, is_encoder_decoder=False,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector", kv_role="kv_consumer", engine_id="D",
        ),
    )
    groups = [
        KVCacheGroupSpec(
            ["device"], FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=4, dtype=torch.bfloat16,
            ),
            role=KVCacheGroupRole.HISPARSE_INDEXER if use_hisparse_group else KVCacheGroupRole.DEFAULT,
        ),
    ]
    cache = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    config.cache_config.num_gpu_blocks = cache.num_blocks
    register_all_kvcache_specs(config)
    return scheduler_type(
        vllm_config=config, kv_cache_config=cache,
        structured_output_manager=StructuredOutputManager(config), log_stats=False,
        block_size=16,
    )


def test_reverse_owner_resident_pins_wait_for_four_verified_lanes(tmp_path):
    scheduler = _scheduler(tmp_path)
    verified_receipts = set()

    def checkpoint(lease, proof):
        if proof != lease.sha256:
            raise ValueError("Wrong native checkpoint fixture")
        return "c" * 64

    def settle_fence(permit, proof):
        if proof not in verified_receipts:
            raise ValueError("Unverified lane fixture")

    def bind(**options):
        return scheduler.bind_terminal_checkpoints(
            source_boot_id="D-boot", clock=lambda: 1, verify_checkpoint=checkpoint,
            verify_settlement=settle_fence, **options,
        )

    with pytest.raises(ValueError, match="enrolled native DP4 owner"):
        bind(resident_dp_owner=1)
    owner = bind(resident_dp_owner=2)
    request, step, output = submit(scheduler, owner)
    before = counts(scheduler, request)
    assert before and before[0]
    final = scheduler.update_from_output(step, output)
    assert final[request.client_index].outputs[0].new_token_ids == [33]
    assert request.status is RequestStatus.FINISHED_LENGTH_CAPPED
    lease = owner.lease_for(request.request_id)
    assert lease is not None
    assert lease.requested_common_tokens == 16 and lease.visible_tokens == 17
    assert [(g.location, g.layer_names) for g in lease.groups] == [("device", ("device",))]
    assert counts(scheduler, request) == [[value + 1 for value in before[0]]]
    permit = owner.begin_reads(lease, lease.sha256)
    with pytest.raises(ValueError, match="Unverified lane"):
        owner.settle(lease, permit, receipt(permit, 0))
    assert owner.cancel(lease) is False
    for rank in (2, 0, 3, 1):
        result = receipt(permit, rank, status="abort_settled")
        verified_receipts.add(result)
        released = owner.settle(lease, permit, result)
        assert released is (rank == 1)
        assert (request.request_id in scheduler.requests) is (rank != 1)
    assert owner.lease_for(request.request_id) is None


def test_reverse_rejects_hisparse_group_and_preserves_default_gate(tmp_path):
    scheduler = _scheduler(tmp_path, use_hisparse_group=True)
    owner = scheduler.bind_terminal_checkpoints(
        source_boot_id="D-boot", resident_dp_owner=2, clock=lambda: 1,
        verify_checkpoint=lambda *_: "c" * 64, verify_settlement=lambda *_: None,
    )
    request, _, _ = submit(scheduler, owner)
    with pytest.raises(ValueError, match="Resident DP4 terminal cannot retain HiSparse"):
        owner._native_groups(request.request_id)

    stock = _scheduler(tmp_path)
    stock_owner = stock.bind_terminal_checkpoints(source_boot_id="D-boot", clock=lambda: 1)
    stock_request, _, _ = submit(stock, stock_owner)
    with pytest.raises(ValueError, match="both native HiSparse and device owners"):
        stock_owner._native_groups(stock_request.request_id)
