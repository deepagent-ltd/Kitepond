# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_stock_terminal_checkpoint import identity
from vllm.models.glm5next.common.attention import Glm5NextTailCache
from vllm.models.glm5next.nvidia import sparse_indexer
from vllm.models.glm5next.nvidia.ops import kpool_compress as ops
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)

from kitepond.integrations.vllm import glm_resident_dp_kpool as scope
from kitepond.integrations.vllm.terminal_checkpoint import (
    TerminalCacheGroup,
    TerminalPinLease,
)


def empty():
    return SchedulerOutput.make_empty()


def owned_tails():
    spec = CircularBufferSpec(
        block_size=8,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    layers = {}
    groups = []
    for n in range(12):
        name = f"layer{n}"
        layer = Glm5NextTailCache.__new__(Glm5NextTailCache)
        torch.nn.Module.__init__(layer)
        layer.kv_cache = torch.zeros(4, 2, 8, 128, dtype=torch.bfloat16)
        layer.kpool_write_positions = None
        layer.kpool_valid_query_rows = None
        layer.prefix = name
        layers[name] = layer
        groups.append(KVCacheGroupSpec([name], spec, enable_kv_transfer=True))
    layers["layer11"].is_draft_layer = True
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                data_parallel_size=4,
                data_parallel_rank=2,
                data_parallel_index=2,
            )
        ),
        kv_cache_config=KVCacheConfig(
            num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    return runner, layers


def lease_for(identity_, *, boundary=66, block=2):
    groups = tuple(
        TerminalCacheGroup(i, "device", (f"layer{i}",), (block,)) for i in range(12)
    )
    return TerminalPinLease(identity_, 1, boundary, boundary + 1, "c" * 64, 1, groups)


def test_actual_witness_fresh_step_and_no_publish_on_aba_or_bad_slots():
    runner, layers = owned_tails()
    mask = torch.ones(12, dtype=torch.bool)
    tap = scope.ResidentKpoolWitness(runner, mask)
    assert layers["layer11"].kpool_valid_query_rows is mask
    assert (
        sum(layer.kpool_valid_query_rows is not None for layer in layers.values()) == 1
    )
    ptrs = {
        name: layer.kpool_write_positions.data_ptr() for name, layer in layers.items()
    }
    marks = [layer.kpool_write_positions for layer in layers.values()]
    for stamp in marks:
        stamp[2, :2] = torch.tensor([64, 65])  # Same-position, prior owner.
    active = identity("r")
    lease = lease_for(active)
    tap.begin(active)
    tap.before_step(replace(empty(), num_scheduled_tokens={"normal": 1}))
    with pytest.raises(ValueError, match="fresh native epoch"):
        tap.record_accepted(lease)
    step = replace(empty(), num_scheduled_tokens={"r": 1})
    tap.before_step(step)
    assert all(torch.all(stamp == -1) for stamp in marks)
    for stamp in marks[:-1]:
        stamp[2, :2] = torch.tensor([64, 65])
    with pytest.raises(ValueError, match="missing native writes"):
        tap.record_accepted(lease)
    marks[-1][2, :2] = torch.tensor([64, 65])
    assert len(rows := tap.record_accepted(lease)) == 12
    assert all(row.positions == (64, 65) and row.block_id == 2 for row in rows)
    assert ptrs == {
        name: layer.kpool_write_positions.data_ptr() for name, layer in layers.items()
    }
    with pytest.raises(ValueError, match="fresh native epoch"):
        tap.record_accepted(lease_for(replace(active, epoch=3)))
    with pytest.raises(ValueError, match="missing native writes"):
        tap.record_accepted(lease_for(active, block=3))
    with pytest.raises(ValueError, match="tail block"):
        tap.record_accepted(lease_for(active, block=0))

    tap.before_step(replace(step, preempted_req_ids={"r"}))
    with pytest.raises(ValueError, match="fresh native epoch"):
        tap.record_accepted(lease)
    assert tap.drop(active)
    assert not tap.drop(active)
    tap.begin(active)
    tap.before_step(replace(step, num_scheduled_tokens={"r": 1, "normal": 1}))
    with pytest.raises(ValueError, match="fresh native epoch"):
        tap.record_accepted(lease)


def test_startup_enrollment_rolls_back_and_refuses_other_replica(monkeypatch):
    runner, layers = owned_tails()
    mask = torch.ones(12, dtype=torch.bool)
    p = runner.vllm_config.parallel_config
    p.data_parallel_index = 1
    with pytest.raises(ValueError, match="native DP owner"):
        scope.ResidentKpoolWitness(runner, mask)
    p.data_parallel_index = 2

    def fault(_):
        raise RuntimeError("startup rollback")

    last = layers["layer11"]
    with monkeypatch.context() as mp:
        mp.setattr(last, "bind_kpool_valid_query_rows", fault)
        with pytest.raises(RuntimeError, match="startup rollback"):
            scope.ResidentKpoolWitness(runner, mask)
    assert all(layer.kpool_write_positions is None for layer in layers.values())
    assert last.kpool_valid_query_rows is None
    scope.ResidentKpoolWitness(runner, mask)
    with pytest.raises(ValueError, match="unbound"):
        scope.ResidentKpoolWitness(runner, mask)


class Launch:
    def __init__(self):
        self.grid = None
        self.call = None

    def __getitem__(self, grid):
        self.grid = grid

        def capture(*args, **kwargs):
            self.call = (args, kwargs)

        return capture


def test_installed_native_launch_arguments_keep_one_stamp_address(monkeypatch):
    _, layers = owned_tails()
    tail = layers["layer11"].kv_cache
    stamp = torch.full((4, 8), -1, dtype=torch.int32)
    seed, update = Launch(), Launch()
    monkeypatch.setattr(ops, "_kpool_tail_seed_kernel", seed)
    monkeypatch.setattr(ops, "_kpool_decode_update_batched_kernel", update)
    slots = torch.tensor([16, 17, 18, -1], dtype=torch.int32)
    pos = torch.tensor([64, 65, 66, -1], dtype=torch.int32)
    key = torch.zeros(4, 128, dtype=torch.bfloat16)
    ops.kpool_seed_tail_cache(
        tail, key, key, slots, 4, positions=pos, write_positions=stamp
    )
    assert seed.grid == (4,)
    args, kw = seed.call
    assert args[5] is pos and args[6] is stamp and kw["RECORD_WRITE_POSITIONS"] is True
    ops.kpool_seed_tail_cache(tail, key, key, slots, 4)
    assert seed.call[1]["RECORD_WRITE_POSITIONS"] is False
    with pytest.raises(ValueError, match="native token positions"):
        ops.kpool_seed_tail_cache(tail, key, key, slots, 4, write_positions=stamp)
    with pytest.raises(ValueError, match="native tail ring"):
        ops.kpool_seed_tail_cache(
            tail, key, key, slots, 4, positions=pos, write_positions=stamp[:, :7]
        )
    kv = torch.zeros(4, 64, 132, dtype=torch.uint8)
    ape = torch.zeros(4, 128, dtype=torch.float32)
    ops.kpool_decode_update_and_maybe_write_cache_batched(
        kv,
        tail,
        slots[None],
        key[None],
        key[None],
        ape,
        slots[None],
        pos[None],
        4,
        write_positions=stamp,
    )
    assert update.grid == (1,)
    args, kw = update.call
    assert args[15] is stamp and kw["RECORD_WRITE_POSITIONS"] is True


def test_actual_draft_mask_address_and_context_reset(monkeypatch):
    class MarkRows(Launch):
        def __getitem__(self, grid):
            record = super().__getitem__(grid)

            def write(start, last, mask, capacity, **kw):
                record(start, last, mask, capacity, **kw)
                mask[start[0] : last[0] + 1] = True

            return write

    mark = MarkRows()
    monkeypatch.setattr(scope, "_mark_draft_rows", mark)
    spec = scope.ResidentTerminalMTP.__new__(scope.ResidentTerminalMTP)
    spec.kpool_valid_query_rows = torch.ones(8, dtype=torch.bool)
    spec.input_buffers = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32)
    )
    spec.last_token_indices = torch.tensor([1], dtype=torch.int32)
    spec.share_mtp_topk_indices = False
    spec._observe_query = lambda _: None
    spec._scoped_kpool = lambda: True
    address = spec.kpool_valid_query_rows.data_ptr()

    # Compile the installed actual operator once, then update the persistent
    # buffer in-place. No hardware CUDA capture is asserted by this test.
    graph_mask = torch.compile(
        ops.mask_invalid_kpool_slots, backend="eager", fullgraph=True
    )
    slots = torch.tensor([16, 17, 18, 19], dtype=torch.int32)
    assert graph_mask(slots, spec.kpool_valid_query_rows).tolist() == slots.tolist()
    spec.on_prefill_begin(1)
    assert spec.kpool_valid_query_rows.data_ptr() == address
    assert mark.call[0][2] is spec.kpool_valid_query_rows
    assert graph_mask(slots, spec.kpool_valid_query_rows).tolist() == [16, 17, -1, -1]
    spec.on_prefill_end(1)
    assert graph_mask(slots, spec.kpool_valid_query_rows).tolist() == slots.tolist()
    with pytest.raises(ValueError, match="one native request"):
        spec.on_prefill_begin(2)
    spec.reset_kpool_rows()
    assert spec.kpool_valid_query_rows.data_ptr() == address
    assert torch.all(spec.kpool_valid_query_rows)


def test_real_indexer_forward_calls_the_existing_op_with_bound_buffers(monkeypatch):
    _, layers = owned_tails()
    tail = layers["layer11"]
    mask = torch.ones(8, dtype=torch.bool)
    stamp = torch.full((4, 8), -1, dtype=torch.int32)
    tail.bind_kpool_valid_query_rows(mask)
    tail.bind_kpool_write_positions(stamp)
    op = sparse_indexer.SparseAttnIndexerKpool
    x = torch.zeros(4, 128)
    opts = SimpleNamespace(
        k_cache=SimpleNamespace(kv_cache=x, prefix="k"),
        quant_block_size=128,
        scale_fmt=None,
        topk_tokens=2048,
        head_dim=128,
        max_pool_len=1024,
        max_total_seq_len=4096,
        topk_indices_buffer=None,
        skip_k_cache_insert=False,
        use_fp4_cache=False,
        tail_cache=tail,
        topk_backend="dense",
        dcp_rank=0,
        dcp_world_size=1,
        cp_kv_cache_interleave_size=1,
        logits_dtype=torch.float32,
    )
    seen = []
    monkeypatch.setattr(
        sparse_indexer,
        "sparse_attn_indexer_kpool",
        lambda *a, **kw: seen.append((a, kw)),
    )
    op.forward_cuda(opts, x, x, x, x)
    assert seen[0][1] == {"tail_write_positions": stamp, "valid_query_rows": mask}
    opts.tail_cache = None
    op.forward_cuda(opts, x, x, x, x)
    assert seen[1][1] == {"tail_write_positions": None, "valid_query_rows": None}
