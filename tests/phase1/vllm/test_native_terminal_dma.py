# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from kitepond.integrations.vllm.terminal_host_prefix import NativeTerminalHostPrefix
import test_stock_terminal_checkpoint as stock_terminal

from vllm.config import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as worker_module
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorMetadata,
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.hisparse.types import SparseKVOffloadCommand, SparseKVPageTransfer
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request

capture = stock_terminal.capture


@pytest.fixture
def retained_terminal(capture):
    # Use vLLM's real four-way group configuration, but do not enable
    # experimental HiSparse on it. The existing stock test connector binds
    # directly to the scheduler's real block manager without starting GPUs.
    scheduler, owner, _, _ = capture(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            decode_context_parallel_size=4,
            distributed_executor_backend="mp",
        )
    )
    request = Request(
        request_id="partial",
        prompt_token_ids=[token % 59 for token in range(65)],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    scheduler.add_request(request)
    owner.arm(request, stock_terminal.identity(request.request_id))
    step = scheduler.schedule()
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[33]],
        ),
    )
    lease = owner.lease_for(request.request_id)
    assert lease.requested_common_tokens == 65
    witness = NativeTerminalHostPrefix(scheduler.kv_cache_manager)
    initial_command = step.kv_connector_metadata.command
    return scheduler, owner, lease, witness, initial_command.page_transfers


def test_retained_terminal_page_waits_for_all_native_writers(retained_terminal):
    scheduler, owner, lease, witness, initial_transfers = retained_terminal
    assert witness.coordinator.terminal_writer_ranks == {0, 1, 2, 3}
    host = next(group for group in lease.groups if group.location == "host")
    foreign = replace(host, block_ids=(host.block_ids[0], 0))
    groups = tuple(foreign if group is host else group for group in lease.groups)
    with pytest.raises(ValueError, match="active pin"):
        witness.plan(replace(lease, groups=groups))
    with pytest.raises(BlockingIOError, match="not yet settled"):
        witness.require_durable(lease)
    assert not witness.plan(lease)
    assert not witness.plan(lease)

    next_step = scheduler.schedule()
    assert next_step.total_num_scheduled_tokens == 0
    command = next_step.kv_connector_metadata.command
    (final,) = (
        transfer for transfer in command.page_transfers
        if transfer.host_block_id == host.block_ids[1]
    )
    assert final.materialize_host and not final.restore
    pending = witness.coordinator.pending_spills[final.transfer_id]
    assert pending.host_block.ref_cnt > 0
    assert all(block.ref_cnt > 0 for block in pending.resident_blocks)
    earlier = initial_transfers + [
        transfer for transfer in command.page_transfers if transfer != final
    ]
    assert earlier
    prior = {transfer.transfer_id: 4 for transfer in earlier}

    terminal_prior = {
        transfer.transfer_id: frozenset({0, 1, 2, 3})
        for transfer in earlier if transfer.materialize_host
    }

    def rank_ack(rank):
        return HiSparseConnectorWorkerMetadata(
            {final.transfer_id: 1},
            {final.transfer_id: 1},
            completed_terminal_transfer_ranks={final.transfer_id: frozenset({rank})},
        )

    def settle(meta):
        scheduler.connector.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=meta)
        )

    # Legacy aggregate counts, even at quota, cannot approve a terminal write.
    settle(
        HiSparseConnectorWorkerMetadata(
            {final.transfer_id: 4, **prior},
            {final.transfer_id: 4, **prior},
            completed_terminal_transfer_ranks=terminal_prior,
        )
    )
    with pytest.raises(BlockingIOError):
        witness.require_durable(lease)
    settle(rank_ack(0).aggregate(rank_ack(1)).aggregate(rank_ack(2)))
    settle(rank_ack(2))
    with pytest.raises(BlockingIOError):
        witness.require_durable(lease)
    with pytest.raises(ValueError, match="Invalid HiSparse terminal host writer ACK"):
        settle(rank_ack(4))
    assert pending.terminal_completed_ranks == {0, 1, 2}
    assert not pending.enqueue_applied
    assert pending.host_block.ref_cnt > 0
    settle(rank_ack(3))
    assert not witness.coordinator.pending_spills, witness.coordinator.pending_spills
    witness.require_durable(lease)
    assert witness.plan(lease)
    assert final.transfer_id not in witness.coordinator.pending_spills
    settle(rank_ack(3))
    assert owner.cancel(lease)
    with pytest.raises(ValueError, match="owner is not live"):
        witness.require_durable(lease)


def test_cancel_inflight_terminal_spill_holds_ref_until_device_completion(retained_terminal):
    scheduler, owner, lease, witness, _ = retained_terminal
    assert not witness.plan(lease)
    command = scheduler.schedule().kv_connector_metadata.command
    terminal = {
        transfer.transfer_id for transfer in command.page_transfers
        if transfer.materialize_host
    }
    assert terminal
    spills = [witness.coordinator.pending_spills[transfer_id] for transfer_id in terminal]
    assert owner.cancel(lease)
    with pytest.raises(ValueError, match="owner is not live"):
        witness.require_durable(lease)
    assert all(spill.host_block.ref_cnt == 1 for spill in spills)
    assert all(
        block.ref_cnt == 1 for spill in spills for block in spill.resident_blocks
    )

    def settle(ranks):
        scheduler.connector.update_connector_output(KVConnectorOutput(
            kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(
                {}, {}, completed_terminal_transfer_ranks=dict.fromkeys(terminal, ranks)
            )
        ))

    settle(frozenset({0, 1, 2}))
    assert all(spill.host_block.ref_cnt == 1 for spill in spills)
    settle(frozenset({3}))
    settle(frozenset({3}))
    assert all(spill.host_block.ref_cnt == 0 for spill in spills)
    assert all(
        block.ref_cnt == 0 for spill in spills for block in spill.resident_blocks
    )
    assert terminal.isdisjoint(witness.coordinator.pending_spills)


def cpu_worker(monkeypatch, *, writer=True):
    worker = object.__new__(HiSparseConnectorWorker)
    worker.cache_handles = [SimpleNamespace(
        runtime=SimpleNamespace(resident_source_index=0, eager_host_mirror=True)
    )]
    worker.kv_sharing_handles = []
    worker.kernel_block_size = 2
    worker.host_caches = [torch.empty((12, 3), dtype=torch.uint8)]
    worker.resident_caches = [torch.empty((6, 2, 3), dtype=torch.uint8)]
    worker.is_host_writer = writer
    worker.shared_host_region = None
    worker._next_host_write_event = 0
    worker.host_write_event = object()
    worker.host_write_events = (object(), object())
    worker._dcp_mirror_geometry = None
    worker._slot_mapping_staging = None
    worker._draft_slot_mapping_staging = None
    worker._pending_invalid_block_ids = []
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._pending_transfer_events = deque()
    worker._enqueued_transfer_ids = []
    worker._terminal_transfer_ids = set()
    worker._completed_host_copy_dst_ids = []
    flow = Mock()
    worker._stage_row_mirror_mapping = flow.stage_mapping
    worker._finish_previous_step = flow.finish_previous
    worker._release_completed_dma_descriptors = flow.release_dma
    worker._set_row_mirrors = flow.set_mirrors
    worker._copy_host_blocks = flow.copy_host_blocks
    worker._record_transfer_completion = flow.record_without_dma
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: flow)
    monkeypatch.setattr(worker_module, "get_tensor_model_parallel_rank", lambda: 2)
    worker._acquire_dma_descriptors = lambda count: SimpleNamespace(
        src_np=np.empty(count, dtype=np.int64),
        dst_np=np.empty(count, dtype=np.int64),
        sizes_np=np.empty(count, dtype=np.int64),
    )
    done = Mock()
    done.query.side_effect = [False, True]

    def submit(desc, count, *, transfer_ids):
        flow.submit(desc, count, transfer_ids=transfer_ids)
        worker._pending_transfer_events.append((done, transfer_ids))
        worker._enqueued_transfer_ids.extend(transfer_ids)

    worker._submit_dma_descriptors = submit
    return worker, flow


def step_with(worker, *transfers):
    metadata = HiSparseConnectorMetadata(
        command=SparseKVOffloadCommand(page_transfers=list(transfers)),
        host_block_copies=(),
        source_block_ids=(),
        row_mirrors={},
        all_context_pages_resident=False,
        residency_updates={},
    )
    worker.start_step(metadata, request_state_indices=None)


def test_terminal_dma_descriptor_uses_actual_pages_and_event_before_ack(monkeypatch):
    worker, flow = cpu_worker(monkeypatch)
    terminal = SparseKVPageTransfer(10, 3, (2,), materialize_host=True)
    normal = SparseKVPageTransfer(11, 4, (3,))
    step_with(worker, terminal, normal)
    assert worker._post_forward_transfers == [normal]
    flow.record_without_dma.assert_not_called()
    names = [call[0] for call in flow.mock_calls]
    assert names.index("finish_previous") < names.index("wait_event") < names.index("submit")
    assert names.index("copy_host_blocks") < names.index("submit")
    desc, count = flow.submit.call_args.args
    assert count == 1 and flow.submit.call_args.kwargs == {"transfer_ids": (10,)}
    assert desc.src_np.tolist() == [worker.resident_caches[0][2].data_ptr()]
    assert desc.dst_np.tolist() == [worker.host_caches[0][6].data_ptr()]
    assert desc.sizes_np.tolist() == [6]
    owner = object.__new__(HiSparseConnector)
    owner.connector_worker = worker
    first = owner.build_connector_worker_meta()
    assert first.enqueued_transfer_counts == {10: 1}
    assert first.completed_terminal_transfer_ranks == {}
    last = owner.build_connector_worker_meta()
    assert last.completed_transfer_counts == {10: 1}
    assert last.completed_terminal_transfer_ranks == {10: frozenset({2})}
    assert owner.build_connector_worker_meta() is None


@pytest.mark.parametrize(
    ("dest", "src", "reason"),
    [
        (6, 2, "destination is out of range"),
        (3, 6, "source is out of range"),
        (-1, 2, "destination is out of range"),
        (3, -1, "source is out of range"),
    ],
)
def test_terminal_dma_rejects_wrong_pages_before_native_submission(
    monkeypatch, dest, src, reason
):
    worker, flow = cpu_worker(monkeypatch)
    with pytest.raises(RuntimeError, match=reason):
        step_with(worker, SparseKVPageTransfer(12, dest, (src,), materialize_host=True))
    flow.submit.assert_not_called()
    assert worker._terminal_transfer_ids == set()


def test_terminal_transfer_is_write_only_and_non_writer_cannot_ack(monkeypatch):
    with pytest.raises(ValueError, match="cannot restore"):
        SparseKVPageTransfer(1, 1, (1,), restore=True, materialize_host=True)
    worker, flow = cpu_worker(monkeypatch, writer=False)
    step_with(worker, SparseKVPageTransfer(15, 2, (1,), materialize_host=True))
    flow.submit.assert_not_called()
    assert worker.take_terminal_writer_acks([15]) == {}
