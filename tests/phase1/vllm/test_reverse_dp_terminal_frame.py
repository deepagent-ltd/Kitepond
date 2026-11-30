# SPDX-License-Identifier: Apache-2.0

import pickle
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_glm_terminal_manifest import BOUNDARY, Fence, make_runner
from test_reverse_dp_resident_terminal import _scheduler
from test_stock_terminal_checkpoint import identity
from vllm import SamplingParams
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from kitepond.integrations.vllm import glm_resident_dp_terminal_frames as frames
from kitepond.integrations.vllm.glm_resident_dp_terminal_writers import (
    ResidentDpTerminalOwner,
)


class CpuWorkerExecutor:
    supports_timed_collective_rpc = True

    def __init__(self, scheduler):
        self.worker = object.__new__(frames.GlmSelectedDpTerminalWorker)
        self.worker.model_runner = object.__new__(frames.GlmSelectedDpTerminalRunner)
        self.worker.model_runner.vllm_config = scheduler.vllm_config
        self.worker.model_runner.drop_imported_frontier = lambda _: None
        self.pending = None
        self.rpc_calls = []
        self.reply = lambda rows: rows
        self.fence = Fence()

    def execute_model(self, step, *, non_block):
        assert non_block
        self.pending = step
        future = Future()
        future.set_result(None)
        return future

    def sample_tokens(self, _grammar):
        (request,) = self.pending.scheduled_new_reqs
        actual = self.worker.model_runner
        tokens = list(request.prompt_token_ids) + [33]
        frame = make_runner(
            SimpleNamespace(identity=identity(request.req_id)),
            tokens,
            self.fence,
            request.block_ids[0][:4],
        )
        actual.__dict__.update(frame.__dict__)
        return ModelRunnerOutput(req_ids=[request.req_id], sampled_token_ids=[[33]])

    def collective_rpc(self, name, timeout, args, kwargs):
        assert 0 < timeout <= 5
        self.rpc_calls.append(name)
        args = pickle.loads(pickle.dumps(args))
        value = getattr(self.worker, name)(*args, **(kwargs or {}))
        replies = pickle.loads(pickle.dumps([value]))
        return self.reply(replies) if name == frames._TAKE else replies


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(frames, "monotonic_ns", lambda: 1)
    scheduler = _scheduler(
        tmp_path, scheduler_type=frames.GlmResidentDpTerminalFrameScheduler
    )
    cfg = scheduler.vllm_config
    cfg.additional_config[frames.PROFILE] = {"owner": 2, "boot_id": "D-boot"}
    # Exact v0.34 Scheduler/ParallelConfig from the real CPU fixture. The
    # test executor supplies an already sampled MTP state without CUDA.
    cfg.speculative_config = SimpleNamespace(
        method="mtp", num_speculative_tokens=3, max_num_new_slots_for_drafting=0
    )
    owner = ResidentDpTerminalOwner(
        scheduler,
        source_boot_id="D-boot",
        dp_owner=2,
        clock=lambda: 1,
        verify_checkpoint=lambda *_: pytest.fail("frame alone must not permit export"),
    ).owner

    proof = []
    trusted = {"r": 32, "ordinary": 0}
    scheduler.bind_resident_frame_capture(
        verify_ingress=lambda item: trusted[item.request_id],
        observe_frame=proof.append,
        clock=lambda: 1,
    )
    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.async_scheduling = False
    core.batch_queue = None
    core.model_executor = CpuWorkerExecutor(scheduler)
    # Bookkeeping-only EngineCore services. Use the actual step, callback,
    # owner-thread controls, timed RPC dispatch, and native refcounts.
    core.capture_iteration_details = lambda _: nullcontext(None)
    core.log_error_detail = lambda _: nullcontext()
    core._process_aborts_queue = lambda: None
    core._attach_iteration_details = lambda *_: None
    core._attach_weight_version = lambda *_: None
    core._configure_synchronous_step_callback()
    core._bind_owner_worker_controls()

    def add(name="r"):
        request = Request(
            request_id=name,
            prompt_token_ids=[i % 60 + 1 for i in range(BOUNDARY)],
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )
        scheduler.add_request(request)
        return request

    return core, scheduler, owner, proof, add


def test_real_enginecore_owned_step_yields_live_lease_and_native_sample(case):
    core, scheduler, owner, proof, add = case
    request = add()
    scheduler.arm_resident_frame(request, identity(request.request_id))
    assert core.step()[1] is True
    (frame,) = proof
    assert core.model_executor.fence.done
    assert frame.lease is owner.lease_for(request.request_id)
    assert frame.lease.visible_tokens == BOUNDARY + 1
    assert frame.imported == 32 and frame.visible[-1] == 33
    assert len(frame.rows.kda_selectors["kda"]["spec_state_indices_tensor"][0]) == 4
    ids = set(frame.lease.groups[0].block_ids)
    assert len(ids) == len(frame.lease.groups[0].block_ids) and min(ids) > 0
    assert "r" in scheduler.requests
    assert core.model_executor.rpc_calls == [frames._ARM, frames._TAKE]
    assert core._synchronous_step_scope is None
    with pytest.raises(RuntimeError, match="outside"):
        core._synchronous_step_rpc(object(), frames._TAKE, timeout=1)
    assert owner.cancel(frame.lease)
    assert "r" not in scheduler.requests


@pytest.mark.parametrize("mutation", ["empty", "duplicate", "wrong_lease"])
def test_partial_or_foreign_ipc_cannot_publish_frame(case, mutation):
    core, scheduler, owner, proof, add = case
    request = add()
    scheduler.arm_resident_frame(request, identity("r"))

    def invalid(values):
        if mutation == "empty":
            return []
        if mutation == "duplicate":
            return values * 2
        (value,) = values
        return [replace(value, lease=replace(value.lease, nonce="another allocation"))]

    core.model_executor.reply = invalid
    with pytest.raises(ValueError, match="exactly one worker|partial or foreign"):
        core.step()
    assert not proof
    assert core._synchronous_step_scope is None
    assert owner.lease_for("r") is not None
    assert scheduler.drop_resident_frame(identity("r"))
    assert owner.lease_for("r") is None and "r" not in scheduler.requests


def test_wrong_boot_expired_ordinary_and_cancel_before_worker_step(case):
    core, scheduler, owner, proof, add = case
    request = add()
    for value in (
        identity("r", boot="old"),
        replace(identity("r"), deadline_monotonic_ns=1),
    ):
        with pytest.raises(ValueError, match="foreign owner, boot or expired"):
            scheduler.arm_resident_frame(request, value)
    assert core.model_executor.rpc_calls == []
    ordinary = add("ordinary")
    with pytest.raises(ValueError, match="foreign owner, boot or expired"):
        scheduler.arm_resident_frame(ordinary, identity("ordinary"))
    scheduler.arm_resident_frame(request, identity("r"))
    assert not scheduler.drop_resident_frame(identity("r", boot="foreign"))
    assert scheduler.drop_resident_frame(identity("r"))
    assert not scheduler.drop_resident_frame(identity("r"))
    assert not owner._armed
    scheduler.finish_requests(["r"], RequestStatus.FINISHED_ABORTED)
    assert core.step()[1] is True
    assert not proof and owner.lease_for("r") is None
    assert core.model_executor.rpc_calls == [frames._ARM, frames._DROP]


def test_foreign_dp_replica_cannot_arm(case):
    core, scheduler, owner, proof, add = case
    request = add()
    scheduler.vllm_config.parallel_config.data_parallel_index = 1
    with pytest.raises(ValueError, match="foreign owner"):
        scheduler.arm_resident_frame(request, identity("r"))
    assert not owner._armed and not proof
    assert core.model_executor.rpc_calls == []
