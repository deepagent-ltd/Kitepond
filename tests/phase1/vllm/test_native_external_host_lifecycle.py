# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import stock_hisparse_attachment_probe as stock_attachment

from vllm.v1.engine.core import EngineCore
from vllm.v1.request import RequestStatus

create_scheduler = stock_attachment.create_scheduler


def test_wrong_native_namespace_and_boot_do_not_attach_host_refs(create_scheduler):
    scheduler = create_scheduler("decode")
    owner = scheduler.connector
    pool = owner.authority.pool
    free = pool.get_num_free_blocks()
    request = stock_attachment._request(stock_attachment.BLOCK + 4)
    grant = stock_attachment._settled_grant(scheduler, request)
    reserved = pool.get_num_free_blocks()
    assert reserved < free

    core = object.__new__(EngineCore)
    core.scheduler = scheduler
    core.batch_queue = None
    with pytest.raises(ValueError, match="namespace is unavailable"):
        core.kv_connector_control(
            "unregistered-external-host-attachment",
            "attach",
            {"request_id": request.request_id},
        )

    with pytest.raises(ValueError, match="Invalid HiSparse request/lease binding"):
        owner.stage_host_grant(
            request,
            replace(grant, boot_id="retired"),
            imported_tokens=stock_attachment.BLOCK,
        )
    assert not owner.decode_grant_bindings()

    owner.stage_host_grant(request, grant, imported_tokens=stock_attachment.BLOCK)
    with pytest.raises(ValueError, match="Invalid HiSparse request/lease binding"):
        owner.stage_host_grant(request, grant, imported_tokens=stock_attachment.BLOCK)
    assert pool.get_num_free_blocks() == reserved

    # Admission consumes the original reservation exactly once. Until native
    # settlement, an authentic attachment is still not a readable page.
    scheduler.add_request(request)
    scheduling = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not scheduling.num_scheduled_tokens
    binding = owner.pending_decode_import(request)
    assert binding.grant is grant
    assert binding.block_ids[0] == grant.writable_pages
    assert pool.get_num_free_blocks() == reserved


def test_cancelling_a_native_staged_binding_releases_already_consumed_and_unused_refs(
    create_scheduler,
):
    scheduler = create_scheduler("decode")
    owner = scheduler.connector
    pool = owner.authority.pool
    request = stock_attachment._request(stock_attachment.BLOCK + 4)
    free = pool.get_num_free_blocks()
    grant = stock_attachment._reserve(owner.authority, request, 2 * stock_attachment.BLOCK)
    owner.authority.dispatch(grant)
    for rank in range(4):
        owner.authority.settle(
            grant,
            stock_attachment.HostRankSettlement(grant.sha256, rank, "ready", 0, 0),
        )
    pending, unused = (pool.blocks[page] for page in grant.writable_pages)
    owner.stage_host_grant(request, grant, imported_tokens=stock_attachment.BLOCK)
    scheduler.add_request(request)
    step = scheduler.schedule()
    binding = owner.pending_decode_import(request)
    assert binding.block_ids[0] == (pending.block_id,)
    assert pending.ref_cnt == unused.ref_cnt == 1

    stock_attachment._finish(scheduler, request)
    assert pending.ref_cnt == unused.ref_cnt == 1
    failed = stock_attachment.KVConnectorOutput(
        finished_recving={request.request_id},
        failed_recving={request.request_id},
    )
    with pytest.raises(ValueError, match="matching verified"):
        stock_attachment._update(scheduler, step, failed)

    def verify(actual, output):
        if actual is not binding or output is not failed:
            raise ValueError("No worker-bound settlement")

    owner.bind_decode_completion_verifier(verify)
    stock_attachment._update(scheduler, step, failed)
    assert request.request_id not in scheduler.requests
    assert owner.pending_decode_import(request) is None
    assert pending.ref_cnt == unused.ref_cnt == 0
    assert pool.get_num_free_blocks() == free
