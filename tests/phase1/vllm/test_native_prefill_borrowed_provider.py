# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import stock_hisparse_attachment_probe as stock_attachment
import test_stock_terminal_checkpoint as stock_terminal
from kitepond.integrations.vllm.borrowed_host import BorrowedHostMetadata
from kitepond.integrations.vllm.host_authority import NativeHostAuthority

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

create_scheduler = stock_attachment.create_scheduler
capture = stock_terminal.capture


def test_native_prefill_borrowing_preserves_physical_refs_until_d_retires(create_scheduler):
    scheduler = create_scheduler("prefill")
    connector = scheduler.connector
    coordinator = get_hisparse_coordinator(scheduler.kv_cache_manager)
    view = coordinator.get_host_block_pool()
    assert isinstance(view, BorrowedHostMetadata)
    assert view is connector._borrowed and view.get_num_free_blocks() == 0
    assert coordinator.host_manager.block_pool is view
    assert coordinator.gpu_pool is scheduler.kv_cache_manager.block_pool

    d = BlockPool(num_gpu_blocks=16, enable_caching=False, hash_block_size=view.hash_block_size)
    authority = NativeHostAuthority(
        d, engine_id=view.engine_id, boot_id=view.boot_id,
        block_tokens=stock_attachment.BLOCK,
    )
    baseline = d.get_num_free_blocks()
    request = stock_attachment._request(4)
    scheduler.add_request(request)
    assert not scheduler.schedule().num_scheduled_tokens
    grant = stock_attachment._reserve(authority, request, 2 * stock_attachment.BLOCK)
    (used, unused) = (d.blocks[page] for page in grant.writable_pages)
    with pytest.raises(ValueError, match="Invalid HiSparse request/lease binding"):
        connector.stage_host_grant(request, replace(grant, boot_id="wrong-boot"))
    connector.stage_host_grant(request, grant)
    with pytest.raises(ValueError, match="Invalid HiSparse request/lease binding"):
        connector.stage_host_grant(request, grant)

    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {request.request_id: 4}
    assert step.scheduled_new_reqs[0].block_ids[0] == [used.block_id]
    borrowed_used = view._views[used.block_id]
    borrowed_unused = view._views[unused.block_id]
    assert borrowed_used.pool() is borrowed_unused.pool() is view
    assert used.pool() is unused.pool() is d
    assert borrowed_used is not used and borrowed_unused is not unused
    assert used.ref_cnt == unused.ref_cnt == 1
    assert borrowed_used.ref_cnt == borrowed_unused.ref_cnt == 1

    stock_attachment._finish(scheduler, request)
    assert request.request_id not in scheduler.requests
    assert borrowed_used.ref_cnt == borrowed_unused.ref_cnt == 0
    with pytest.raises(ValueError, match="already released"):
        view.free_blocks((borrowed_used, borrowed_unused))
    assert connector.retire_prefill_grant(request) is grant
    assert d.get_num_free_blocks() == baseline - 2
    assert used.ref_cnt == unused.ref_cnt == 1
    assert authority.cancel(grant)
    assert d.get_num_free_blocks() == baseline


def test_stock_and_installed_prefill_pools_cannot_be_rebound(capture, create_scheduler):
    stock, _, _, _ = capture()
    prefill = create_scheduler("prefill")
    for scheduler, borrowed in ((stock, False), (prefill, True)):
        manager = scheduler.kv_cache_manager
        original = get_hisparse_coordinator(manager)
        pool = original.get_host_block_pool()
        assert isinstance(pool, BorrowedHostMetadata) is borrowed

        def illegal_provider(capacity, event_owner):
            raise AssertionError("A second provider must never run")

        with pytest.raises(ValueError, match="already bound"):
            get_hisparse_coordinator(manager, host_pool_provider=illegal_provider)
        assert get_hisparse_coordinator(manager) is original
        assert original.get_host_block_pool() is pool


@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_native_initial_bind_keeps_configured_speculative_import_reserve(create_scheduler, stage):
    scheduler = create_scheduler(stage, speculative_tokens=3)
    native = scheduler.connector.connector_scheduler
    assert native.import_step_tokens >= 4
    coordinator = get_hisparse_coordinator(scheduler.kv_cache_manager)
    assert coordinator is native.coordinator
    assert coordinator.import_step_tokens == native.import_step_tokens


def test_failed_explicit_provider_leaves_native_cache_manager_bindable(capture):
    scheduler, _, _, _ = capture()
    stock = scheduler.kv_cache_manager
    manager = KVCacheManager(
        stock.kv_cache_config,
        max_model_len=stock.max_model_len,
        scheduler_block_size=stock_terminal.BLOCK,
        hash_block_size=stock_terminal.BLOCK,
        enable_caching=False,
    )
    groups = manager.coordinator.single_type_managers
    with pytest.raises(ValueError, match="invalid block pool"):
        get_hisparse_coordinator(
            manager, host_pool_provider=lambda capacity, device_owner: device_owner
        )
    assert all(getattr(group, "coordinator", None) is None for group in groups)
    new = get_hisparse_coordinator(manager)
    assert new.get_host_block_pool() is not manager.block_pool
    assert not isinstance(new.get_host_block_pool(), BorrowedHostMetadata)
