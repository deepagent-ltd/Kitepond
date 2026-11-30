# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import test_stock_terminal_checkpoint as stock_terminal

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

capture = stock_terminal.capture


@pytest.fixture
def owners(capture):
    scheduler, _, _, _ = capture()
    coordinator = get_hisparse_coordinator(scheduler.kv_cache_manager)
    other, _, _, _ = capture()
    other_coordinator = get_hisparse_coordinator(other.kv_cache_manager)
    return coordinator, other_coordinator


def test_owner_staging_transfers_one_ref_without_allocating_or_publishing(owners):
    coordinator, _ = owners
    manager = coordinator.host_manager
    pool = manager.block_pool
    free_before = pool.get_num_free_blocks()
    blocks = tuple(pool.get_new_blocks(2))
    pool.touch(blocks[:1])
    manager._stage_external_host_blocks("r", blocks, allow_growth=True)
    assert [block.ref_cnt for block in blocks] == [2, 1]
    assert pool.get_num_free_blocks() == free_before - 2
    assert not manager.req_to_blocks.get("r")
    assert "r" not in coordinator.request_states
    assert "r" not in coordinator._pending_imports
    with pytest.raises(ValueError, match="Invalid or already attached"):
        manager._stage_external_host_blocks("r", blocks, allow_growth=True)
    assert [block.ref_cnt for block in blocks] == [2, 1]

    manager.free("r")
    assert [block.ref_cnt for block in blocks] == [1, 0]
    assert pool.get_num_free_blocks() == free_before - 1
    manager.free("r")
    assert [block.ref_cnt for block in blocks] == [1, 0]
    pool.free_blocks(blocks[:1])
    assert pool.get_num_free_blocks() == free_before


def test_refusals_leave_exact_host_pool_and_caller_refs_untouched(owners):
    coordinator, other = owners
    manager = coordinator.host_manager
    own = manager.block_pool
    foreign = other.host_manager.block_pool
    own_live, stale = own.get_new_blocks(2)
    own.free_blocks((stale,))
    (foreign_live,) = foreign.get_new_blocks(1)
    forged = replace(own_live)
    malformed_pool_handle = KVCacheBlock(own_live.block_id, pool=own, ref_cnt=1)
    free_before = own.get_num_free_blocks()
    for request_id, blocks, growth in (
        ("r", (foreign_live,), True),
        ("r", (stale,), True),
        ("r", (own.null_block,), False),
        ("r", (own_live, own_live), True),
        ("r", (forged,), True),
        ("r", (malformed_pool_handle,), True),
        ("r", (own_live,), None),
        (4, (own_live,), True),
    ):
        with pytest.raises(ValueError, match="Invalid or already attached"):
            manager._stage_external_host_blocks(request_id, blocks, allow_growth=growth)
        assert not manager._attached_host_blocks
        assert own_live.ref_cnt == foreign_live.ref_cnt == 1
        assert stale.ref_cnt == 0
        assert own.get_num_free_blocks() == free_before
    own.free_blocks((own_live,))
    foreign.free_blocks((foreign_live,))
