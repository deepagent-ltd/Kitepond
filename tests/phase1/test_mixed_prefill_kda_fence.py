# SPDX-License-Identifier: Apache-2.0
"""Use the native worker's aligned KDA seed with mixed P terminal pages."""

from dataclasses import replace
from time import monotonic_ns
from types import SimpleNamespace

import pytest
import torch

from kitepond.core.readiness import ReadyAttempt
from kitepond.integrations.vllm.glm_dp_prefill_views import native_kda_block_at_boundary
from kitepond.integrations.vllm.glm_mixed_prefill_entry import MixedPrefillRole
from kitepond.integrations.vllm.glm_mixed_prefill_lifetime import reserve_mixed_prefill
from kitepond.integrations.vllm.glm_mixed_prefill_state_restore import _destinations
from kitepond.integrations.vllm.glm_mixed_return_state import MixedPrefillReservation
from kitepond.integrations.vllm.terminal_checkpoint import (
    TerminalCacheGroup,
    TerminalPinLease,
    TerminalTransferIdentity,
)
from kitepond.models.glm5next.import_recipe import part_role
from kitepond.models.glm5next.layout import CacheIdentity, CacheRole
from vllm import SamplingParams
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


LAYER = "language_model.model.layers.0.self_attn"
CONV = (6, 24576)
RECURRENT = (64, 128, 128)
CHECKPOINT = MambaSpec(
    block_size=256,
    shapes=(CONV, RECURRENT),
    dtypes=(torch.bfloat16, torch.float32),
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    mamba_cache_mode="align",
    num_speculative_blocks=3,
)
ALIGNED_TABLE = (0,) * 15 + (5, 9, 12, 15, 16)


def reservation(boundary, blocks):
    request = ReadyAttempt("P-target", "forward", 8, "b" * 64)
    return MixedPrefillReservation(
        request.request_id, "P_dp2", "P-boot", 2,
        "c" * 64, boundary, (TerminalCacheGroup(0, "device", (LAYER,), blocks),),
        request,
    )


def cache(spec=CHECKPOINT):
    return KVCacheConfig(32, [], [KVCacheGroupSpec([LAYER], spec)])


def native_seed(boundary, blocks):
    # The same official Worker method that receives the NewRequestData after
    # the parked request has a real forward step. CPU arrays stand in for its
    # device book-keeping only, with no mocked selection.
    state = object.__new__(MambaHybridModelState)
    state.cache_config = SimpleNamespace(block_size=16, mamba_block_size=256)
    state._align_mode = True
    state.rope_state = None
    state.prompt_embeds_state = None
    state.num_accepted_tokens_gpu = torch.zeros(2, dtype=torch.int32)
    state._mamba_state_idx_gpu = torch.zeros(2, dtype=torch.int32)
    ids = [11] * (boundary + 64)
    request = Request("P-target", ids, SamplingParams(max_tokens=1), None)
    request.num_computed_tokens = boundary
    native = NewRequestData.from_request(request, (list(blocks),), ids)
    state.add_request(1, native)
    assert state.num_accepted_tokens_gpu[1].item() == 1
    return native.block_ids[0][state._mamba_state_idx_gpu[1].item()]


def assert_destinations(native_cache, native_reservation, block):
    destinations = _destinations(native_cache, native_reservation)
    assert destinations == {
        part_role(CacheIdentity(LAYER, CacheRole.KDA_CONV, "target")): (0, block, CONV),
        part_role(CacheIdentity(LAYER, CacheRole.KDA_RECURRENT, "target")): (0, block, RECURRENT),
    }


@pytest.mark.parametrize(("boundary", "expected"), [(4096, 5), (4097, 9), (4099, 9)])
def test_signed_boundary_watermark_matches_native_worker_seed(boundary, expected):
    assert native_seed(boundary, ALIGNED_TABLE) == expected
    assert native_kda_block_at_boundary(CHECKPOINT, ALIGNED_TABLE, boundary) == expected
    assert_destinations(cache(), reservation(boundary, ALIGNED_TABLE), expected)


def test_apc_off_retains_k0_slot_zero_for_the_same_long_boundary():
    legacy = replace(CHECKPOINT, mamba_cache_mode="none")
    assert_destinations(cache(legacy), reservation(4097, (6, 9, 10, 11)), 6)


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [
        ((0,) * 16, "no retained"),
        ((0,) * 20, "no retained"),
        ((0,) * 16 + (9, 9, 12, 15), "aliases"),
        ((0,) * 16 + (32, 9, 12, 15), "lacks its physical"),
    ],
)
def test_invalid_parked_kda_allocation_cannot_produce_spans(blocks, reason):
    with pytest.raises(ValueError, match=reason):
        _destinations(cache(), reservation(4097, blocks))


def test_other_kda_checkpoints_cannot_use_this_aligned_wire_profile():
    for changed in (
        replace(CHECKPOINT, block_size=512),
        replace(CHECKPOINT, num_speculative_blocks=2),
    ):
        with pytest.raises(ValueError, match="checkpoint geometry"):
            _destinations(cache(changed), reservation(4097, ALIGNED_TABLE))



def test_native_external_allocation_holds_the_seed_and_refuses_shared_page():
    role = MixedPrefillRole("P", "P-boot", "D", "D-boot", "127.0.0.1", 2, 2)
    identity = TerminalTransferIdentity(
        "D-donor", "reverse", 7, "D", "D-boot", "a" * 64, "b" * 64,
        monotonic_ns() + 10_000_000_000,
    )
    boundary = 4097
    lease = TerminalPinLease(identity, 1, boundary, boundary + 1, "c" * 64, 17, ())
    attempt = ReadyAttempt("P-target", "forward", 8, "d" * 64)
    request = Request(
        attempt.request_id, [11] * (boundary + 64),
        SamplingParams(max_tokens=1, extra_args={
            "kv_transfer_params": {"transfer_id": attempt.transfer_id},
        }),
        None,
    )
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.num_computed_tokens = boundary
    pool = BlockPool(32, enable_caching=True, hash_block_size=16)
    manager = MambaManager(
        CHECKPOINT, pool, enable_caching=True, kv_cache_group_id=0,
        scheduler_block_size=256,
    )
    key = request.request_id
    manager.add_local_computed_blocks(key, (), 0, boundary)
    manager.allocate_external_computed_blocks(key, 0, boundary)
    manager.allocate_new_blocks(key, boundary, boundary)
    pages = manager.req_to_blocks[key]
    blocks = KVCacheBlocks((pages,))
    native_cache = cache()

    try:
        actual = reserve_mixed_prefill(role, request, lease, attempt, blocks, native_cache)
        assert actual.groups[0].block_ids == tuple(page.block_id for page in pages)
        assert actual.groups[0].block_ids[0] == 0
        block = pages[16]
        assert block.ref_cnt == 1 and not block.is_null
        assert block.block_id == native_seed(boundary, actual.groups[0].block_ids)
        assert_destinations(native_cache, actual, block.block_id)
        with pytest.raises(ValueError, match="waiting request or source"):
            reserve_mixed_prefill(
                replace(role, d_boot_id="other-D-boot"), request, lease, attempt, blocks, native_cache,
            )
        pool.touch([block])
        try:
            with pytest.raises(ValueError, match="private native device pages"):
                reserve_mixed_prefill(role, request, lease, attempt, blocks, native_cache)
        finally:
            pool.free_blocks([block])
    finally:
        manager.free(key)
    assert pool.get_num_free_blocks() == 31
