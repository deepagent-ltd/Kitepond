# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the Full GLM DCP8 APC publication contract on CPU."""

from functools import reduce
from types import SimpleNamespace

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import connector
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.hisparse.dcp_layout import full_dcp8_apc_enabled
from vllm.v1.kv_cache_interface import (
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

RANKS = 8
PHYSICAL_ROWS = 64
LOGICAL_PAGE = PHYSICAL_ROWS * RANKS
PROMPT_LENGTH = 3 * LOGICAL_PAGE + 1


@pytest.fixture
def full_cache():
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="GlmMoeDsaForCausalLM",
            quantization="modelopt_mixed",
            max_model_len=8 * LOGICAL_PAGE,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, mamba_cache_mode="none"
        ),
        attention_config=SimpleNamespace(
            enable_glm53_full_dcp8=True,
            enable_glm_flash_dcp8_mtp3=False,
            hisparse_config=SimpleNamespace(enable_dcp8=True),
        ),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=True, max_num_seqs=4, async_scheduling=False
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector", kv_role="kv_both"
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=RANKS,
            decode_context_parallel_size=RANKS,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            cp_kv_cache_interleave_size=4,
            dcp_kv_cache_interleave_size=4,
            dcp_comm_backend="ag_rs",
            dcp_q_replicate=False,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            enable_elastic_ep=False,
        ),
        max_in_flight_tokens=4 * LOGICAL_PAGE,
        num_speculative_tokens=3,
        num_lookahead_tokens=3,
    )
    # Representative target/draft and indexer layer groups with native Full
    # geometry. Only block IDs are allocated, so no GPU backing is needed.
    source = MLAAttentionSpec(
        block_size=PHYSICAL_ROWS,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        state_content_bytes=656,
        dcp_sharded=True,
    )
    indexer = MLAAttentionSpec(
        block_size=PHYSICAL_ROWS,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
        dcp_sharded=True,
    )
    cache = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        hisparse_host_num_blocks=32,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["target", "draft"],
                source,
                role=KVCacheGroupRole.HISPARSE_SOURCE,
                host_resident=True,
            ),
            KVCacheGroupSpec(["indexer"], indexer, role=KVCacheGroupRole.HISPARSE_INDEXER),
            KVCacheGroupSpec(
                ["resident"],
                HiSparseResidentSpec(
                    block_size=PHYSICAL_ROWS,
                    page_size=source.page_size_bytes,
                    dcp_sharded=True,
                ),
            ),
            KVCacheGroupSpec(
                ["hot"],
                HiSparseHotSpec(
                    block_size=PHYSICAL_ROWS,
                    page_size=source.page_size_bytes,
                    blocks_per_request=2,
                ),
            ),
        ],
    )
    assert full_dcp8_apc_enabled(config)
    register_all_kvcache_specs(config)
    manager = KVCacheManager(
        kv_cache_config=cache,
        max_model_len=config.model_config.max_model_len,
        scheduler_block_size=LOGICAL_PAGE,
        hash_block_size=LOGICAL_PAGE,
        max_in_flight_tokens=config.max_in_flight_tokens,
        enable_caching=True,
        dcp_world_size=RANKS,
    )
    native_connector = connector.HiSparseConnector(
        config, KVConnectorRole.SCHEDULER, cache
    )
    native_connector.bind_kv_cache_manager(manager)
    scheduler = native_connector.connector_scheduler
    assert scheduler is not None
    coordinator = scheduler.coordinator
    assert coordinator is not None
    assert coordinator.publication_rank_mask == (1 << RANKS) - 1
    assert coordinator.restore_local_partial_tail is False
    return manager, scheduler, coordinator


def request(request_id, prompt_length=PROMPT_LENGTH):
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=[token % 100 for token in range(prompt_length)],
        sampling_params=SamplingParams(temperature=0, max_tokens=32),
        pooling_params=None,
        block_hasher=get_request_block_hasher(LOGICAL_PAGE, sha256),
    )


def plan_publication(manager, scheduler, source):
    scheduled_tokens = 3 * LOGICAL_PAGE
    assert manager.allocate_slots(source, scheduled_tokens) is not None
    scheduler.requests[source.request_id] = source
    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[source.request_id], num_computed_tokens=[0], new_block_ids=[]
        ),
        num_scheduled_tokens={source.request_id: scheduled_tokens},
    )
    metadata = scheduler.build_connector_meta(output)
    transfers = metadata.command.page_transfers
    assert len(transfers) == 3
    assert all(transfer.explicit_host_copy for transfer in transfers)
    return [transfer.transfer_id for transfer in transfers]


def settle(scheduler, transfer_ids, ranks, *, enqueue=True, complete=True):
    def receipt(rank):
        counts = dict.fromkeys(transfer_ids, 1)
        evidence = dict.fromkeys(transfer_ids, 1 << rank)
        return connector.HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts=counts if enqueue else {},
            completed_transfer_counts=counts if complete else {},
            enqueued_transfer_ranks=evidence if enqueue else {},
            completed_transfer_ranks=evidence if complete else {},
        )

    merged = reduce(lambda left, right: left.aggregate(right), map(receipt, ranks))
    scheduler.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=merged))


def test_full_apc_needs_all_distinct_writers(full_cache):
    manager, scheduler, coordinator = full_cache
    source = request("source")
    observer = request("observer")
    transfer_ids = plan_publication(manager, scheduler, source)

    settle(scheduler, transfer_ids, [*range(RANKS - 1), 0, 0])
    assert manager.get_computed_blocks(observer)[1] == 0
    assert all(
        not coordinator.pending_spills[transfer_id].enqueue_applied
        for transfer_id in transfer_ids
    )

    settle(scheduler, transfer_ids, [RANKS - 1], enqueue=False)
    assert manager.get_computed_blocks(observer)[1] == 0
    settle(scheduler, transfer_ids, [RANKS - 1], complete=False)
    assert manager.get_computed_blocks(observer)[1] == 3 * LOGICAL_PAGE
    assert not coordinator.pending_spills


def test_full_apc_late_copy_completion_cannot_publish_after_cancel(full_cache):
    manager, scheduler, coordinator = full_cache
    source = request("canceled")
    observer = request("observer")
    transfer_ids = plan_publication(manager, scheduler, source)
    settle(scheduler, transfer_ids, range(RANKS - 1))

    source.status = RequestStatus.FINISHED_ABORTED
    manager.free(source)
    assert manager.get_computed_blocks(observer)[1] == 0
    assert all(transfer_id in coordinator.pending_spills for transfer_id in transfer_ids)

    settle(scheduler, transfer_ids, [RANKS - 1])
    assert manager.get_computed_blocks(observer)[1] == 0
    assert not coordinator.pending_spills


def test_full_apc_does_not_publish_rejected_boundary_page(full_cache):
    manager, scheduler, coordinator = full_cache
    proposed = 4 * LOGICAL_PAGE + 1
    committed = proposed - 2
    source = request("boundary", proposed)
    observer = request("observer", proposed)
    assert manager.allocate_slots(source, proposed, delay_cache_blocks=True) is not None
    manager.cache_blocks(source, committed)
    coordinator.plan_prefix_materialization(source.request_id, committed)

    transfers = coordinator.spills_to_send
    assert len(transfers) == 3
    assert all(transfer.explicit_host_copy for transfer in transfers)
    settle(scheduler, [transfer.transfer_id for transfer in transfers], range(RANKS))
    assert manager.get_computed_blocks(observer)[1] == 3 * LOGICAL_PAGE
