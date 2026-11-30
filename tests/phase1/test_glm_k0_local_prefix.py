# SPDX-License-Identifier: Apache-2.0
"""Carry a real native, locally cached KDA checkpoint into signed P K0."""

from dataclasses import replace
from hashlib import sha256
from time import monotonic_ns
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kitepond.integrations.vllm.glm_cold_prefill_admission import ColdPrefillOffer, ColdPrefillPrompt
from kitepond.integrations.vllm.glm_k0_routes import GlmK0Metadata, GlmK0SchedulerRoutes
from kitepond.integrations.vllm.glm_k0_runtime import GlmK0PrefillRuntime
from kitepond.integrations.vllm.glm_mixed_prefill_entry import MixedPrefillRole
from kitepond.integrations.vllm.glm_private_mixed_prefill import GlmPrivateMixedPrefillScheduler
from kitepond.integrations.vllm.glm_private_mixed_prefill_admission import EarlyMixedPrefillAdmission
from kitepond.integrations.vllm.host_authority import NativeHostGrant
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.request import Request


def hashing(payload):
    return sha256(repr(payload).encode()).digest()


def native_request(key, ids, salt="session-a"):
    return Request(
        key, ids,
        SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"transfer_id": f"xfer-{key}"}}),
        None, cache_salt=salt, block_hasher=get_request_block_hasher(256, hashing),
    )


@pytest.fixture()
def native_admission(tmp_path, monkeypatch):
    init_none_hash(hashing)
    p = GlmPrivateMixedPrefillScheduler.__new__(GlmPrivateMixedPrefillScheduler)
    spec = MambaSpec(
        block_size=256, shapes=((6, 24576), (64, 128, 128)), dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN, mamba_cache_mode="align", num_speculative_blocks=3,
    )
    cache = KVCacheConfig(48, [], [KVCacheGroupSpec(["layer.0"], spec)], hash_block_size=256)
    manager = KVCacheManager(cache, 4096, 256, 256, enable_caching=True)
    p.kv_cache_manager = manager
    p.connector = None
    p.requests = {}
    p.scheduler_config = SimpleNamespace(max_num_seqs=2)
    p._private_producer = True
    role = MixedPrefillRole("P", "P-boot", "D", "D-boot", "127.0.0.1", 2, 2)
    key = tmp_path / "key"
    key.touch(mode=0o600)
    key.write_bytes(bytes(range(32)))
    monkeypatch.setenv("KITEPOND_GLM_COLD_PREFILL_KEY_FILE", str(key))
    admission = EarlyMixedPrefillAdmission(p, role)
    p._private_early = admission

    def admit(request):
        prompt = ColdPrefillPrompt.from_tokens(
            request.request_id, request.kv_transfer_params["transfer_id"], 8,
            list(request.prompt_token_ids),
        )
        grant = NativeHostGrant(
            "D", "D-boot", prompt.request_id, prompt.transfer_id, prompt.epoch,
            0, prompt.tokens, (), (1,), None,
        )
        envelope = admission._control.export_offer(
            ColdPrefillOffer(prompt, grant, "P-boot", monotonic_ns() + 45_000_000_000)
        )
        admission.authorize_cold(request, envelope)
        route = admission.producer_route(request)
        moon = object.__new__(MooncakeConnectorScheduler)
        moon.kv_cache_config = cache
        moon.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
        moon._truncate_mamba_request_for_prefill(request)
        route.verify_truncation(request)
        p.requests[request.request_id] = request
        return route

    seeds = list(range(512))
    donor = native_request("prior", seeds)
    assert manager.allocate_slots(donor, len(seeds)) is not None
    manager.free(donor)
    manager.new_step_starts()
    return p, admission, role, admit


def prepare_first(native_admission):
    p, admission, role, admit = native_admission
    request = native_request("same-session", list(range(777)))
    route = admit(request)
    blocks, hit, _, diverged = p._get_local_prefix_cache_hit(request)
    assert hit == 512 and not diverged
    assert admission.matched_tokens(request, hit) == (0, False)
    manager = p.kv_cache_manager
    assert manager.allocate_slots(request, 64, hit, blocks) is not None
    request.num_computed_tokens = hit
    native = NewRequestData.from_request(
        request, manager.get_blocks(request.request_id).get_block_ids(),
        list(request.prompt_token_ids),
    )
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [native]
    out.num_scheduled_tokens = {request.request_id: 64}
    routes = GlmK0SchedulerRoutes()
    routes.stage(request, route)
    return p, admission, role, request, route, native, out, routes


def test_actual_apc_first_chunk_carries_only_verified_local_frontier(native_admission):
    p, admission, role, request, route, native, out, routes = prepare_first(native_admission)
    metadata = routes.build(out, MooncakeConnectorMetadata(), local_prefix=admission.first_local_prefix)
    [chunk] = metadata.chunks
    proof = chunk.local_prefix
    assert (chunk.start, chunk.end, chunk.route.imported_tokens) == (512, 576, 0)
    assert proof.attempt == route.ticket.attempt
    assert proof.held_pages == ((0, 1, native.block_ids[0][1]),)
    proof.verify_new_request(native)
    assert admission.first_local_prefix(request, native) is None

    batch = SimpleNamespace(
        num_draft_tokens=0, num_reqs=1, req_ids=[request.request_id],
        idx_mapping_np=np.array([0]), num_computed_tokens_np=np.array([512]),
        num_scheduled_tokens=np.array([64]), prefill_len_np=np.array([route.valid_tokens]),
        is_prefilling_np=np.array([True]),
    )
    runtime = GlmK0PrefillRuntime("a" * 64, "b" * 64)
    runtime.bind_resident_authority(
        role.d_engine_id, role.d_boot_id, torch.device("cuda:0"), producer=proof.producer,
    )
    buffer = torch.empty(1, 1)
    for changed in (
        replace(chunk, local_prefix=None),
        replace(chunk, route=replace(route, imported_tokens=512)),
        replace(chunk, local_prefix=replace(proof, producer=("P_dp1", "P-boot", 1))),
        replace(chunk, local_prefix=replace(proof, attempt=replace(proof.attempt, epoch=19))),
        replace(chunk, end=chunk.start + 1),
    ):
        runtime.bind_step(GlmK0Metadata(MooncakeConnectorMetadata(), (changed,), frozenset()))
        with pytest.raises(ValueError, match="causal prefix|admitted checkpoint"):
            runtime.prepare(batch, buffer, buffer)
    runtime.bind_step(metadata)
    assert runtime.prepare(batch, buffer, buffer)[0] == (chunk,)
    with pytest.raises(ValueError, match="already used local prefix"):
        runtime.prepare(batch, buffer, buffer)
    p.kv_cache_manager.free(request)


def test_actual_worker_slot_drift_is_rejected_before_metadata(native_admission):
    p, admission, _, request, _, native, out, routes = prepare_first(native_admission)
    altered = list(native.block_ids[0])
    altered[1] = 0
    out.scheduled_new_reqs = [replace(native, block_ids=(altered,))]
    with pytest.raises(ValueError, match="retained worker pages"):
        routes.build(out, MooncakeConnectorMetadata(), local_prefix=admission.first_local_prefix)
    p.kv_cache_manager.free(request)


def test_foreign_session_and_unsafe_tiny_suffix_do_not_attach_local_proof(native_admission):
    p, admission, _, admit = native_admission
    for request in (
        native_request("different-session", list(range(777)), salt="session-b"),
        native_request("short-final-tail", list(range(518))),
    ):
        admit(request)
        assert p._get_local_prefix_cache_hit(request)[1] == 0
        assert admission.matched_tokens(request, 0) == (0, False)
