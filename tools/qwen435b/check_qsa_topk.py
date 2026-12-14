#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 QSA block selection and graph replay in the SM120 overlay."""

from unittest.mock import patch

import torch

from kitepond.models.qwen435b.runtime import verify_qwen4_runtime


def reference(scores, lengths, k):
    # A stable descending sort breaks score ties in favor of earlier blocks.
    # Use a full sort as an independent oracle, including for partial rows.
    valid = torch.arange(scores.size(1), device=scores.device) < lengths[:, None]
    order = torch.argsort(scores.masked_fill(~valid, -torch.inf), descending=True, stable=True)
    kept = order[:, :k]
    kept = kept.masked_fill(kept >= lengths[:, None], -1)
    kept = torch.nn.functional.pad(kept, (0, k - kept.size(1)), value=-1)
    return kept.sort(descending=True).values.to(torch.int32)


class Gather:
    def __init__(self, dcp):
        self.world_size = dcp
        self.chunks = {}
        self.offset = 0

    def all_gather(self, packed, dim):
        # Match each chunk across ranks, including a short final chunk.
        parts = self.chunks.setdefault(self.offset, [])
        assert len(parts) == self.rank_in_group
        parts.append(packed)
        self.offset += packed.shape[0]
        return torch.cat(parts + [packed] * (self.world_size - len(parts)), dim=dim)


def check_shape(rows, width, prefill, dcp=1):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    k = 512
    scores = torch.empty((rows, width), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    workspace = torch.empty(ops._TOPK_WORKSPACE_BYTES, device="cuda", dtype=torch.uint8)
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)

    def select():
        if dcp == 1:
            ops._topk(scores, lengths, k * 4, 4, output, workspace, "auto", prefill)
            return
        group = Gather(dcp)
        with patch.object(ops, "get_dcp_group", return_value=group):
            for rank in range(dcp):
                group.rank_in_group = rank
                group.offset = 0
                local = scores[:, rank::dcp].contiguous()
                visible = (lengths + dcp - 1 - rank) // dcp
                ops._topk(
                    local, visible, k * 4, 4, output, workspace, "auto", prefill,
                    sort_output=False,
                )
                ops._merge_dcp_topk(local, output)
        item_bytes = 6 if width // dcp < 131072 else 8
        assert all(p.nbytes == rows * k * item_bytes for p in group.chunks[0])

    scores.zero_()
    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        select()

    for i in range(3):
        # Replay with different live lengths, including padding rows. Poison
        # masked columns so any selection outside the causal window is visible.
        if i:
            scores.normal_()
            if dcp > 1:
                scores.relu_()
                # Exercise high local ID bits and the final wide candidate.
                scores[:, -dcp:] = 16
            if i == 1:
                scores.mul_(8).round_()
            limits = [-1, 0, 37, k - 1, k, k + 1, width - 1, width + 1]
            lengths.copy_(torch.tensor(
                [limits[(j + 4 * (i - 1)) % len(limits)] for j in range(rows)],
                device=scores.device, dtype=lengths.dtype,
            ))
        scores.masked_fill_(torch.arange(width, device=scores.device) >= lengths[:, None], torch.inf)
        expected = reference(scores, lengths, k)
        for _ in range(3):
            output.fill_(-2)
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    print(f"QSA top-k passed for {rows} rows, {width} columns, prefill={prefill}, DCP={dcp}")


def check_paged_selection(page, block_bytes, rows=4, width=1048576 // 4, *, prefill_only=False):
    """Compare sharded FP8 scoring against the original full-prefix kernels."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    dcp = 4
    local_pages = (width + page * dcp - 1) // (page * dcp)
    query = torch.randn(rows, 4, 128, device="cuda").to(torch.float8_e4m3fn)
    keys = torch.randn(local_pages * page * dcp, 1, 128, device="cuda").to(query.dtype)
    lengths = torch.arange(width - rows + 1, width + 1, device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, rows], device="cuda", dtype=torch.int32)

    def select(cache, visible, size, prefill):
        table = torch.arange(cache.shape[0], device="cuda", dtype=torch.int32)[None, :]
        out = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
        if prefill:
            ops.qsa_select_paged_prefill(
                query, cache, table, starts, visible, 2048, 4, rows, out, width * 4,
                dcp_size=size,
            )
        else:
            ops.qsa_select_paged_decode(
                query, cache, table, visible, 2048, 4, rows, out, dcp_size=size,
            )
        return out

    # The compressed keys occupy a slice of the hybrid slab. Check that
    # both kernels cross a physical page using the slab stride.
    slab = torch.empty((local_pages, block_bytes), device="cuda", dtype=keys.dtype)
    shard = slab[:, -page * 128:].view(local_pages, page, 1, 128)
    for prefill in ((True,) if prefill_only else (False, True)):
        expected = select(keys.view(-1, page, 1, 128), lengths, 1, prefill)
        group = Gather(dcp)
        with patch.object(ops, "get_dcp_group", return_value=group):
            for rank in range(dcp):
                group.rank_in_group = rank
                group.offset = 0
                shard.copy_(keys[rank::dcp].view(-1, page, 1, 128))
                actual = select(shard, (lengths + dcp - 1 - rank) // dcp, dcp, prefill)
                assert group.offset == rows
        if rows > ops._DCP_MAX_CHUNK_ROWS:
            assert len(group.chunks) > 1
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print(f"QSA paged FP8 selection matched at {width * 4:,} tokens, prefill={prefill}, page={page}")


def check_dcp_hot_slots(page, block_bytes):
    """Compare compact local slots with logical NVFP4 attention on every rank."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton
    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices
    from vllm.v1.hisparse.runtime import PagedCacheView

    k, size = 512, 4
    lengths = torch.tensor(
        [0, 1, 2, 3, 4, 5, 63, 64, 1279, 1280, 1281, 2047, 2048, 2049, 2050,
         2051, 2052, 2303, 2304, 2305, 6399, 6400, 6401, 1048573, 1048574,
         1048575, 1048576],
        device="cuda", dtype=torch.int64,
    )
    positions = lengths - 1
    rows = positions.numel()
    visible = lengths // size
    selected = torch.arange(k, device="cuda")[None, :]
    # Full rows can pick nonadjacent blocks anywhere in a long prefix.
    stride = torch.where(visible > 65536, 113, 1)
    ids = (visible[:, None] - 1 - selected * stride[:, None]).clamp_min(-1).int()
    pages = (1048576 + size * page - 1) // (size * page)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)[None, :] + 1
    raw = torch.randint(256, ((pages + 1) * block_bytes,), device="cuda", dtype=torch.uint8)
    view = PagedCacheView.bind(
        raw, dtype=torch.uint8, row_width=576, byte_offset=page * 576,
        block_stride=block_bytes, num_blocks=pages + 1, block_size=page,
    )
    cache = view.cache.view(pages + 1, page, 2, 288)
    key, value = cache.split(144, dim=-1)
    for tensor in (key, value):
        tensor[..., 128:].random_(20, 63)
    q = torch.randn((rows, 16, 256), device="cuda", dtype=torch.bfloat16)
    reqs = torch.zeros(rows, device="cuda", dtype=torch.int32)
    local = torch.empty((rows, k + 1), dtype=torch.int32, device="cuda")
    counts = torch.empty_like(lengths, dtype=torch.int32)
    columns = torch.arange(k + 1, device="cuda")
    for rank in range(size):
        expand_qsa_block_indices(
            ids, positions, size, local, valid_counts_out=counts, dcp_size=size, dcp_rank=rank,
        )
        # Every full block contributes one row. Only the owner of a
        # completed tail token may add that row.
        expected = torch.nn.functional.pad(ids, (0, 1), value=-1)
        tail = (lengths % size > rank)[:, None] & (
            columns == visible.clamp_max(k)[:, None]
        )
        expected = torch.where(tail, visible.int()[:, None], expected)
        torch.testing.assert_close(local, expected, rtol=0, atol=0)
        torch.testing.assert_close(counts, (expected >= 0).sum(1).int(), rtol=0, atol=0)
        slots = table[0, local.clamp_min(0) // page] * view.attention_block_stride + local % page
        slots.masked_fill_(local < 0, -1)

        def attend(indices, physical, world_size=size, owner=rank):
            out = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
            kv = view.attention_cache.view(-1, page, 2, 288) if physical else cache
            qsa_nvfp4_triton(
                q, *kv.split(144, dim=-1), indices, table, reqs, positions, size, out, out,
                physical_slots=physical, dcp_size=world_size, dcp_rank=owner, output_lse=lse,
            )
            return out, lse

        actual = attend(slots, True)
        # The logical and compact paths share the DCP row optimization.
        # Also run the unsharded kernel on all original selection columns.
        expanded = slots.new_full((rows, k * size + size - 1), -1)
        owned = expanded[:, rank::size]
        owned.copy_(slots[:, :owned.shape[1]])
        reference = attend(expanded, True, 1, 0)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        torch.testing.assert_close(attend(ids, False), reference, atol=0, rtol=0)
    print(f"QSA compact DCP hot slots matched logical NVFP4 attention and LSE, page={page}")


def check_short_prefill():
    """Replay packed host/resident gathers with shared prefix pages and a decode offset."""
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import gather_nvfp4_resident_rows
    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import _stage_selected_nvfp4
    from vllm.v1.hisparse.runtime import (
        HiSparseCacheHandle, HiSparseRuntime, PagedCacheView,
        build_hisparse_prefill_staging_plan,
    )

    page, width, stride = 320, 576, 563328
    host = torch.empty((45, page, width), dtype=torch.uint8, pin_memory=True).random_()
    table = torch.arange(1, 49, dtype=torch.int32, device="cuda").view(2, 24)
    table[1, :4] = table[0, :4]
    table[1, 4:] -= 4
    lengths = torch.full((2,), page * 24, dtype=torch.int32, device="cuda")
    plan = build_hisparse_prefill_staging_plan(table, lengths, page, 48, first_request=2)
    runtime = SimpleNamespace(
        request_state_indices=torch.tensor([2, 3, 1, 0], device="cuda"),
        cache_ops=torch.ops._C_cache_ops, gather_resident_rows=gather_nvfp4_resident_rows,
        prefill_staging_context_tokens=None,
    )
    handle = HiSparseCacheHandle(runtime)
    raw = torch.randint(256, (9 * stride,), dtype=torch.uint8, device="cuda")
    handle.view = PagedCacheView.bind(
        raw, dtype=torch.uint8, row_width=width, byte_offset=page * width,
        block_stride=stride, num_blocks=9, block_size=page,
    )
    handle.block_table = torch.zeros_like(table)
    handle.block_table[:, -4:] = torch.arange(1, 9, device="cuda").view(2, 4)
    handle.ensure_prefill_gpu_sources(plan)
    full = HiSparseRuntime.gather_prefill_cache(runtime, host, plan, handle.view.cache)
    plan = build_hisparse_prefill_staging_plan(
        table, lengths, page, 48, first_request=2, host_blocks=host.shape[0],
    )
    handle.ensure_prefill_gpu_sources(plan)
    for tensor in (plan.row_ids, plan.dst_rows, plan.miss_mask, plan.gpu_row_ids):
        assert tensor.numel() == host.shape[0] * page
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    bounded = HiSparseRuntime.gather_prefill_cache(runtime, host, plan, handle.view.cache)
    # Compare the 44 distinct data pages against their independent sources.
    gpu = plan.gpu_row_ids[0]
    src = plan.row_ids[0]
    valid = src >= page
    assert valid.sum() == (host.shape[0] - 1) * page
    data = bounded.view(-1, width)
    assert torch.equal(data[valid], full.view(-1, width)[:valid.numel()][valid])
    cpu = valid & (gpu < 0)
    assert torch.equal(data[cpu], host.view(-1, width).cuda()[src[cpu]])
    ids = gpu[gpu >= 0]
    assert ids.numel() == 8 * page
    assert torch.equal(data[gpu >= 0], handle.view.cache[ids // page, ids % page])
    reqs = torch.arange(12, dtype=torch.int32, device="cuda") // 6
    requests = reqs + plan.first_request
    positions = page * 24 * 4 - 6 + torch.arange(12, device="cuda") % 6
    selected = torch.randint(0, page * 24 - 2, (12, 512), dtype=torch.int32, device="cuda")
    selected[:, :5] = torch.tensor([-1, 0, 319, 320, page * 24 - 3], device="cuda")
    for rank in range(4):
        def stage():
            return _stage_selected_nvfp4(handle, plan, requests, positions, selected, rank, host)

        stage()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            staged, slots, _ = stage()
        for index in (0, page * 23):
            selected[:, 6:36] = index
            graph.replay()
            expected = torch.nn.functional.pad(selected, (0, 1), value=-1)
            seq = positions + 1
            expected[:, -1] = torch.where(seq % 4 > rank, seq // 4, -1)
            valid = expected >= 0
            rows = plan.block_table[reqs[:, None], expected.clamp_min(0) // page] * page
            source, dest = (rows + expected % page)[valid], slots[valid]
            assert torch.equal(slots >= 0, valid)
            assert dest.max() < slots.numel() and dest.unique().numel() == source.unique().numel()
            assert torch.equal(staged.view(-1, width)[dest], full.view(-1, width)[source])
    print("QSA short prefill replay matched packed NVFP4 host and resident rows")


def main():
    verify_qwen4_runtime()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("The Qwen4 selection check requires SM120")
    torch.manual_seed(5143)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, width, prefill in (
            (4, 262144, False), (64, 262144, False),
            (64, 64, True), (64, 512, True), (64, 576, True),
            (64, 3136, True), (64, 262144, True),
        ):
            check_shape(rows, width, prefill)
        for rows, width, prefill in (
            (4, 262144, False), (64, 256, True), (64, 4096, True),
            (4, 4 * 65600, False), (4, 4 * 131072, False),
        ):
            check_shape(rows, width, prefill, dcp=4)
        # TP4/DCP4 with HiSparse, without HiSparse and the former layout.
        for page, block_bytes in ((400, 563328), (144, 3852288), (432, 663552)):
            check_paged_selection(page, block_bytes)
        check_paged_selection(400, 563328, rows=1057, width=4097, prefill_only=True)
        check_dcp_hot_slots(320, 563328)
        check_dcp_hot_slots(576, 663552)
        check_short_prefill()


if __name__ == "__main__":
    main()
