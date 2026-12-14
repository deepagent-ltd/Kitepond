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


def check_shape(rows, width, prefill, dcp=1):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        _TOPK_WORKSPACE_BYTES,
        _merge_candidates_kernel,
        _pack_candidates_kernel,
        _topk,
    )

    k = 512
    scores = torch.empty((rows, width), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    workspace = torch.empty(_TOPK_WORKSPACE_BYTES, device="cuda", dtype=torch.uint8)
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)

    if dcp > 1:
        packed = torch.empty((dcp, rows, k), dtype=torch.int64, device="cuda")

    def select():
        if dcp == 1:
            _topk(scores, lengths, k * 4, 4, output, workspace, "auto", prefill)
            return
        for rank in range(dcp):
            local = scores[:, rank::dcp].contiguous()
            visible = (lengths + dcp - 1 - rank) // dcp
            _topk(local, visible, k * 4, 4, output, workspace, "auto", prefill, sort_output=False)
            _pack_candidates_kernel[(rows,)](
                local, output, packed[rank], local.stride(0), rank, dcp, k,
            )
        _merge_candidates_kernel[(rows,)](packed, output, rows, dcp, k)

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


def check_paged_selection(rows=4, width=1048576 // 4, *, prefill_only=False):
    """Compare sharded FP8 scoring against the original full-prefix kernels."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    page, dcp = 432, 4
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

    class Gather:
        world_size = dcp

        def __init__(self):
            self.chunks = {}
            self.offset = 0

        def all_gather(self, packed, dim):
            # Match each chunk across ranks, including a short final chunk.
            parts = self.chunks.setdefault(self.offset, [])
            assert len(parts) == self.rank_in_group
            parts.append(packed)
            self.offset += packed.shape[0]
            return torch.cat(parts + [packed] * (dcp - len(parts)), dim=dim)

    for prefill in ((True,) if prefill_only else (False, True)):
        expected = select(keys.view(-1, page, 1, 128), lengths, 1, prefill)
        group = Gather()
        with patch.object(ops, "get_dcp_group", return_value=group):
            for rank in range(dcp):
                group.rank_in_group = rank
                group.offset = 0
                shard = keys[rank::dcp].contiguous().view(-1, page, 1, 128)
                actual = select(shard, (lengths + dcp - 1 - rank) // dcp, dcp, prefill)
                assert group.offset == rows
        if rows > ops._DCP_MAX_CHUNK_ROWS:
            assert len(group.chunks) > 1
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print(f"QSA paged FP8 selection matched at {width * 4:,} tokens, prefill={prefill}")


def check_dcp_hot_slots():
    """Compare compact local slots with logical NVFP4 attention on every rank."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton
    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices

    k, page, size = 512, 576, 4
    lengths = torch.tensor(
        [0, 1, 2, 3, 4, 5, 63, 64, 2047, 2048, 2049, 2050, 2051, 2052,
         2303, 2304, 2305, 1048573, 1048574, 1048575, 1048576],
        device="cuda", dtype=torch.int64,
    )
    positions = lengths - 1
    rows = positions.numel()
    visible = lengths // size
    selected = torch.arange(k, device="cuda")[None, :]
    # Full rows can pick nonadjacent blocks anywhere in a long prefix.
    stride = torch.where(visible > 65536, 113, 1)
    ids = (visible[:, None] - 1 - selected * stride[:, None]).clamp_min(-1).int()
    table = torch.randperm(456, device="cuda", dtype=torch.int32)[None, :] + 1
    cache = torch.randint(256, (457, page, 2, 288), device="cuda", dtype=torch.uint8)
    key, value = cache.split(144, dim=-1)
    key[..., 128:] = value[..., 128:] = 0x38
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
        slots = table[0, local.clamp_min(0) // page] * page + local % page
        slots.masked_fill_(local < 0, -1)

        def attend(indices, physical):
            out = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
            qsa_nvfp4_triton(
                q, key, value, indices, table, reqs, positions, size, out, out,
                physical_slots=physical, dcp_size=size, dcp_rank=rank, output_lse=lse,
            )
            return out, lse

        actual = attend(slots, True)
        reference = attend(ids, False)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    print("QSA compact DCP hot slots matched logical NVFP4 attention and LSE")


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
        for rows, width, prefill in ((4, 262144, False), (64, 256, True), (64, 4096, True)):
            check_shape(rows, width, prefill, dcp=4)
        check_paged_selection()
        check_paged_selection(rows=1057, width=4097, prefill_only=True)
        check_dcp_hot_slots()


if __name__ == "__main__":
    main()
