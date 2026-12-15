#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 cache grouping and HiSparse decode dispatch in the vLLM overlay."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kitepond.models.qwen435b.runtime import verify_qwen4_runtime
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSACompressedKeyCache,
    QSARawKeyCache,
    _build_qsa_metadata_torch,
    build_qsa_metadata_triton,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import dcp_logits_bytes
from vllm.models.qwen4_exp.nvidia.qsa_hisparse import Qwen4ExpQSAHiSparseMetadataBuilder
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.hisparse.binding import fit_mamba_blocks_to_attention
from vllm.v1.hisparse.layout import _DCPResidentManager
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec


def make_builder(dcp, drafts):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=drafts, max_num_new_slots_for_drafting=0,
        ) if drafts else None,
    )
    spec = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=256, dtype=torch.uint8, dcp_sharded=True,
    )
    return Qwen4ExpQSAHiSparseMetadataBuilder(spec, ["qsa"], config, torch.device("cpu"))


def batch(first, second):
    offsets = torch.tensor([0, first, first + second], dtype=torch.int32)
    lengths = torch.tensor([64 + first, 64 + second], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=offsets, query_start_loc_cpu=offsets,
        seq_lens=lengths, seq_lens_cpu_upper_bound=lengths,
        num_reqs=2, num_actual_tokens=first + second,
        max_query_len=max(first, second), max_seq_len=int(lengths.max()),
        block_table_tensor=torch.arange(4, dtype=torch.int32).view(2, 2),
        slot_mapping=torch.arange(first + second),
        # Supply the runner's mapping so the test needs no CUDA kernels.
        _token_to_req_indices_cache=torch.tensor([0] * first + [1] * second, dtype=torch.int32),
    )


class QSAGroupingTests(unittest.TestCase):
    def test_packed_pages_only_apply_to_the_dcp_hisparse_profile(self):
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

        enabled = object()
        cache = SimpleNamespace(
            cache_dtype="nvfp4", enable_prefix_caching=True, user_specified_block_size=False,
        )
        attention = SimpleNamespace(hisparse_config=enabled)
        config = SimpleNamespace(
            attention_config=attention, cache_config=cache, parallel_config=enabled,
            model_config=SimpleNamespace(
                qwen4_replicates_dcp_kv=lambda parallel: parallel is enabled,
                get_num_kv_heads=lambda parallel: 2, get_head_size=lambda: 256,
            ),
        )
        resolve = Qwen4ExpForConditionalGeneration.get_packed_hybrid_block_size
        for alignment in (1, 16, 64):
            self.assertEqual(resolve(config, 1024, 548864, alignment), 320)
        self.assertEqual(resolve(config, 1024, 548864, 128), 384)
        for obj, field, value in (
            (attention, "hisparse_config", None),
            (cache, "cache_dtype", "auto"),
            (cache, "user_specified_block_size", True),
            (cache, "enable_prefix_caching", False),
            (config, "parallel_config", None),
        ):
            original = getattr(obj, field)
            setattr(obj, field, value)
            self.assertIsNone(resolve(config, 1024, 548864, 64))
            setattr(obj, field, original)

    def test_dcp_prefill_stops_at_the_reusable_state(self):
        parallel = SimpleNamespace(decode_context_parallel_size=4)
        model = SimpleNamespace(qwen4_replicates_dcp_kv=lambda p: p is parallel)
        config = SimpleNamespace(model_config=model, parallel_config=parallel)
        scheduler = SimpleNamespace(
            vllm_config=config,
            cache_config=SimpleNamespace(block_size=320, mamba_block_size=1280, cache_dtype="nvfp4"),
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            block_size=6400, hash_block_size=1280, num_hash_lookahead_tokens=0,
            max_num_scheduled_tokens=8192, mamba_partial_cache_hit=True,
            mamba_shared_prefix_checkpoint=True, mamba_has_prefill_checkpoint_blocks=True,
            mamba_prefill_checkpoint_alignment=1280,
        )

        def chunks(length, start):
            request = SimpleNamespace(
                num_tokens=length, num_prompt_tokens=length, shared_prefix_boundary=0,
                num_computed_tokens=start,
            )
            steps = []
            while request.num_computed_tokens < length:
                budget = min(8192, length - request.num_computed_tokens)
                step = Scheduler._mamba_block_aligned_split(scheduler, request, budget)
                self.assertTrue(0 < step <= budget)
                steps.append(step)
                request.num_computed_tokens += step
            return steps

        # Preserve full intermediate chunks. The final unaligned query
        # needs an explicit stop so the next turn can reuse its state.
        # EngineCore can retain the startup hint even though all workers
        # have already agreed on a larger Mamba state page.
        for hint in (64, 320, 1280, None):
            with self.subTest(mamba_block_size=hint):
                scheduler.cache_config.mamba_block_size = hint
                self.assertEqual(chunks(114688, 0), [8000] * 14 + [1920, 768])
                self.assertEqual(chunks(278528, 272000), [5760, 768])
        scheduler.cache_config.mamba_block_size = 1280
        self.assertEqual(chunks(8192, 0), [8192])
        self.assertEqual(chunks(8192, 7680), [512])
        model.qwen4_replicates_dcp_kv = lambda p: False
        self.assertEqual(chunks(114688, 112000), [2560, 128])

        # Conventional finer hash grids have no dependency on Qwen settings.
        scheduler.cache_config = SimpleNamespace(block_size=1600)
        scheduler.block_size = 1600
        scheduler.hash_block_size = 16
        scheduler.mamba_has_prefill_checkpoint_blocks = False
        self.assertEqual(chunks(3602, 1984), [1216, 400, 2])

    def test_dcp_checkpoints_follow_the_logical_host_page(self):
        def state(config):
            spec = MambaSpec(
                block_size=config.cache_config.mamba_block_size,
                shapes=((16,),), dtypes=(torch.float32,),
            )
            return MambaManager.layer_config(
                spec, enable_prefix_caching=True, num_speculative_blocks=3,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=spec.block_size,
            )

        def grid(dcp=4, sparse=True, packed=True, explicit=False, unit=None, sharded=True):
            parallel = SimpleNamespace(decode_context_parallel_size=dcp)
            config = SimpleNamespace(
                cache_config=SimpleNamespace(
                    block_size=320, mamba_block_size=320, enable_prefix_caching=True,
                    cache_dtype="nvfp4" if packed else "auto",
                    user_specified_block_size=explicit, prefix_match_unit=unit,
                ),
                attention_config=SimpleNamespace(hisparse_config={} if sparse else None),
                model_config=SimpleNamespace(qwen4_replicates_dcp_kv=lambda p: p is parallel),
                parallel_config=parallel,
            )
            kv = AttentionSpec(
                block_size=320, num_kv_heads=2, head_size=256,
                dtype=torch.uint8, dcp_sharded=sharded,
            )
            groups = {"kv": FullAttentionManager.layer_config(kv), "state": state(config)}
            layers = {"state": SimpleNamespace(get_kv_cache_config=state)}
            with patch("vllm.v1.hisparse.binding.get_mamba_prefill_checkpoint_alignment",
                       return_value=64):
                result = fit_mamba_blocks_to_attention(config, groups, layers)
            self.assertIs(result["kv"], groups["kv"])
            page = result["state"].spec.block_size
            self.assertEqual(page, config.cache_config.mamba_block_size)
            self.assertEqual(page, result["state"].manager_config.params.prefill_checkpoint_alignment)
            return page

        self.assertEqual(grid(), 1280)
        for opts in (
            dict(dcp=1), dict(sparse=False), dict(packed=False),
            dict(explicit=True), dict(unit=320), dict(sharded=False),
        ):
            with self.subTest(**opts):
                self.assertEqual(grid(**opts), 320)

    def test_dcp_resident_window_covers_unaligned_inflight_batches(self):
        manager = _DCPResidentManager
        cfg = manager.config(dcp_size=4, writeback_tokens=0)
        block = 576
        span = block * 4
        for tokens in (1, span, span + 1, 8192, 16384):
            with self.subTest(tokens=tokens):
                # Slide a full scheduling window over all offsets in one page.
                pages = max((start + tokens - 1) // span + 1 for start in range(span))
                self.assertEqual(
                    manager.max_admission_blocks(cfg, block, tokens, 1048576),
                    ACTIVE_TAIL_PAGES + pages,
                )
        self.assertEqual(manager.max_admission_blocks(cfg, block, 16384, 2048), 1)
        self.assertEqual(manager.max_admission_blocks(cfg, block, 16384, span + 1), 2)

    def test_dcp_resident_window_covers_pending_writeback(self):
        manager = _DCPResidentManager
        span = 4 * 320
        for batch in (192, 1024, 4096, 7680, 8192):
            cfg = manager.config(dcp_size=4, writeback_tokens=batch + 3)
            with self.subTest(batch=batch):
                length = 2 * batch + max(ACTIVE_TAIL_PAGES * span, batch + 3)
                pages = max((start + length - 1) // span + 1 for start in range(span))
                self.assertEqual(
                    manager.max_admission_blocks(cfg, 320, 2 * batch, 1048576), pages,
                )

    def test_dcp_prefill_workspace_covers_one_local_chunk(self):
        limit = 512 << 20
        self.assertEqual(dcp_logits_bytes(188, 128, limit), 128 << 10)
        self.assertEqual(dcp_logits_bytes(8192, 65536, limit), 256 << 20)
        self.assertEqual(dcp_logits_bytes(8192, 65536, 0), 65536 * 4)
        self.assertEqual(dcp_logits_bytes(8192, 65536, 3 << 20), 3 << 20)

    def test_compressed_keys_share_the_main_block_table(self):
        verify_qwen4_runtime()
        cache = SimpleNamespace(block_size=2176)
        main = FullAttentionManager.layer_config(AttentionSpec(
            block_size=cache.block_size, num_kv_heads=2, head_size=256,
            dtype=torch.uint8, state_content_bytes=288,
        ))
        for dcp in (1, 4):
            with self.subTest(dcp=dcp):
                config = SimpleNamespace(
                    parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
                    compilation_config=SimpleNamespace(static_forward_context={}),
                    num_speculative_tokens=3,
                )
                kwargs = dict(
                    head_size=128, compress_ratio=4, cache_config=cache, vllm_config=config,
                )
                raw = QSARawKeyCache(prefix="raw", dtype=torch.bfloat16, **kwargs)
                index = QSACompressedKeyCache(
                    prefix="index", dtype=torch.float8_e4m3fn, **kwargs,
                )
                layers = {"main": main, "index": index.get_kv_cache_config(config)}
                self.assertTrue(can_share_block_table(layers))
                self.assertEqual(raw.get_kv_cache_config(config).spec.dcp_sharded, dcp == 1)

    def test_compressed_keys_follow_group_ownership(self):
        # Both requests begin mid-group. Complete a page on every rank,
        # cross a page boundary, and end on a null page in the second request.
        for rank in range(4):
            with self.subTest(rank=rank):
                common = batch(35, 19)
                common.seq_lens = torch.tensor([82, 68], dtype=torch.int32)
                pages = [[7, 3], [5, 0]]
                common.block_table_tensor = torch.tensor(pages, dtype=torch.int32)
                common.slot_mapping.fill_(-1)
                n = common.num_actual_tokens
                positions = [*range(47, 82), *range(49, 68)]
                for i, pos in enumerate(positions):
                    if pos % 4 == rank:
                        common.slot_mapping[i] = i
                _, logical, visible, slots = _build_qsa_metadata_torch(
                    common, torch.empty(n, dtype=torch.int32), torch.empty(n, dtype=torch.long),
                    torch.empty(n, dtype=torch.int32), torch.empty(n, dtype=torch.long),
                    storage_block_size=4, compress_ratio=4, dcp_size=4, dcp_rank=rank,
                )
                if torch.cuda.is_available():
                    for name in ("query_start_loc", "seq_lens", "block_table_tensor", "slot_mapping"):
                        setattr(common, name, getattr(common, name).cuda())
                    _, pos_gpu, visible_gpu, slots_gpu = build_qsa_metadata_triton(
                        common, torch.empty_like(visible, device="cuda"),
                        torch.empty_like(logical, device="cuda"),
                        torch.empty_like(visible, device="cuda"),
                        torch.empty_like(slots, device="cuda"), storage_block_size=4,
                        compress_ratio=4, dcp_size=4, dcp_rank=rank,
                    )
                    for gpu, cpu in ((pos_gpu, logical), (visible_gpu, visible), (slots_gpu, slots)):
                        torch.testing.assert_close(gpu.cpu(), cpu)
                self.assertEqual(logical.tolist(), positions)
                for i, pos in enumerate(positions):
                    complete = (pos + 1) // 4
                    self.assertEqual(visible[i], len(range(rank, complete, 4)))
                    group = pos // 4
                    page = pages[int(i >= 35)][pos // 64]
                    owns = pos % 4 == 3 and group % 4 == rank and page > 0
                    self.assertEqual(slots[i], page * 4 + (group // 4) % 4 if owns else -1)


class HiSparseDispatchTests(unittest.TestCase):
    def test_shared_prefill_limits_row_storage_to_bound_host_pages(self):
        for dcp in (1, 4):
            with self.subTest(dcp=dcp):
                self._check_shared_prefill(dcp)

    def _check_shared_prefill(self, dcp):
        builder = make_builder(dcp, 3)
        runtime = SimpleNamespace()
        layer = SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=runtime))
        builder.vllm_config.compilation_config = SimpleNamespace(
            static_forward_context={"qsa": layer},
        )
        request = batch(16, 16)
        length = 4 * 64 * dcp
        request.seq_lens.fill_(length)
        request.seq_lens_cpu_upper_bound.fill_(length)
        request.max_seq_len = length
        request.block_table_tensor = torch.tensor(
            [[1, 2, 3, 4], [1, 2, 3, 5]], dtype=torch.int32,
        )
        with patch("vllm.models.qwen4_exp.nvidia.qsa_hisparse.get_dcp_group",
                   return_value=SimpleNamespace(rank_in_group=0)):
            with patch(
                "vllm.models.qwen4_exp.nvidia.qsa_hisparse.build_hisparse_prefill_staging_plan",
                wraps=build_hisparse_prefill_staging_plan,
            ) as build_plan:
                prefill = builder.build(0, request).prefill
                build_plan.assert_not_called()
                before = prefill.host_staging_plan
                self.assertIs(prefill.host_staging_plan, before)
                build_plan.assert_called_once()
            runtime.host_cache = torch.empty(6 * 64, 576, dtype=torch.uint8)
            after = builder.build(0, request).prefill.host_staging_plan
        self.assertEqual(before.row_ids.numel(), 9 * 64)
        torch.testing.assert_close(after.block_table, before.block_table)
        self.assertEqual(after.block_table[1, -1].item(), 5)
        for attr in ("row_ids", "dst_rows", "miss_mask"):
            rows = getattr(after, attr)
            torch.testing.assert_close(rows, getattr(before, attr)[:, :6 * 64])
            self.assertEqual(rows.untyped_storage().nbytes(), 6 * 64 * rows.element_size())

    def test_staging_uses_resident_subpages_in_request_order(self):
        table = torch.tensor([[1, 2], [1, 3]], dtype=torch.int32)
        plan = build_hisparse_prefill_staging_plan(
            table, torch.tensor([8, 8]), 4, 4, 0,
        )
        # Two subpages per host page, with the last column outside the
        # resident window. Requests use state rows in the opposite order.
        resident = torch.tensor([[7, 0, 3, 5], [7, 0, 4, 6]], dtype=torch.int32)
        state_rows = torch.tensor([1, 0], dtype=torch.int32)
        plan.ensure_gpu_sources(resident[:, :3], state_rows, 2)
        # The null page misses, the shared page appears once and the
        # unused slot at the end has no DMA or device source.
        self.assertEqual(plan.gpu_row_ids.tolist(), [[
            -1, -1, -1, -1, 14, 15, -1, -1, 8, 9, -1, -1,
            6, 7, -1, -1, -1, -1, -1, -1,
        ]])
        self.assertEqual(plan.miss_mask.tolist(), [[1] * 4 + [0, 0, 1, 1] * 3 + [0] * 4])
        plan.ensure_gpu_sources(resident[:, :2], state_rows, 4)
        self.assertEqual(plan.gpu_row_ids.tolist(), [
            [-1] * 4 + [28, 29, 30, 31] + [-1] * 12,
        ])

    def test_verification_uses_hot_rows(self):
        verify_qwen4_runtime()
        for dcp in (1, 4):
            for drafts in (0, 3):
                with self.subTest(dcp=dcp, drafts=drafts):
                    builder = make_builder(dcp, drafts)
                    width = 1 + drafts
                    threshold = builder.reorder_batch_threshold
                    self.assertEqual(threshold, width)
                    mixed = split_decodes_and_prefills(batch(width, 16), threshold)
                    self.assertEqual(mixed, (1, 1, width, 16))
                    metadata = builder.build(0, batch(width, width))
                    self.assertEqual(metadata.num_decode_tokens, 2 * width)
                    self.assertIsNone(metadata.prefill)


if __name__ == "__main__":
    unittest.main()
