#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 cache grouping and HiSparse decode dispatch in the vLLM overlay."""

from types import SimpleNamespace
import unittest

import torch

from kitepond.models.qwen435b.runtime import verify_qwen4_runtime
from vllm.models.qwen4_exp.common.qsa_indexer import QSACompressedKeyCache, QSARawKeyCache
from vllm.models.qwen4_exp.nvidia.qsa_hisparse import Qwen4ExpQSAHiSparseMetadataBuilder
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec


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
    def test_compressed_keys_share_the_main_block_table_only_without_dcp(self):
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
                self.assertEqual(can_share_block_table(layers), dcp == 1)
                self.assertEqual(raw.get_kv_cache_config(config).spec.dcp_sharded, dcp == 1)


class HiSparseDispatchTests(unittest.TestCase):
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
