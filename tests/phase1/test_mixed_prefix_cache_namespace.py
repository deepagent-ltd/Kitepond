# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.request import Request


class MixedPrefixCacheNamespaceTests(TestCase):
    def test_disabling_local_cache_preserves_external_eligibility(self):
        prompt = list(range(512))
        params = SamplingParams(max_tokens=1)
        local = Request("local", prompt, params, None)
        remote = Request("remote", prompt, params, None)
        remote.cache_local_prefix = False
        skipped = Request(
            "skip", prompt, SamplingParams(max_tokens=1, skip_reading_prefix_cache=True), None,
        )

        writes = []
        manager = object.__new__(KVCacheManager)
        manager.enable_caching = True
        manager.coordinator = SimpleNamespace(cache_blocks=lambda *args: writes.append(args))

        self.assertTrue(manager.prefix_cache_lookup_enabled(local))
        self.assertFalse(local.skip_reading_external_kv)
        self.assertFalse(manager.prefix_cache_lookup_enabled(remote))
        self.assertFalse(remote.skip_reading_external_kv)
        self.assertIsNone(remote.prefix_cache_hit_limit)
        self.assertFalse(manager.prefix_cache_lookup_enabled(skipped))
        self.assertTrue(skipped.skip_reading_external_kv)

        manager.cache_blocks(remote, 511)
        manager.cache_blocks(local, 511)
        self.assertEqual(writes, [(local, 511)])
