# SPDX-License-Identifier: Apache-2.0
import json
import mmap
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from kitepond import hisparse_host_qwen as provider
from kitepond.checkpoints import QWEN38_FLASH_ARCHITECTURE
from kitepond.models.qwen38flash.capability import QwenParallelLayout


class AttentionSpec:
    def __init__(self, *, block_size, dcp_sharded, page_size_bytes):
        self.block_size = block_size
        self.dcp_sharded = dcp_sharded
        self.cache_role = SPARSE
        self.num_kv_heads = 1
        self.num_heads = 1
        self.num_head_slots = None
        self.head_size = 256
        self.head_size_v = 256
        self.dtype = UINT8
        self.kv_quant_mode = FP8_PER_TENSOR
        self.tokens_per_state = 1
        self.num_states = block_size
        self.state_content_size_bytes = 512
        self.page_size_bytes = page_size_bytes
        self.topk_buffer_width = 2051
        self.is_index_group_leader = True


UINT8 = object()
SPARSE = object()
FP8_PER_TENSOR = object()


def cache_modules():
    torch = ModuleType("torch")
    torch.uint8 = UINT8
    interface = ModuleType("vllm.v1.kv_cache_interface")
    interface.AttentionSpec = AttentionSpec
    interface.KVQuantMode = SimpleNamespace(FP8_PER_TENSOR=FP8_PER_TENSOR)
    interface.SparseCacheRole = SimpleNamespace(SPARSE=SPARSE, INDEXER=object())
    return {"torch": torch, interface.__name__: interface}


def text_config():
    values = dict(provider._MODEL_GEOMETRY)
    values["dtype"] = "bfloat16"
    values["layer_types"] = list(
        tuple(["linear_attention"] * 3 + ["full_attention"]) * 12
    )
    return SimpleNamespace(**values)


def source_fixture(*, tp=8, dp=1, dcp=4, block_size=64, pages=3):
    specs = {}
    for index in range(12):
        name = f"model.layers.{3 + 4 * index}.self_attn.attn"
        specs[name] = AttentionSpec(
            block_size=block_size,
            dcp_sharded=dcp > 1,
            page_size_bytes=block_size * 512,
        )
    specs["mtp.layers.0.self_attn.attn"] = AttentionSpec(
        block_size=block_size,
        dcp_sharded=dcp > 1,
        page_size_bytes=block_size * 512,
    )
    names = list(specs)
    group = SimpleNamespace(
        kv_cache_specs=specs,
        layer_names=names,
        block_size=block_size,
        dcp_sharded=dcp > 1,
        host_resident=True,
        page_size_bytes=13 * block_size * 512,
    )
    size = pages * group.page_size_bytes
    tensors = [
        SimpleNamespace(
            host_resident=True,
            size=size,
            offset=0,
            layers=names.copy(),
            block_stride=block_size * 512,
            layer_stride=pages * block_size * 512,
        ),
        SimpleNamespace(host_resident=False),
    ]
    cache = SimpleNamespace(
        hisparse_shared_host_pool=False,
        host_group_ids=(0,),
        kv_cache_groups=[group],
        hisparse_host_num_blocks=pages,
        hisparse_host_block_stride=group.page_size_bytes,
        kv_cache_tensors=tensors,
    )
    config = SimpleNamespace(
        instance_id="qwen-engine",
        model_config=SimpleNamespace(
            architecture=QWEN38_FLASH_ARCHITECTURE,
            hf_text_config=text_config(),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            data_parallel_index=0,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype="fp8",
            enable_prefix_caching=True,
        ),
        attention_config=SimpleNamespace(
            indexer_kv_dtype="fp8", hisparse_config=object()
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    return config, cache, size


class QwenHostSourceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("sys.modules", cache_modules()))

    def test_all_declared_layouts_match_native_qsa_host_schema(self):
        for mode in ((8, 1, 1), (8, 1, 4), (4, 2, 1), (4, 2, 2)):
            with self.subTest(mode=mode):
                layout = provider._validate_source(*source_fixture(
                    tp=mode[0], dp=mode[1], dcp=mode[2]
                ))
                self.assertEqual(layout.tensor_shape, (13, 3, 1, 64, 512))
                self.assertEqual(
                    layout.tensor_byte_strides,
                    (3 * 64 * 512, 64 * 512, 512, 512, 1),
                )
                self.assertEqual(layout.layer_byte_strides, (64 * 512, 512, 1))
                self.assertEqual(layout.dcp_size, mode[2])

    def test_wrong_attention_spec_or_draft_membership_is_rejected(self):
        def change_spec(fixture, name, value):
            config, cache, size = fixture
            spec = next(iter(cache.kv_cache_groups[0].kv_cache_specs.values()))
            setattr(spec, name, value)
            return config, cache, size

        mutations = []
        for name, value in (
            ("num_kv_heads", 2),
            ("num_heads", 2),
            ("head_size", 128),
            ("head_size_v", 128),
            ("dtype", object()),
            ("kv_quant_mode", object()),
            ("tokens_per_state", 4),
            ("num_states", 32),
            ("state_content_size_bytes", 256),
            ("page_size_bytes", 64 * 512 + 1),
            ("topk_buffer_width", 2052),
            ("is_index_group_leader", False),
            ("dcp_sharded", False),
        ):
            mutations.append((
                f"spec-{name}",
                lambda fixture, name=name, value=value: change_spec(fixture, name, value),
            ))

        def wrong_role(fixture):
            return change_spec(fixture, "cache_role", object())

        def wrong_type(fixture):
            config, cache, size = fixture
            specs = cache.kv_cache_groups[0].kv_cache_specs
            specs[next(iter(specs))] = SimpleNamespace()
            return config, cache, size

        def missing_draft(fixture):
            config, cache, size = fixture
            specs = cache.kv_cache_groups[0].kv_cache_specs
            draft = specs.pop("mtp.layers.0.self_attn.attn")
            specs["model.layers.47.self_attn.attn"] = draft
            cache.kv_cache_groups[0].layer_names = list(specs)
            cache.kv_cache_tensors[0].layers = list(specs)
            return config, cache, size

        mutations.extend((("wrong-role", wrong_role), ("wrong-type", wrong_type),
                          ("missing-draft", missing_draft)))
        for name, mutation in mutations:
            with self.subTest(mutation=name), self.assertRaises(ValueError):
                provider._validate_source(*mutation(source_fixture()))

    def test_host_size_strides_and_rank_local_group_fail_closed(self):
        mutations = []

        def mutate(field, value):
            def apply(fixture):
                config, cache, size = fixture
                target = cache
                if field in ("cache_dtype", "enable_prefix_caching", "block_size"):
                    target = config.cache_config
                elif field == "size":
                    size = value
                    return config, cache, size
                elif field.startswith("tensor_"):
                    setattr(cache.kv_cache_tensors[0], field[7:], value)
                    return config, cache, size
                setattr(target, field, value)
                return config, cache, size
            return apply

        mutations.extend((
            ("shared-pool", mutate("hisparse_shared_host_pool", True)),
            ("host-groups", mutate("host_group_ids", (0, 1))),
            ("host-stride", mutate("hisparse_host_block_stride", 1)),
            ("size", mutate("size", 1)),
            ("tensor-stride", mutate("tensor_block_stride", 1)),
            ("tensor-layer-stride", mutate("tensor_layer_stride", 1)),
            ("scheduler-block", mutate("block_size", 32)),
            ("main-dtype", mutate("cache_dtype", "bfloat16")),
            ("apc-off", mutate("enable_prefix_caching", False)),
        ))
        for name, mutation in mutations:
            with self.subTest(mutation=name), self.assertRaises(ValueError):
                provider._validate_source(*mutation(source_fixture()))


class QwenHostOwnerTests(unittest.TestCase):
    def owner_modules(self, config, *, global_rank, dcp_ranks, capability=(12, 0)):
        layout = QwenParallelLayout(
            config.parallel_config.tensor_parallel_size,
            config.parallel_config.data_parallel_size,
            config.parallel_config.decode_context_parallel_size,
        )
        tp_ranks = list(range(layout.tp_size))
        distributed = ModuleType("torch.distributed")
        distributed.is_initialized = lambda: True
        distributed.get_rank = lambda: global_rank
        torch = ModuleType("torch")
        torch.__path__ = []
        torch.distributed = distributed
        parallel_state = ModuleType("vllm.distributed.parallel_state")
        parallel_state.get_tp_group = lambda: SimpleNamespace(
            world_size=layout.tp_size,
            ranks=tp_ranks,
            rank_in_group=global_rank,
        )
        parallel_state.get_dcp_group = lambda: SimpleNamespace(
            world_size=layout.dcp_size,
            ranks=dcp_ranks,
            rank_in_group=dcp_ranks.index(global_rank),
        )
        platforms = ModuleType("vllm.platforms")
        platforms.current_platform = SimpleNamespace(
            get_device_capability=lambda: SimpleNamespace(
                major=capability[0], minor=capability[1]
            )
        )
        return patch.dict("sys.modules", {
            "torch": torch,
            distributed.__name__: distributed,
            parallel_state.__name__: parallel_state,
            platforms.__name__: platforms,
        })

    def test_tp8_dcp4_owner_is_physical_worker_and_same_head_dcp_rank(self):
        config, _, _ = source_fixture()
        with self.owner_modules(config, global_rank=5, dcp_ranks=[4, 5, 6, 7]):
            self.assertEqual(provider._owner_rank(config), 5)

    def test_tp4_dp2_uses_dp_scoped_worker_rank(self):
        config, _, _ = source_fixture(tp=4, dp=2, dcp=2)
        config.parallel_config.data_parallel_index = 1
        with self.owner_modules(config, global_rank=3, dcp_ranks=[2, 3]):
            self.assertEqual(provider._owner_rank(config), 7)

    def test_cross_head_group_and_non_sm120_are_rejected(self):
        config, _, _ = source_fixture()
        with self.owner_modules(config, global_rank=5, dcp_ranks=[3, 4, 5, 6]):
            with self.assertRaisesRegex(ValueError, "one KV head"):
                provider._owner_rank(config)
        with self.owner_modules(
            config, global_rank=5, dcp_ranks=[4, 5, 6, 7], capability=(11, 0)
        ):
            with self.assertRaisesRegex(ValueError, "SM120"):
                provider._owner_rank(config)


class QwenHostLeaseTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.policy = Path(directory) / "qwen-host.json"
        self.policy.write_text(
            json.dumps({"rank_bytes": mmap.PAGESIZE, "total_bytes": 8 * mmap.PAGESIZE}),
            encoding="utf-8",
        )
        self.enterContext(patch.dict(os.environ, {provider.POLICY_ENV: str(self.policy)}))
        torch = ModuleType("torch")
        torch.int8 = "int8"
        torch.frombuffer = lambda region, *, dtype: memoryview(region).cast("b")
        self.enterContext(patch.dict("sys.modules", {"torch": torch}))
        self.enterContext(patch.object(provider, "_owner_rank", return_value=0))
        self.enterContext(patch.object(
            provider, "_parallel_layout", return_value=QwenParallelLayout(8, 1, 4)
        ))
        self.enterContext(patch.object(provider, "_validate_source"))
        self.config = SimpleNamespace(instance_id="qwen-engine")

    def acquire(self):
        return provider.acquire(self.config, None, mmap.PAGESIZE)

    def test_release_is_idempotent_but_views_keep_the_rank_lease(self):
        backing, release = self.acquire()
        self.assertEqual(len(backing), mmap.PAGESIZE)
        alias = backing[:1]
        release()
        release()
        del backing
        with self.assertRaisesRegex(RuntimeError, "already holds a host lease"):
            self.acquire()
        del alias
        backing, release = self.acquire()
        release()
        del backing

    def test_rank_budget_is_enforced_before_mapping(self):
        with self.assertRaisesRegex(ValueError, "rank budget"):
            provider.acquire(self.config, None, 2 * mmap.PAGESIZE)
        self.assertEqual(list(self.policy.parent.glob("*.lock")), [])


if __name__ == "__main__":
    unittest.main()
