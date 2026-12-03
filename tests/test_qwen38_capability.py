import unittest

from kitepond.models.qwen38flash.cache import (
    QSA_LAYERS,
    QSA_ROW_BYTES,
    QSA_SELECTOR_WIDTH,
    QSA_TOPK_WIDTH,
    QwenQSACacheLayout,
)
from kitepond.models.qwen38flash.capability import (
    QWEN_VLLM_VERSION,
    QwenParallelLayout,
    require_qwen_engine,
)


def engine_capabilities():
    return {
        "distribution_version": QWEN_VLLM_VERSION,
        "qwen_qsa_hisparse": True,
        "qwen_qsa_fp8": True,
        "native_qwen_hisparse_planner": True,
        "worker_host_buffer_provider": True,
        "qwen_qsa_dcp_api": True,
        "hisparse_dcp_provider_gate": True,
    }


class QwenParallelLayoutTests(unittest.TestCase):
    def test_tp8_dcp4_assigns_two_heads_without_cross_head_reduction(self):
        layout = QwenParallelLayout(8, 1, 4)
        expected = (
            (0, 0, 0, 0, 3, 0, 12),
            (0, 3, 0, 9, 3, 0, 12),
            (1, 0, 0, 12, 3, 12, 12),
            (1, 3, 0, 21, 3, 12, 12),
        )
        for tp_rank, values in zip((0, 3, 4, 7), expected):
            with self.subTest(tp_rank=tp_rank):
                owner = layout.owner(tp_rank=tp_rank)
                self.assertEqual(
                    (
                        owner.kv_head,
                        owner.dcp_rank,
                        owner.replica_rank,
                        owner.source_q_head_start,
                        owner.source_q_head_count,
                        owner.reduction_q_head_start,
                        owner.reduction_q_head_count,
                    ),
                    values,
                )
                self.assertEqual(owner.worker_rank, tp_rank)

    def test_dcp1_keeps_full_history_on_each_same_head_replica(self):
        for tp, dp in ((8, 1), (4, 2)):
            layout = QwenParallelLayout(tp, dp, 1)
            with self.subTest(tp=tp, dp=dp):
                self.assertEqual(layout.replicas_per_kv_head, tp // 2)
                for dp_rank in range(dp):
                    for tp_rank in range(tp):
                        owner = layout.owner(tp_rank=tp_rank, dp_rank=dp_rank)
                        self.assertEqual(owner.dcp_rank, 0)
                        self.assertEqual(owner.kv_head, tp_rank // (tp // 2))
                        self.assertEqual(owner.worker_rank, dp_rank * tp + tp_rank)
                        self.assertEqual(owner.source_q_head_count, 24 // tp)

    def test_tp4_dp2_dcp2_has_unique_worker_and_same_head_shards(self):
        layout = QwenParallelLayout(4, 2, 2)
        owners = [
            layout.owner(tp_rank=tp_rank, dp_rank=dp_rank)
            for dp_rank in range(2)
            for tp_rank in range(4)
        ]
        self.assertEqual({owner.worker_rank for owner in owners}, set(range(8)))
        self.assertEqual([owner.kv_head for owner in owners[:4]], [0, 0, 1, 1])
        self.assertEqual([owner.dcp_rank for owner in owners[:4]], [0, 1, 0, 1])
        self.assertTrue(all(owner.replica_rank == 0 for owner in owners))
        self.assertTrue(all(owner.source_q_head_count == 6 for owner in owners))

    def test_unannounced_parallel_layouts_fail(self):
        for mode in (
            (8, 1, 2),
            (8, 1, 8),
            (4, 1, 2),
            (4, 2, 4),
            (2, 4, 2),
            (1, 8, 1),
            (8, 2, 1),
        ):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "supports only"):
                QwenParallelLayout(*mode)
        with self.assertRaisesRegex(ValueError, "outside"):
            QwenParallelLayout(8, 1, 4).owner(tp_rank=8)


class QwenEngineCapabilityTests(unittest.TestCase):
    def test_dcp1_needs_native_qsa_hisparse_and_host_hook(self):
        require_qwen_engine(engine_capabilities(), dcp_size=1)
        for missing in (
            "qwen_qsa_hisparse",
            "qwen_qsa_fp8",
            "native_qwen_hisparse_planner",
            "worker_host_buffer_provider",
        ):
            engine = engine_capabilities()
            engine[missing] = False
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, missing):
                require_qwen_engine(engine, dcp_size=1)

    def test_dcp4_also_requires_rebased_dcp_and_provider_gate(self):
        require_qwen_engine(engine_capabilities(), dcp_size=4)
        for missing in ("qwen_qsa_dcp_api", "hisparse_dcp_provider_gate"):
            engine = engine_capabilities()
            engine[missing] = False
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, missing):
                require_qwen_engine(engine, dcp_size=4)

    def test_other_vllm_versions_fail_before_any_gpu_probe(self):
        engine = engine_capabilities()
        engine["distribution_version"] = "0.34.1rc0"
        with self.assertRaisesRegex(ValueError, "0.34.0"):
            require_qwen_engine(engine, dcp_size=1)


class QwenQSACacheLayoutTests(unittest.TestCase):
    def test_target_and_draft_pages_have_explicit_shape_dtype_strides_and_kv_splits(self):
        layout = QwenQSACacheLayout(block_size=64, num_blocks=3, dcp_size=4)
        self.assertEqual(QSA_LAYERS, 13)
        self.assertEqual(QSA_ROW_BYTES, 512)
        self.assertEqual(QSA_TOPK_WIDTH, 2051)
        self.assertEqual(QSA_SELECTOR_WIDTH, 2052)
        self.assertEqual(layout.page_payload_bytes, 64 * 512)
        self.assertEqual(layout.host_block_stride, 13 * 64 * 512)
        self.assertEqual(layout.size_bytes, 3 * 13 * 64 * 512)
        self.assertEqual(layout.tensor_shape, (13, 3, 1, 64, 512))
        self.assertEqual(
            layout.tensor_byte_strides,
            (3 * 64 * 512, 64 * 512, 512, 512, 1),
        )
        self.assertEqual(layout.layer_shape, (3, 64, 512))
        self.assertEqual(layout.layer_byte_strides, (64 * 512, 512, 1))
        row = bytearray(512)
        row[layout.key_byte_slice] = b"K" * 256
        row[layout.value_byte_slice] = b"V" * 256
        self.assertEqual(row[:256], b"K" * 256)
        self.assertEqual(row[256:], b"V" * 256)

    def test_dcp4_positions_have_one_owner_and_page_local_slots(self):
        layout = QwenQSACacheLayout(block_size=64, num_blocks=8, dcp_size=4)
        for position in (0, 1, 3, 4, 63, 64, 255, 256, 1025):
            owners = [
                (rank, layout.local_slot(position, dcp_rank=rank))
                for rank in range(4)
                if layout.local_slot(position, dcp_rank=rank) is not None
            ]
            with self.subTest(position=position):
                self.assertEqual(len(owners), 1)
        self.assertEqual(layout.local_slot(0, dcp_rank=0), (0, 0))
        self.assertIsNone(layout.local_slot(0, dcp_rank=1))
        self.assertEqual(layout.local_slot(4, dcp_rank=0), (0, 1))
        self.assertEqual(layout.local_slot(255, dcp_rank=3), (0, 63))
        self.assertEqual(layout.local_slot(256, dcp_rank=0), (1, 0))

    def test_interleaved_positions_and_invalid_layouts_are_explicit(self):
        layout = QwenQSACacheLayout(
            block_size=64, num_blocks=2, dcp_size=4, interleave_size=4
        )
        self.assertEqual(layout.local_slot(3, dcp_rank=0), (0, 3))
        self.assertEqual(layout.local_slot(4, dcp_rank=1), (0, 0))
        self.assertEqual(layout.local_slot(16, dcp_rank=0), (0, 4))
        for kwargs in (
            {"block_size": 4, "num_blocks": 1},
            {"block_size": 63, "num_blocks": 1},
            {"block_size": 64, "num_blocks": 0},
            {"block_size": 64, "num_blocks": 1, "dcp_size": 8},
            {"block_size": 64, "num_blocks": 1, "interleave_size": 0},
            {"block_size": 64, "num_blocks": 1, "dcp_size": 4, "interleave_size": 32},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "Invalid"):
                QwenQSACacheLayout(**kwargs)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            layout.local_position(-1, dcp_rank=0)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            layout.local_position(0, dcp_rank=4)


if __name__ == "__main__":
    unittest.main()
