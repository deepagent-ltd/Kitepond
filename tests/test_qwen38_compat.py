# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kitepond.integrations.vllm.compat import inspect_engine
from kitepond.models.qwen38flash.capability import require_qwen_engine


QSA_WITH_DCP = """
class Qwen4ExpQSAAttention:
    def __init__(self):
        SparseMLAIndexGroupBuilder
        fp8
        uint8
    def get_kv_cache_config(self):
        AttentionSpec
class Qwen4ExpQSAHiSparseBackend:
    def get_builder_cls(self):
        pass
class Qwen4ExpQSAImpl:
    def _forward_qsa_dcp(self):
        qsa_localize_dcp_indices
        self.dcp_combine
"""

QSA_STOCK = """
class Qwen4ExpQSAAttention:
    def __init__(self):
        SparseMLAIndexGroupBuilder
        fp8
        uint8
    def get_kv_cache_config(self):
        AttentionSpec
class Qwen4ExpQSAHiSparseBackend:
    def get_builder_cls(self):
        pass
class Qwen4ExpQSAImpl:
    def forward(self):
        pass
"""

INDEXER = """
class QSAIndexer:
    def __init__(self):
        float8_e4m3fn
"""

LAYOUT = """
def get_hisparse_kv_cache_groups(vllm_config, layer_configs):
    pass
def get_hisparse_kv_cache_config(
    vllm_config, kv_cache_groups, available_memory, host_budget
):
    pass
def create_hisparse_layout(vllm_config, groups, host_budget):
    pass
"""

HOST_PROVIDER = """
class HiSparseHostPool:
    def allocate(self):
        self.hisparse_host_buffer_provider
"""

DCP_GATE = """
class VllmConfig:
    def validate(self):
        validate_hisparse_dcp_launch
"""


class QwenSourceCompatibilityTests(unittest.TestCase):
    def inspect(
        self, root, *, qsa=QSA_WITH_DCP, layout=LAYOUT, gate=DCP_GATE, host=HOST_PROVIDER
    ):
        package = root / "vllm"
        sources = {
            "models/qwen4_exp/nvidia/qsa.py": qsa,
            "models/qwen4_exp/nvidia/qsa_indexer.py": INDEXER,
            "v1/hisparse/layout.py": layout,
            "v1/hisparse/runtime.py": host,
            "config/vllm.py": gate,
        }
        for name, source in sources.items():
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        distribution = SimpleNamespace(
            version="0.34.0", locate_file=lambda name: package
        )
        with patch("kitepond.integrations.vllm.compat.distribution", return_value=distribution):
            return inspect_engine()

    def test_rebased_qsa_dcp_host_and_planner_interfaces_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = self.inspect(Path(directory))
        for name in (
            "qwen_qsa_hisparse",
            "qwen_qsa_fp8",
            "native_qwen_hisparse_planner",
            "worker_host_buffer_provider",
            "qwen_qsa_dcp_api",
            "hisparse_dcp_provider_gate",
        ):
            with self.subTest(name=name):
                self.assertTrue(facts[name])
        self.assertEqual(facts["scope"], "source_signatures")

    def test_stock_qsa_hisparse_does_not_impersonate_dcp_support(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = self.inspect(Path(directory), qsa=QSA_STOCK, gate="")
        self.assertTrue(facts["qwen_qsa_hisparse"])
        self.assertTrue(facts["qwen_qsa_fp8"])
        self.assertTrue(facts["native_qwen_hisparse_planner"])
        self.assertFalse(facts["qwen_qsa_dcp_api"])
        self.assertFalse(facts["hisparse_dcp_provider_gate"])

    def test_missing_native_planner_is_not_replaced_by_kitepond(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = self.inspect(Path(directory), layout="")
        self.assertFalse(facts["qwen_qsa_hisparse"])
        self.assertFalse(facts["native_qwen_hisparse_planner"])

    def test_release_qsa_dcp4_uses_native_stock_host_backing(self):
        qsa = QSA_WITH_DCP.replace(
            "def get_kv_cache_config(self):\n        AttentionSpec",
            "def get_kv_cache_spec(self):\n        FullAttentionSpec(cache_role=SparseCacheRole.SPARSE)",
        ).replace(
            "def _forward_qsa_dcp(self):\n        qsa_localize_dcp_indices",
            "def _localize_dcp_indices(self):\n        qsa_localize_dcp_indices\n"
            "    def _forward_qsa_dcp(self):\n        self._localize_dcp_indices()",
        )
        gate = """
class VllmConfig:
    def __post_init__(self):
        is_qwen4_exp_qsa = self.model_type == "qwen4_exp_text" and self.indexer_budget
        if self.decode_context_parallel_size > 1 and not is_qwen4_exp_qsa:
            raise ValueError("Qwen DCP4 required")
"""
        with tempfile.TemporaryDirectory() as directory:
            facts = self.inspect(
                Path(directory), qsa=qsa, layout=LAYOUT.replace("layer_configs", "kv_cache_spec"),
                gate=gate, host="",
            )
        self.assertFalse(facts["worker_host_buffer_provider"])
        self.assertFalse(facts["hisparse_dcp_provider_gate"])
        require_qwen_engine(facts, dcp_size=4, native_host=True)
        with self.assertRaisesRegex(ValueError, "qwen_native_dcp_gate"):
            require_qwen_engine(facts | {"qwen_native_dcp_gate": False}, dcp_size=4, native_host=True)
        with self.assertRaisesRegex(ValueError, "worker_host_buffer_provider"):
            require_qwen_engine(facts, dcp_size=4)


if __name__ == "__main__":
    unittest.main()
