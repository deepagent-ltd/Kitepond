import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from kitepond.checkpoints import CheckpointKind, inspect_checkpoint
from kitepond.vllm_cli import _prepare_qwen4_serve


def _checkpoint(root):
    layers = {
        f"model.language_model.layers.{i}.mlp.experts": {
            "quant_algo": "NVFP4", "group_size": 16,
        }
        for i in range(40)
    }
    layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = {
        "quant_algo": "FP8",
    }
    quant = {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "quantization_config": {"quant_method": "modelopt", **quant},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "full_attention_interval": 4,
            "indexer_budget": 2048,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "mtp_num_hidden_layers": 1,
            "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "hf_quant_config.json").write_text(json.dumps({"quantization": quant}))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"test": "model.safetensors"}})
    )
    (root / "model.safetensors").write_bytes(b"test")
    return config


@dataclass
class Sparse:
    device_buffer_size: int | None = None
    eager_host_mirror: bool = True


@dataclass
class Attention:
    backend: object = None
    backend_per_kind: dict = field(default_factory=dict)
    indexer_kv_dtype: str = "auto"
    hisparse_config: object = None


class GraphMode(Enum):
    FULL_AND_PIECEWISE = "FULL_AND_PIECEWISE"


class Qwen435BTP1Tests(TestCase):
    def test_checkpoint_geometry_and_sidecar_agreement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = _checkpoint(root)
            metadata = inspect_checkpoint(root)
            self.assertEqual(metadata.kind, CheckpointKind.QWEN4_35B_NVFP4)
            self.assertEqual(metadata.context_limit, 1048576)
            self.assertEqual(metadata.qwen.num_key_value_heads, 2)
            self.assertEqual(metadata.qwen.num_qsa_layers + metadata.qwen.num_draft_qsa_layers, 11)

            config["quantization_config"]["quantized_layers"][
                "model.language_model.layers.0.mlp.experts"
            ]["quant_algo"] = "FP8"
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "NVFP4 experts"):
                inspect_checkpoint(root)

    def serve_args(self, **overrides):
        return SimpleNamespace(**({
            "tensor_parallel_size": 1,
            "data_parallel_size": 1,
            "data_parallel_size_local": None,
            "decode_context_parallel_size": 1,
            "dcp_comm_backend": None,
            "dcp_q_replicate": None,
            "cp_kv_cache_interleave_size": 1,
            "kv_cache_dtype": "auto",
            "enable_prefix_caching": None,
            "enable_expert_parallel": None,
            "dtype": "auto",
            "quantization": None,
            "hf_overrides": {},
            "kv_cache_dtype_skip_layers": [],
            "block_size": None,
            "mamba_block_size": None,
            "prefix_match_unit": None,
            "max_model_len": None,
            "max_num_batched_tokens": None,
            "max_num_seqs": None,
            "compilation_config": None,
            "speculative_config": None,
            "attention_config": Attention(),
            "attention_backend": None,
            "kv_transfer_config": None,
        } | overrides))

    def test_native_hisparse_defaults_without_v034_runtime_or_allocator(self):
        attention = ModuleType("vllm.config.attention")
        attention.HiSparseConfig = Sparse
        transfer = ModuleType("vllm.config.kv_transfer")
        transfer.KVTransferConfig = lambda **kwargs: SimpleNamespace(
            kv_connector_module_path=None, **kwargs
        )
        compilation = ModuleType("vllm.config.compilation")
        compilation.CUDAGraphMode = GraphMode
        model = SimpleNamespace(context_limit=1048576)
        with (
            patch.dict("sys.modules", {
                attention.__name__: attention,
                transfer.__name__: transfer,
                compilation.__name__: compilation,
            }),
            patch("kitepond.models.qwen435b.runtime.verify_qwen4_runtime") as verify,
            patch("kitepond.vllm_cli._check_gpus") as gpus,
            patch.dict(os.environ, {}, clear=True),
        ):
            for tp in (4, 1):
                with self.subTest(tp=tp):
                    args = self.serve_args(tensor_parallel_size=tp, decode_context_parallel_size=tp)
                    _prepare_qwen4_serve(args, model)
                    gpus.assert_called_with(args, count=tp)
                    self.assertEqual(
                        args.attention_config.hisparse_config.device_buffer_size,
                        2560 if tp == 4 else None,
                    )
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(args.kv_cache_dtype, "nvfp4")
        self.assertEqual(args.attention_config.indexer_kv_dtype, "fp8")
        self.assertEqual(args.max_model_len, 1048576)
        self.assertEqual(args.max_num_seqs, 64)
        self.assertEqual(args.speculative_config["num_speculative_tokens"], 3)
        self.assertEqual(args.compilation_config["cudagraph_mode"], GraphMode.FULL_AND_PIECEWISE)
        self.assertEqual(args.compilation_config["max_prefill_cudagraph_capture_tokens"], 8192)
        self.assertEqual(args.compilation_config["max_decode_cudagraph_capture_requests"], 64)
        self.assertTrue(args.enable_prefix_caching)
        self.assertEqual(args.kv_transfer_config.kv_connector, "HiSparseConnector")
        self.assertEqual(args.kv_transfer_config.kv_connector_extra_config, {"host_pool_gib": 16})

    def test_serve_rejects_fp8_and_unsupported_tp_before_runtime(self):
        attention = ModuleType("vllm.config.attention")
        attention.HiSparseConfig = Sparse
        transfer = ModuleType("vllm.config.kv_transfer")
        transfer.KVTransferConfig = object
        compilation = ModuleType("vllm.config.compilation")
        compilation.CUDAGraphMode = GraphMode
        with patch.dict("sys.modules", {
            attention.__name__: attention, transfer.__name__: transfer,
            compilation.__name__: compilation,
        }):
            for opts, flag in (({"kv_cache_dtype": "fp8"}, "kv-cache-dtype"),
                               ({"tensor_parallel_size": 8}, "tensor-parallel-size"),
                               ({"tensor_parallel_size": 4}, "decode-context-parallel-size")):
                with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, flag):
                    _prepare_qwen4_serve(self.serve_args(**opts), SimpleNamespace(context_limit=1048576))

    def test_qwen4_tp4_hot_rows_and_mooncake_roles(self):
        attention = ModuleType("vllm.config.attention")
        attention.HiSparseConfig = Sparse
        compilation = ModuleType("vllm.config.compilation")
        compilation.CUDAGraphMode = GraphMode
        transfer = ModuleType("vllm.config.kv_transfer")
        transfer.KVTransferConfig = lambda **kwargs: SimpleNamespace(
            kv_connector_module_path=None, **kwargs
        )
        with (
            patch.dict("sys.modules", {
                attention.__name__: attention,
                compilation.__name__: compilation,
                transfer.__name__: transfer,
            }),
            patch("kitepond.models.qwen435b.runtime.verify_qwen4_runtime"),
            patch("kitepond.vllm_cli._check_gpus"),
        ):
            for role in ("kv_producer", "kv_consumer"):
                with self.subTest(role=role):
                    connector = transfer.KVTransferConfig(
                        kv_connector="MultiConnector", kv_role="kv_both",
                        kv_connector_extra_config={"connectors": [
                            {"kv_connector": "MooncakeConnector", "kv_role": role},
                            {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
                             "kv_connector_extra_config": {"host_pool_gib": 16}},
                        ]},
                    )
                    args = self.serve_args(tensor_parallel_size=4, decode_context_parallel_size=4,
                                           kv_transfer_config=connector)
                    _prepare_qwen4_serve(args, SimpleNamespace(context_limit=1048576))
                    self.assertIs(args.kv_transfer_config, connector)
                    self.assertEqual(args.dcp_comm_backend, "ag_rs")
                    self.assertEqual(args.speculative_config["num_speculative_tokens"], 3)
                    self.assertEqual(args.attention_config.hisparse_config.device_buffer_size, 2560)
            for page, rows, expected in (
                (None, None, 2560), (None, 2565, 2565), (None, 2048, 2048), (576, None, None),
            ):
                with self.subTest(page=page, rows=rows):
                    args = self.serve_args(
                        tensor_parallel_size=4, decode_context_parallel_size=4,
                        block_size=page,
                        attention_config=Attention(hisparse_config=Sparse(rows, False)),
                    )
                    _prepare_qwen4_serve(args, SimpleNamespace(context_limit=1048576))
                    sparse = args.attention_config.hisparse_config
                    self.assertEqual(sparse.device_buffer_size, expected)
                    self.assertFalse(sparse.eager_host_mirror)
                    self.assertEqual(args.block_size, page)

            for state, unit, expected in (
                (None, None, None), (1280, None, None), (640, None, 320), (None, 1280, 320),
            ):
                with self.subTest(state=state, unit=unit):
                    args = self.serve_args(
                        tensor_parallel_size=4, decode_context_parallel_size=4,
                        block_size=320, mamba_block_size=state, prefix_match_unit=unit,
                    )
                    _prepare_qwen4_serve(args, SimpleNamespace(context_limit=1048576))
                    self.assertEqual(args.block_size, expected)
                    self.assertEqual(args.attention_config.hisparse_config.device_buffer_size, 2560)
                    self.assertEqual(args.mamba_block_size, state)
                    self.assertEqual(args.prefix_match_unit, unit)
