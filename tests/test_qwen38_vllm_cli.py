# SPDX-License-Identifier: Apache-2.0
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from enum import Enum
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from kitepond.checkpoints import CheckpointKind
from kitepond.hisparse_host_qwen import POLICY_ENV
from kitepond.models.qwen38flash.capability import QWEN_VLLM_VERSION
from kitepond.vllm_cli import _prepare_qwen_serve, _prepare_serve, run_enabled_serve


@dataclass
class AttentionOptions:
    backend: object = None
    backend_per_kind: dict = field(default_factory=dict)
    indexer_kv_dtype: object = "auto"
    hisparse_config: object = None


@dataclass
class HiSparseOptions:
    device_buffer_size: object = None
    eager_host_mirror: bool = True


@dataclass
class TransferOptions:
    kv_connector: str = "HiSparseConnector"
    kv_role: str = "kv_both"
    kv_connector_module_path: object = None
    kv_connector_extra_config: dict = field(
        default_factory=lambda: {"host_pool_gib": 1}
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
        "qwen_native_dcp_gate": True,
    }


class QwenServePreflightTests(unittest.TestCase):
    def setUp(self):
        attention = ModuleType("vllm.config.attention")
        attention.HiSparseConfig = HiSparseOptions
        attention.AttentionConfig = SimpleNamespace()
        registry = ModuleType("vllm.v1.attention.backends.registry")
        registry.AttentionBackendEnum = SimpleNamespace()
        transfer = ModuleType("vllm.config.kv_transfer")
        transfer.KVTransferConfig = TransferOptions
        self.enterContext(patch.dict("sys.modules", {
            attention.__name__: attention,
            registry.__name__: registry,
            transfer.__name__: transfer,
        }))
        runtime = self.enterContext(tempfile.TemporaryDirectory())
        self.runtime = Path(runtime)
        self.enterContext(patch.dict(
            os.environ, {"KITEPOND_RUNTIME_DIR": runtime}, clear=True
        ))
        self.engine = self.enterContext(patch(
            "kitepond.vllm_cli.inspect_engine", return_value=engine_capabilities()
        ))
        self.gpus = self.enterContext(patch("kitepond.vllm_cli._check_gpus"))
        self.native = self.enterContext(patch("kitepond.vllm_cli.verify_qwen_native"))
        self.model = SimpleNamespace(
            kind=CheckpointKind.QWEN38_FLASH_FP8, context_limit=262144
        )

    def args(self, **overrides):
        values = {
            "model": "/model",
            "model_tag": None,
            "pipeline_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "nnodes": 1,
            "data_parallel_backend": "mp",
            "data_parallel_rank": None,
            "data_parallel_start_rank": None,
            "data_parallel_external_lb": False,
            "data_parallel_hybrid_lb": False,
            "data_parallel_multi_port_external_lb": False,
            "tensor_parallel_size": 8,
            "data_parallel_size": 1,
            "decode_context_parallel_size": 4,
            "spec_method": None,
            "spec_model": None,
            "spec_tokens": None,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
            "dtype": "auto",
            "quantization": None,
            "language_model_only": True,
            "enable_expert_parallel": None,
            "data_parallel_size_local": None,
            "kv_cache_dtype": "auto",
            "cp_kv_cache_interleave_size": None,
            "dcp_comm_backend": None,
            "distributed_executor_backend": None,
            "enable_prefix_caching": True,
            "enable_extensible_kv_cache": None,
            "gpu_memory_utilization": 0.90,
            "hf_overrides": None,
            "kv_cache_dtype_skip_layers": [],
            "max_model_len": 262144,
            "block_size": 64,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 8192,
            "mamba_block_size": 256,
            "compilation_config": {
                "cudagraph_mode": "FULL_AND_PIECEWISE", "native_option": "preserved"
            },
            "engram_config": {"cpu_offload": True, "native_option": "preserved"},
            "attention_backend": None,
            "attention_config": AttentionOptions(),
            "kv_transfer_config": TransferOptions(),
            "additional_config": {"native_option": {"preserved": True}},
            "device_ids": None,
            "native_marker": "preserved",
        }
        return Namespace(**(values | overrides))

    def native_transfer(self):
        return TransferOptions(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"host_pool_gib": 8},
                    },
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "cpu_bytes_to_use": 34359738368,
                            "blocks_per_chunk": 1,
                            "offload_prompt_only": True,
                        },
                    },
                ]
            },
        )

    def test_native_dcp4_pair_preserves_options_and_stock_host_backing(self):
        self.engine.return_value = engine_capabilities() | {
            "worker_host_buffer_provider": False,
            "hisparse_dcp_provider_gate": False,
        }
        transfer = self.native_transfer()
        expected = self.native_transfer()
        args = self.args(kv_transfer_config=transfer)

        with patch("kitepond.vllm_cli.inspect_checkpoint", return_value=self.model):
            _prepare_serve(args)

        self.assertIs(args.kv_transfer_config, transfer)
        self.assertEqual(args.kv_transfer_config, expected)
        children = args.kv_transfer_config.kv_connector_extra_config["connectors"]
        self.assertEqual(children[0]["kv_connector_extra_config"], {"host_pool_gib": 8})
        self.assertEqual(
            children[1]["kv_connector_extra_config"]["cpu_bytes_to_use"],
            34359738368,
        )
        self.assertEqual(
            args.additional_config, {"native_option": {"preserved": True}}
        )
        self.assertNotIn(POLICY_ENV, os.environ)
        self.assertEqual(list(self.runtime.iterdir()), [])
        self.gpus.assert_called_once_with(args)

    def test_public_qwen_dcp4_defaults_to_native_connectors(self):
        self.engine.return_value = engine_capabilities() | {
            "worker_host_buffer_provider": False,
            "hisparse_dcp_provider_gate": False,
        }
        args = self.args(kv_transfer_config=None)

        with patch("kitepond.vllm_cli.inspect_checkpoint", return_value=self.model):
            _prepare_serve(args)

        self.assertEqual(args.kv_transfer_config, self.native_transfer())
        self.assertNotIn("hisparse_host_buffer_provider", args.additional_config)
        self.assertEqual(list(self.runtime.iterdir()), [])
        self.gpus.assert_called_once_with(args)

    def test_public_qwen_dcp4_rejects_single_connector_with_actionable_error(self):
        self.engine.return_value = engine_capabilities() | {
            "worker_host_buffer_provider": False,
            "hisparse_dcp_provider_gate": False,
        }
        args = self.args()

        with self.assertRaisesRegex(ValueError, "Omit --kv-transfer-config"):
            _prepare_qwen_serve(args, self.model)

        self.gpus.assert_not_called()

    def test_native_dcp4_pair_rejects_missing_unknown_duplicate_and_wrong_roles(self):
        missing = self.native_transfer()
        missing.kv_connector_extra_config = {}
        single = self.native_transfer()
        single.kv_connector_extra_config["connectors"].pop()
        duplicate = self.native_transfer()
        children = duplicate.kv_connector_extra_config["connectors"]
        children[1] = children[0]
        unknown = self.native_transfer()
        unknown.kv_connector_extra_config["connectors"][1]["kv_connector"] = "Unknown"
        reversed_pair = self.native_transfer()
        reversed_pair.kv_connector_extra_config["connectors"].reverse()
        wrong_parent_role = self.native_transfer()
        wrong_parent_role.kv_role = "kv_consumer"
        wrong_hisparse_role = self.native_transfer()
        wrong_hisparse_role.kv_connector_extra_config["connectors"][0]["kv_role"] = (
            "kv_producer"
        )
        wrong_offload_role = self.native_transfer()
        wrong_offload_role.kv_connector_extra_config["connectors"][1]["kv_role"] = (
            "kv_consumer"
        )
        custom_child = self.native_transfer()
        custom_child.kv_connector_extra_config["connectors"][0][
            "kv_connector_module_path"
        ] = "custom.connector"

        invalid = (
            ("missing", missing),
            ("single", single),
            ("duplicate", duplicate),
            ("unknown", unknown),
            ("reversed", reversed_pair),
            ("parent role", wrong_parent_role),
            ("HiSparse role", wrong_hisparse_role),
            ("offload role", wrong_offload_role),
            ("custom child", custom_child),
        )
        for name, transfer in invalid:
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "requires exactly ordered built-in"
            ):
                _prepare_qwen_serve(self.args(kv_transfer_config=transfer), self.model)
        self.gpus.assert_not_called()

    def test_native_dcp4_pair_rejects_invalid_budgets_and_offload_options(self):
        invalid = []

        def reject(name, child, option, value, message):
            transfer = self.native_transfer()
            options = transfer.kv_connector_extra_config["connectors"][child][
                "kv_connector_extra_config"
            ]
            if value is ...:
                del options[option]
            else:
                options[option] = value
            invalid.append((name, transfer, message))

        for value in (..., None, "8", True, 0, -1, float("nan"), float("inf")):
            reject(f"host {value}", 0, "host_pool_gib", value, "host_pool_gib")
        for value in (..., None, 1.0, "1", True, 0, -1):
            reject(f"CPU {value}", 1, "cpu_bytes_to_use", value, "cpu_bytes_to_use")
        for value in (..., None, 0, 2, 1.0, True, "1"):
            reject(f"chunk {value}", 1, "blocks_per_chunk", value, "blocks_per_chunk")
        for value in (..., None, False, 0, 1, "true"):
            reject(
                f"prompt {value}", 1, "offload_prompt_only", value,
                "offload_prompt_only",
            )

        for name, transfer, message in invalid:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                _prepare_qwen_serve(self.args(kv_transfer_config=transfer), self.model)
        self.gpus.assert_not_called()

    def test_native_pair_rejects_custom_backing_and_other_dcp_layouts(self):
        transfer = self.native_transfer()
        transfer.kv_connector_extra_config["connectors"][0]["kv_connector_extra_config"][
            "host_pool_allocator"
        ] = "kitepond.hisparse_host.acquire"
        with self.assertRaisesRegex(ValueError, "stock rank-local"):
            _prepare_qwen_serve(self.args(kv_transfer_config=transfer), self.model)

        with self.assertRaisesRegex(ValueError, "stock rank-local"):
            _prepare_qwen_serve(
                self.args(
                    kv_transfer_config=self.native_transfer(),
                    additional_config={
                        "hisparse_host_buffer_provider": "kitepond.hisparse_host_qwen.acquire"
                    },
                ),
                self.model,
            )

        with self.assertRaisesRegex(ValueError, "requires DCP4"):
            _prepare_qwen_serve(
                self.args(
                    decode_context_parallel_size=1,
                    kv_transfer_config=self.native_transfer(),
                ),
                self.model,
            )
        self.gpus.assert_not_called()

    def test_public_prepare_dispatches_qwen_without_entering_glm_mla_guards(self):
        args = self.args()
        with patch(
            "kitepond.vllm_cli.inspect_checkpoint", return_value=self.model
        ) as checkpoint:
            _prepare_serve(args)
        checkpoint.assert_called_once_with(Path("/model"))
        self.gpus.assert_called_once_with(args)
        self.assertEqual(
            args.additional_config["hisparse_host_buffer_provider"],
            "kitepond.hisparse_host_qwen.acquire",
        )

    def test_declared_layouts_resolve_native_options_and_per_rank_policy(self):
        for mode in ((8, 1, 1), (8, 1, 4), (4, 2, 1), (4, 2, 2)):
            with self.subTest(mode=mode):
                args = self.args(
                    tensor_parallel_size=mode[0],
                    data_parallel_size=mode[1],
                    decode_context_parallel_size=mode[2],
                )
                _prepare_qwen_serve(args, self.model)
                self.assertEqual(args.dtype, "bfloat16")
                self.assertEqual(args.quantization, "fp8")
                self.assertEqual(args.kv_cache_dtype, "fp8")
                self.assertTrue(args.enable_expert_parallel)
                self.assertEqual(args.data_parallel_size_local, mode[1])
                self.assertEqual(
                    args.speculative_config,
                    {
                        "method": "mtp",
                        "num_speculative_tokens": 3,
                        "draft_tensor_parallel_size": mode[0],
                        "draft_decode_context_parallel_size": mode[2],
                    },
                )
                self.assertEqual(args.attention_config.indexer_kv_dtype, "fp8")
                self.assertEqual(args.mamba_block_size, 256)
                self.assertIsInstance(args.attention_config.hisparse_config, HiSparseOptions)
                self.assertIsNone(args.attention_backend)
                self.assertEqual(args.native_marker, "preserved")
                self.assertEqual(
                    args.additional_config["native_option"], {"preserved": True}
                )
                self.assertEqual(
                    args.additional_config["hisparse_host_buffer_provider"],
                    "kitepond.hisparse_host_qwen.acquire",
                )
                self.assertEqual(args.compilation_config["native_option"], "preserved")
                self.assertEqual(args.engram_config["native_option"], "preserved")
                policy = Path(os.environ[POLICY_ENV])
                budgets = json.loads(policy.read_text(encoding="utf-8"))
                self.assertEqual(budgets["rank_bytes"], 1 << 30)
                self.assertEqual(budgets["total_bytes"], 8 << 30)
        self.assertEqual(self.gpus.call_count, 4)
        self.assertEqual(self.engine.call_count, 4)
        self.assertEqual(self.native.call_count, 4)

    def test_enum_cudagraph_mode_is_accepted(self):
        graph_mode = Enum("GraphMode", {"FULL_AND_PIECEWISE": (2, 1)})
        args = self.args(
            compilation_config=SimpleNamespace(
                cudagraph_mode=graph_mode.FULL_AND_PIECEWISE
            )
        )
        _prepare_qwen_serve(args, self.model)
        self.assertIs(
            args.compilation_config.cudagraph_mode,
            graph_mode.FULL_AND_PIECEWISE,
        )

    def test_host_pool_is_explicit_and_abi_failure_precedes_policy_and_gpu(self):
        args = self.args(kv_transfer_config=TransferOptions(kv_connector_extra_config={}))
        with self.assertRaisesRegex(ValueError, "explicit per-rank"):
            _prepare_qwen_serve(args, self.model)
        self.gpus.assert_not_called()

        args = self.args()
        self.engine.return_value = engine_capabilities() | {"qwen_qsa_dcp_api": False}
        with (
            patch("kitepond.vllm_cli._configure_host_pool") as host,
            self.assertRaisesRegex(ValueError, "qwen_qsa_dcp_api"),
        ):
            _prepare_qwen_serve(args, self.model)
        host.assert_not_called()
        self.gpus.assert_not_called()
        self.assertNotIn("hisparse_host_buffer_provider", args.additional_config)

    def test_invalid_combinations_fail_before_gpu(self):
        invalid = (
            ({"decode_context_parallel_size": 2}, "topology"),
            ({"kv_cache_dtype": "fp8_ds_mla"}, "main dtype"),
            ({"language_model_only": False}, "text only"),
            ({"dtype": "float16"}, "activation dtype"),
            ({"quantization": "modelopt"}, "weight format"),
            ({"enable_prefix_caching": False}, "APC"),
            ({"speculative_config": None}, "missing MTP"),
            ({"speculative_config": {"method": "mtp", "num_speculative_tokens": 2}}, "MTP2"),
            ({"speculative_config": {
                "method": "mtp", "num_speculative_tokens": 3,
                "draft_decode_context_parallel_size": 1,
            }}, "draft DCP"),
            ({"speculative_config": {
                "method": "mtp", "num_speculative_tokens": 3, "model": "other",
            }}, "external draft"),
            ({"spec_method": "mtp"}, "split spec"),
            ({"hf_overrides": {"text_config": {}}}, "HF overrides"),
            ({"kv_cache_dtype_skip_layers": ["3"]}, "per-layer dtype"),
            ({"max_model_len": 262145}, "long context"),
            ({"block_size": 12}, "ring alignment"),
            ({"cp_kv_cache_interleave_size": 4}, "interleave"),
            ({"max_num_seqs": 33}, "concurrency"),
            ({"max_num_batched_tokens": 4096}, "batched tokens"),
            ({"mamba_block_size": 0}, "GDN block"),
            ({"compilation_config": {"cudagraph_mode": "full"}}, "graph mode"),
            ({"engram_config": {"cpu_offload": False}}, "PLE"),
            ({"enable_extensible_kv_cache": True}, "extensible cache"),
            ({"gpu_memory_utilization": 0.8}, "GPU budget"),
            ({"dcp_comm_backend": "a2a"}, "DCP collective"),
            ({"enable_expert_parallel": False}, "EP"),
            ({"attention_backend": "FLASHINFER_MLA_SPARSE_SM120"}, "MLA backend"),
            ({"attention_config": AttentionOptions(indexer_kv_dtype="bf16")}, "indexer dtype"),
            ({"attention_config": AttentionOptions(backend="auto")}, "backend auto enum"),
            ({"attention_config": AttentionOptions(
                backend_per_kind={"full_attention": "FLASH_ATTN"}
            )}, "per-kind backend"),
        )
        for overrides, name in invalid:
            with self.subTest(name=name), self.assertRaises(ValueError):
                _prepare_qwen_serve(self.args(**overrides), self.model)
        self.gpus.assert_not_called()


class Parser:
    def __init__(self):
        self.options = []
        self.defaults = {}

    def add_argument(self, *args, **kwargs):
        self.options.append((args, kwargs))

    def set_defaults(self, **kwargs):
        self.defaults.update(kwargs)

    def error(self, message):
        raise ValueError(message)


class NativeParserPassthroughTests(unittest.TestCase):
    def modules(self, calls):
        parser = Parser()
        package = ModuleType("vllm.entrypoints.cli")
        package.__path__ = []
        serve = ModuleType("vllm.entrypoints.cli.serve")
        package.serve = serve

        class ServeSubcommand:
            def subparser_init(self, subparsers):
                return parser

            def validate(self, args):
                calls.append(("native-validate", args))
                return "native-result"

        serve.ServeSubcommand = ServeSubcommand
        main = ModuleType("vllm.entrypoints.cli.main")

        def run_main():
            (command,) = serve.cmd_init()
            command.subparser_init(None)
            calls.append(("validate", command.validate("parsed-args")))
            calls.append(("parser-options", parser.options))
            calls.append(("parser-defaults", parser.defaults))
            calls.append(("argv", sys.argv.copy()))

        main.main = run_main
        return {
            package.__name__: package,
            serve.__name__: serve,
            main.__name__: main,
        }

    def test_enable_is_removed_without_reordering_other_native_arguments(self):
        calls = []
        argv = [
            "-c", "serve", "/model", "--tensor-parallel-size", "8", "--enable",
            "--port=18230", "--", "--enable",
        ]
        with (
            patch.dict("sys.modules", self.modules(calls)),
            patch("kitepond.vllm_cli._prepare_serve") as prepare,
            patch.object(sys, "argv", argv),
        ):
            run_enabled_serve()
        prepare.assert_called_once_with("parsed-args")
        self.assertIn(("native-validate", "parsed-args"), calls)
        self.assertEqual(calls[-1][1], [
            "-c", "serve", "/model", "--tensor-parallel-size", "8",
            "--port=18230", "--", "--enable",
        ])
        option_call = next(call for call in calls if call[0] == "parser-options")
        self.assertEqual(option_call[1][0][0], ("--enable",))
        self.assertIn(
            ("parser-defaults", {"enable_expert_parallel": None}), calls
        )

    def test_omni_is_rejected(self):
        with (
            patch.dict("sys.modules", self.modules([])),
            patch.object(sys, "argv", ["-c", "serve", "/model", "--omni", "--enable"]),
            self.assertRaisesRegex(SystemExit, "cannot be combined"),
        ):
            run_enabled_serve()


if __name__ == "__main__":
    unittest.main()
