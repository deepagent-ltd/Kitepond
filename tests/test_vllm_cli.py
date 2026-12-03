# SPDX-License-Identifier: Apache-2.0
from argparse import Namespace
from dataclasses import dataclass
from unittest import TestCase

from kitepond.checkpoints import CheckpointKind
from kitepond.vllm_cli import (
    _configure_dcp8_cache,
    _configure_dcp8_speculation,
    _configure_full_dcp1_cache,
)


@dataclass
class AttentionOptions:
    enable_glm_flash_dcp8_mtp3: bool = False


def arguments(spec=None, **overrides):
    args = vars(
        Namespace(
            speculative_config=spec,
            spec_method=None,
            spec_model=None,
            spec_tokens=None,
            attention_config=AttentionOptions(),
        )
    )
    return Namespace(**(args | overrides))


class DCP8SpeculationTests(TestCase):
    def test_no_request_keeps_speculation_disabled(self):
        args = arguments()
        _configure_dcp8_speculation(args)
        self.assertIsNone(args.speculative_config)
        self.assertFalse(args.attention_config.enable_glm_flash_dcp8_mtp3)

    def test_opt_in_resolves_native_draft_geometry(self):
        base = {"method": "mtp", "num_speculative_tokens": 3}
        expected = base | {
            "draft_tensor_parallel_size": 8,
            "draft_decode_context_parallel_size": 8,
        }
        for request in (base, expected):
            with self.subTest(request=request):
                args = arguments(request)
                _configure_dcp8_speculation(args)
                self.assertTrue(args.attention_config.enable_glm_flash_dcp8_mtp3)
                self.assertEqual(args.speculative_config, expected)

    def test_full_model_requires_mtp3_without_enabling_the_flash_layout(self):
        with self.assertRaisesRegex(ValueError, "GLM-5.3-NVFP4 requires"):
            _configure_dcp8_speculation(arguments(), full_glm=True)

        request = {"method": "mtp", "num_speculative_tokens": 3}
        args = arguments(request)
        _configure_dcp8_speculation(args, full_glm=True)
        self.assertFalse(args.attention_config.enable_glm_flash_dcp8_mtp3)
        self.assertEqual(
            args.speculative_config,
            request | {"draft_tensor_parallel_size": 8, "draft_decode_context_parallel_size": 8},
        )

    def test_rejects_draft_layout_or_method_overrides(self):
        base = {"method": "mtp", "num_speculative_tokens": 3}
        invalid = (
            [],
            {},
            base | {"method": "dspark"},
            base | {"num_speculative_tokens": 1},
            base | {"num_speculative_tokens": 3.0},
            base | {"draft_tensor_parallel_size": 1},
            base | {"draft_decode_context_parallel_size": 1},
            base | {"model": "other-weights"},
            base | {"enable_adaptive_verification": True},
        )
        for request in invalid:
            with self.subTest(request=request), self.assertRaisesRegex(
                ValueError, "native MTP3"
            ):
                _configure_dcp8_speculation(arguments(request))

    def test_split_flags_cannot_bypass_the_dcp8_gate(self):
        for key, value in (
            ("spec_method", "mtp"),
            ("spec_model", "other-weights"),
            ("spec_tokens", 3),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(
                ValueError, "requires --speculative-config"
            ):
                _configure_dcp8_speculation(arguments(**{key: value}))


class DCP8CacheTests(TestCase):
    def make_args(self, **overrides):
        settings = {
            "enable_prefix_caching": True,
            "max_num_seqs": 16,
            "block_size": None,
            "cp_kv_cache_interleave_size": None,
            "dcp_comm_backend": None,
            "distributed_executor_backend": None,
            "enable_extensible_kv_cache": None,
            "mamba_cache_mode": "none",
            "mamba_block_size": None,
        }
        spec = {"method": "mtp", "num_speculative_tokens": 3}
        return arguments(spec, **(settings | overrides))

    def test_flash_apc_preserves_the_kda_checkpoint_layout(self):
        for kind in (CheckpointKind.FLASH_FP8, CheckpointKind.FLASH_NVFP4):
            with self.subTest(kind=kind):
                args = self.make_args()
                _configure_dcp8_cache(args, kind)
                self.assertTrue(args.enable_prefix_caching)
                self.assertEqual(
                    (args.block_size, args.mamba_cache_mode, args.mamba_block_size),
                    (256, "align", 256),
                )
                self.assertTrue(args.attention_config.enable_glm_flash_dcp8_mtp3)

    def test_full_nvfp4_apc_preserves_b64_and_the_native_draft(self):
        args = self.make_args(max_num_seqs=32)
        _configure_dcp8_cache(args, CheckpointKind.MODEL_OPT_MIXED)
        self.assertTrue(args.enable_prefix_caching)
        self.assertEqual(
            (args.block_size, args.mamba_cache_mode, args.mamba_block_size),
            (64, "none", None),
        )
        self.assertEqual(
            args.speculative_config["draft_decode_context_parallel_size"], 8
        )
        self.assertFalse(args.attention_config.enable_glm_flash_dcp8_mtp3)

    def test_other_models_and_unqualified_shapes_keep_their_existing_guard(self):
        for kind, overrides in (
            (CheckpointKind.QWEN38_FLASH_FP8, {}),
            (CheckpointKind.FLASH_FP8, {"max_num_seqs": 17}),
            (CheckpointKind.FLASH_NVFP4, {"max_num_seqs": 17}),
            (CheckpointKind.FLASH_NVFP4, {"speculative_config": None}),
            (CheckpointKind.MODEL_OPT_MIXED, {"max_num_seqs": 33}),
            (CheckpointKind.MODEL_OPT_MIXED, {"speculative_config": None}),
        ):
            with self.subTest(kind=kind, overrides=overrides), self.assertRaisesRegex(ValueError, "DCP8 APC"):
                _configure_dcp8_cache(self.make_args(**overrides), kind)

    def test_disabled_baseline_keeps_mamba_cache_none(self):
        args = self.make_args(enable_prefix_caching=False)
        _configure_dcp8_cache(args, CheckpointKind.FLASH_NVFP4)
        self.assertFalse(args.enable_prefix_caching)
        self.assertEqual(args.mamba_cache_mode, "none")


class FullDCP1CacheTests(TestCase):
    def make_args(self, request=None, **overrides):
        return arguments(
            request,
            **(
                {
                    "block_size": None,
                    "distributed_executor_backend": None,
                    "enable_prefix_caching": None,
                    "enable_extensible_kv_cache": None,
                }
                | overrides
            ),
        )

    def test_full_model_uses_packed_b64_and_native_mtp3_with_no_draft_dcp(self):
        args = self.make_args({"method": "mtp", "num_speculative_tokens": 3})
        _configure_full_dcp1_cache(args)

        self.assertEqual(args.block_size, 64)
        self.assertFalse(args.enable_prefix_caching)
        self.assertFalse(args.enable_extensible_kv_cache)
        self.assertFalse(args.attention_config.enable_glm_flash_dcp8_mtp3)
        self.assertEqual(
            args.speculative_config,
            {
                "method": "mtp",
                "num_speculative_tokens": 3,
                "draft_tensor_parallel_size": 8,
                "draft_decode_context_parallel_size": 1,
            },
        )

    def test_full_dcp1_honors_explicit_prefix_caching(self):
        request = {"method": "mtp", "num_speculative_tokens": 3}
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                args = self.make_args(request, enable_prefix_caching=enabled)
                _configure_full_dcp1_cache(args)
                self.assertIs(args.enable_prefix_caching, enabled)
                self.assertEqual(args.block_size, 64)
                self.assertEqual(args.speculative_config["draft_decode_context_parallel_size"], 1)

    def test_rejects_missing_mtp_and_dcp8_draft_override(self):
        with self.assertRaisesRegex(ValueError, "GLM-5.3-NVFP4 requires"):
            _configure_full_dcp1_cache(self.make_args())
        with self.assertRaisesRegex(ValueError, "with draft TP8/DCP1"):
            _configure_full_dcp1_cache(
                self.make_args(
                    {
                        "method": "mtp",
                        "num_speculative_tokens": 3,
                        "draft_decode_context_parallel_size": 8,
                    }
                )
            )
