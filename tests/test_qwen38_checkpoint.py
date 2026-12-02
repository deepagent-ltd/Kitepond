import copy
import json
import tempfile
import unittest
from pathlib import Path

from kitepond.checkpoints import (
    QWEN38_FLASH_ARCHITECTURE,
    CheckpointKind,
    inspect_checkpoint,
)


def qwen_config():
    layers = ["linear_attention"] * 3 + ["full_attention"]
    return {
        "architectures": [QWEN38_FLASH_ARCHITECTURE],
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "indexer_budget": 2048,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": layers * 12,
            "mtp_num_hidden_layers": 1,
            "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "weight_per_tensor": False,
            "act_per_tensor": False,
        },
    }


class QwenCheckpointInspectionTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "not-a-model-name-based-check"
        self.path.mkdir()
        self.write_json("config.json", qwen_config())
        self.write_json(
            "model.safetensors.index.json",
            {
                "metadata": {"total_size": 11},
                "weight_map": {
                    "target": "model-1.safetensors",
                    "draft": "model-2.safetensors",
                    "shared": "model-2.safetensors",
                },
            },
        )
        (self.path / "model-1.safetensors").write_bytes(b"first")
        (self.path / "model-2.safetensors").write_bytes(b"second")

    def write_json(self, name, value):
        (self.path / name).write_text(json.dumps(value), encoding="utf-8")

    def test_official_fp8_metadata_has_exact_target_draft_and_qsa_geometry(self):
        checkpoint = inspect_checkpoint(self.path)
        self.assertEqual(checkpoint.kind, CheckpointKind.QWEN38_FLASH_FP8)
        self.assertEqual(checkpoint.architecture, QWEN38_FLASH_ARCHITECTURE)
        self.assertEqual(checkpoint.context_limit, 262144)
        self.assertEqual(checkpoint.num_hidden_layers, 48)
        self.assertEqual(checkpoint.layer_types.count("full_attention"), 12)
        self.assertEqual(checkpoint.layer_types.count("linear_attention"), 36)
        self.assertEqual(checkpoint.shard_count, 2)
        self.assertEqual(checkpoint.shard_file_bytes, 11)
        self.assertEqual(checkpoint.declared_tensor_bytes, 11)
        self.assertEqual(
            (
                checkpoint.qwen.num_attention_heads,
                checkpoint.qwen.num_key_value_heads,
                checkpoint.qwen.head_dim,
                checkpoint.qwen.num_qsa_layers,
                checkpoint.qwen.num_gdn_layers,
                checkpoint.qwen.num_draft_qsa_layers,
                checkpoint.qwen.indexer_budget,
                checkpoint.qwen.indexer_head_dim,
                checkpoint.qwen.indexer_compress_ratio,
            ),
            (24, 2, 256, 12, 36, 1, 2048, 128, 4),
        )

    def test_explicit_e4m3_is_accepted_but_other_weight_formats_are_not(self):
        config = qwen_config()
        config["quantization_config"]["fmt"] = "e4m3"
        self.write_json("config.json", config)
        self.assertEqual(
            inspect_checkpoint(self.path).kind, CheckpointKind.QWEN38_FLASH_FP8
        )

        invalid = []
        for field, value in (
            ("quant_method", "modelopt"),
            ("fmt", "e5m2"),
            ("activation_scheme", "static"),
            ("weight_block_size", [64, 128]),
            ("weight_per_tensor", True),
            ("act_per_tensor", True),
            ("kv_cache_scheme", "fp8"),
        ):
            changed = qwen_config()
            changed["quantization_config"][field] = value
            invalid.append(changed)
        missing = qwen_config()
        del missing["quantization_config"]["weight_per_tensor"]
        invalid.append(missing)
        for config in invalid:
            with self.subTest(quantization=config["quantization_config"]):
                self.write_json("config.json", config)
                with self.assertRaisesRegex(ValueError, "E4M3 FP8 weights"):
                    inspect_checkpoint(self.path)

    def test_quantization_sidecar_is_rejected(self):
        self.write_json("hf_quant_config.json", {"quantization": {}})
        with self.assertRaisesRegex(ValueError, "quantization sidecar"):
            inspect_checkpoint(self.path)

    def test_unknown_architecture_and_changed_model_geometry_fail_closed(self):
        changes = []
        unknown = qwen_config()
        unknown["architectures"] = ["Qwen4ExpForCausalLM"]
        changes.append((unknown, "supported GLM-5.3 or Qwen3.8"))
        for path, value, message in (
            (("model_type",), "qwen4_exp_text", "supported GLM-5.3"),
            (("text_config", "model_type"), "qwen4_exp", "qwen4_exp_text"),
            (("text_config", "num_attention_heads"), 32, "geometry"),
            (("text_config", "num_key_value_heads"), 4, "geometry"),
            (("text_config", "head_dim"), 128, "geometry"),
            (("text_config", "num_hidden_layers"), 47, "geometry"),
            (("text_config", "max_position_embeddings"), 1048576, "geometry"),
            (("text_config", "indexer_budget"), 4096, "geometry"),
            (("text_config", "indexer_compress_ratio"), 8, "geometry"),
            (("text_config", "linear_num_value_heads"), 16, "geometry"),
        ):
            changed = qwen_config()
            target = changed
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = value
            changes.append((changed, message))
        for config, message in changes:
            with self.subTest(message=message, config=copy.deepcopy(config)):
                self.write_json("config.json", config)
                with self.assertRaisesRegex(ValueError, message):
                    inspect_checkpoint(self.path)

    def test_target_and_draft_layer_types_cannot_be_reinterpreted(self):
        target = qwen_config()
        target["text_config"]["layer_types"][0] = "full_attention"
        draft = qwen_config()
        draft["text_config"]["mtp"]["layer_types"] = ["linear_attention"]
        missing_draft = qwen_config()
        del missing_draft["text_config"]["mtp"]
        for config, message in (
            (target, "36 GDN and 12 target QSA"),
            (draft, "one native draft QSA"),
            (missing_draft, "one native draft QSA"),
        ):
            with self.subTest(message=message):
                self.write_json("config.json", config)
                with self.assertRaisesRegex(ValueError, message):
                    inspect_checkpoint(self.path)


if __name__ == "__main__":
    unittest.main()
