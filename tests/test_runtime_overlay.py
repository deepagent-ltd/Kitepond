import hashlib
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from kitepond.checkpoints import CheckpointKind
from kitepond.integrations.vllm import v035
from kitepond.models.qwen435b.runtime import HISPARSE_NVFP4
from kitepond.ops.cli import main
from kitepond.runtime import (
    _serve_checkpoint_kind,
    assemble_tree,
    file_sha256,
    serve,
    verify_base,
)


class RuntimeDispatchTests(TestCase):
    def test_only_serve_with_an_explicit_enable_uses_the_overlay(self):
        cases = (
            ["serve", "/model", "-tp", "8", "--config", "launch.yaml"],
            ["bench", "serve", "--num-prompts", "64"],
            ["serve", "--", "--enable"],
        )
        for argv in cases:
            with self.subTest(argv=argv), patch(
                "kitepond.ops.cli.os.execvp", return_value=0
            ) as execute:
                self.assertEqual(main(argv), 0)
                execute.assert_called_once_with("vllm", ["vllm", *argv])

    def test_enabled_serve_passes_native_arguments_to_the_parser(self):
        argv = ["serve", "/model", "-dp", "8", "--enable", "--port=18120"]
        with patch("kitepond.runtime.serve", return_value=0) as serve:
            self.assertEqual(main(argv), 0)
            serve.assert_called_once_with(argv[1:])

    def test_enable_before_the_qwen_model_preserves_model_first_dispatch(self):
        with TemporaryDirectory() as model, patch(
            "kitepond.runtime.inspect_checkpoint",
            return_value=SimpleNamespace(kind=CheckpointKind.QWEN38_FLASH_FP8),
        ) as checkpoint:
            self.assertEqual(
                _serve_checkpoint_kind(["--enable", model, "-tp", "8"]),
                CheckpointKind.QWEN38_FLASH_FP8,
            )
            checkpoint.assert_called_once_with(Path(model))

    def test_qwen4_serve_uses_the_isolated_v035_runtime(self):
        with (
            TemporaryDirectory() as model,
            patch("kitepond.runtime.inspect_checkpoint", return_value=SimpleNamespace(
                kind=CheckpointKind.QWEN4_35B_NVFP4,
            )),
            patch("kitepond.models.qwen435b.runtime.assemble_qwen4_runtime") as assemble,
            patch("kitepond.runtime._run_vllm", return_value=0) as run,
        ):
            argv = [model, "--enable", "-tp", "1"]
            self.assertEqual(serve(argv), 0)
            assemble.assert_called_once()
            (overlay,) = assemble.call_args.args
            run.assert_called_once_with(argv, overlay)
            self.assertFalse(overlay.exists())

    def test_nonleading_model_uses_the_native_parser(self):
        with (
            TemporaryDirectory() as model,
            patch("kitepond.vllm_cli.parse_serve_model", return_value=model) as parse,
            patch("kitepond.runtime.inspect_checkpoint", return_value=SimpleNamespace(
                kind=CheckpointKind.QWEN38_FLASH_FP8,
            )) as checkpoint,
        ):
            for argv in (
                ["--model", model, "-tp", "8"],
                [f"--model={model}", "-tp", "8"],
                ["--config", "serve.yaml"],
                ["--port=8000", model, "--served-model-name=--enable"],
            ):
                with self.subTest(argv=argv):
                    self.assertEqual(
                        _serve_checkpoint_kind(["--enable", *argv]),
                        CheckpointKind.QWEN38_FLASH_FP8,
                    )
                    parse.assert_called_with(argv)
                    checkpoint.assert_called_with(Path(model))


class V035RuntimeTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.base = self.root / "base"
        (self.base / "vllm").mkdir(parents=True)
        (self.base / f"vllm-{v035.VLLM_VERSION}.dist-info").mkdir()
        self.source = self.base / "vllm/example.py"
        self.source.write_bytes(b"stock\n")
        self.enterContext(patch.object(v035, "_vllm_root", return_value=self.base))
        self.framework = self.layer("stock", "shared")
        self.enterContext(patch.object(v035, "FRAMEWORK", self.framework))

    def layer(self, before, after):
        path = self.root / f"{after}.patch"
        path.write_text(
            "--- a/vllm/example.py\n+++ b/vllm/example.py\n"
            f"@@ -1 +1 @@\n-{before}\n+{after}\n",
            encoding="utf-8",
        )
        return v035.SourcePatch(path, {"vllm/example.py": (
            hashlib.sha256(f"{before}\n".encode()).hexdigest(),
            hashlib.sha256(f"{after}\n".encode()).hexdigest(),
        )})

    def test_framework_is_independent_and_model_extends_its_output(self):
        for layer, result in ((None, "shared"), (self.layer("shared", "model"), "model")):
            with self.subTest(result=result):
                overlay = self.root / result
                v035.assemble_runtime(overlay, layer)
                self.assertEqual((overlay / "vllm/example.py").read_text(), result + "\n")
                with patch.object(v035, "_vllm_root", return_value=overlay):
                    v035.verify_runtime(layer)
                self.assertEqual(self.source.read_bytes(), b"stock\n")

    def test_model_cannot_bypass_the_framework(self):
        with self.assertRaisesRegex(ValueError, "Incompatible vLLM patch inputs"):
            v035.assemble_runtime(self.root / "bad", self.layer("stock", "model"))
        self.assertFalse((self.root / "bad/vllm").exists())

    def test_framework_output_must_match_before_applying_model(self):
        path = self.framework.path
        path.write_bytes(path.read_bytes().replace(b"+shared", b"+wrong"))
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            v035.assemble_runtime(self.root / "bad", self.layer("shared", "model"))
        self.assertEqual(self.source.read_bytes(), b"stock\n")


class RuntimeOverlayTests(TestCase):
    def test_shipped_patches_declare_each_source_and_chain_shared_hashes(self):
        for layer in (v035.FRAMEWORK, HISPARSE_NVFP4):
            targets = [
                line.removeprefix("+++ b/")
                for line in layer.path.read_text(encoding="utf-8").splitlines()
                if line.startswith("+++ b/")
            ]
            self.assertCountEqual(targets, layer.sources.keys())
        self.assertEqual(
            v035.runtime_patches(HISPARSE_NVFP4), (v035.FRAMEWORK, HISPARSE_NVFP4)
        )

    def test_isolated_overlay_replaces_python_and_keeps_native_library(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stock = root / "stock"
            stock.mkdir()
            original = stock / "__init__.py"
            original.write_bytes(b"stock")
            library = stock / "_native.so"
            library.write_bytes(b"native")
            replacement = b"overlay"
            manifest = {"python_files": {"vllm/__init__.py": {
                "base": hashlib.sha256(b"stock").hexdigest(),
                "overlay": hashlib.sha256(replacement).hexdigest(),
            }}}
            with ZipFile(root / "compat.zip", "w") as archive:
                archive.writestr("overlay/vllm/__init__.py", replacement)
                candidate = root / "vllm"
                assemble_tree(archive, manifest, stock, candidate)
                self.assertEqual(original.read_bytes(), b"stock")
                self.assertEqual((candidate / "__init__.py").read_bytes(), replacement)
                self.assertEqual((candidate / "_native.so").resolve(), library.resolve())
                with self.assertRaisesRegex(ValueError, "Base vLLM source differs"):
                    original.write_bytes(b"different")
                    assemble_tree(archive, manifest, stock, root / "rejected")
                self.assertFalse((root / "rejected").exists())

    def test_glm_base_verification_keeps_overlay_records_out_of_qwen_hash_checks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "vllm"
            package.mkdir()
            native = package / "_C.abi3.so"
            native.write_bytes(b"native")
            (package / "glm-extra.abi3.so").write_bytes(b"unchanged GLM policy")
            manifest = {
                "python": list(sys.version_info[:2]),
                "system": platform.system(),
                "machine": platform.machine(),
                "distributions": {"vllm": "0.34.0"},
                "native": {"vllm/_C.abi3.so": file_sha256(native)},
                "python_files": {"vllm/config/vllm.py": {
                    "base": "a" * 64, "overlay": "b" * 64,
                }},
            }
            distribution = SimpleNamespace(locate_file=lambda name: package)
            with patch("kitepond.runtime.importlib.metadata") as metadata:
                metadata.version.return_value = "0.34.0"
                metadata.distribution.return_value = distribution
                self.assertEqual(verify_base(manifest), package.resolve())
