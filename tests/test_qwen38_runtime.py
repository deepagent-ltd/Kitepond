# SPDX-License-Identifier: Apache-2.0
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from kitepond.checkpoints import CheckpointKind
from kitepond.runtime import (
    QWEN_BUNDLE,
    QWEN_STOCK_COMMIT,
    QWEN_STOCK_IMAGE,
    _run_vllm,
    file_sha256,
    serve,
    validate_qwen_bundle_archive,
    verify_qwen_native,
)

OVERLAY_COMMIT = "66fd9f42c458b66af913c089c5175d906ef2506b"
OLD_WIP_COMMIT = "0687a0988caf2117d89245de9a55caba6ba35499"
VERSIONS = {"vllm": "0.34.0", "torch": "2.14.0", "flashinfer-python": "0.7.3"}
SOURCE_NAME = "vllm/config/vllm.py"
STOCK_SOURCE = b"stock source\n"
OVERLAY_SOURCE = b"final overlay source\n"


def valid_manifest(root):
    package = root / "vllm"
    source = package / "config" / "vllm.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(STOCK_SOURCE)
    native = package / "_C.abi3.so"
    native.write_bytes(b"native")
    metadata = root / "vllm-0.34.0.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.34.0\n", encoding="utf-8"
    )
    return {
        "schema": 2,
        "base_image": QWEN_STOCK_IMAGE,
        "stock_commit": QWEN_STOCK_COMMIT,
        "overlay_commit": OVERLAY_COMMIT,
        "python": list(sys.version_info[:2]),
        "system": platform.system(),
        "machine": platform.machine(),
        "distributions": dict(VERSIONS),
        "python_files": {SOURCE_NAME: hashlib.sha256(OVERLAY_SOURCE).hexdigest()},
        "native": {"vllm/_C.abi3.so": file_sha256(native)},
    }


def bundle_manifest(root, native, *, target=OVERLAY_COMMIT):
    return {
        "schema": 1,
        "base_image": QWEN_STOCK_IMAGE,
        "stock_revision": QWEN_STOCK_COMMIT,
        "target_revision": target,
        "python": native["python"],
        "system": native["system"],
        "machine": native["machine"],
        "distributions": dict(native["distributions"]),
        "native": dict(native["native"]),
        "python_files": {
            SOURCE_NAME: {
                "base": file_sha256(root / SOURCE_NAME),
                "overlay": native["python_files"][SOURCE_NAME],
            }
        },
    }


def write_bundle(root, native, *, target=OVERLAY_COMMIT, payload=OVERLAY_SOURCE):
    path = root / "qwen-runtime.zip"
    manifest = bundle_manifest(root, native, target=target)
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(f"overlay/{SOURCE_NAME}", payload)
    return path


def load_tool(name):
    script = Path(__file__).parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QwenArchiveInventoryTests(unittest.TestCase):
    def test_rejects_unmanifested_and_duplicate_entries(self):
        for entry in ("overlay/vllm/extra.py", f"overlay/{SOURCE_NAME}"):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                native = valid_manifest(root)
                archive_path = write_bundle(root, native)
                with warnings.catch_warnings(), ZipFile(archive_path, "a") as archive:
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(entry, OVERLAY_SOURCE)
                with ZipFile(archive_path) as archive:
                    with self.assertRaisesRegex(ValueError, "archive.*inventory"):
                        validate_qwen_bundle_archive(archive, native)


class QwenRuntimeDispatchTests(unittest.TestCase):
    def write_manifest(self, root, manifest):
        path = root / "qwen-runtime.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def run_serve(self, root, native, bundle, run):
        model = root / "model"
        model.mkdir(exist_ok=True)
        manifest = self.write_manifest(root, native)
        distribution = SimpleNamespace(locate_file=lambda child: root / child)
        with (
            patch("kitepond.runtime.inspect_checkpoint", return_value=SimpleNamespace(
                kind=CheckpointKind.QWEN38_FLASH_FP8
            )),
            patch("kitepond.runtime.QWEN_NATIVE_MANIFEST", manifest),
            patch("kitepond.runtime.QWEN_BUNDLE", bundle),
            patch("kitepond.runtime.BUNDLE", root / "glm-must-not-be-read.zip"),
            patch(
                "kitepond.runtime.importlib.metadata.version",
                side_effect=lambda name: VERSIONS[name],
            ),
            patch(
                "kitepond.runtime.importlib.metadata.distribution",
                return_value=distribution,
            ),
            patch("kitepond.runtime._run_vllm", side_effect=run) as execute,
        ):
            result = serve([str(model), "--enable"])
        return result, execute

    def test_stock_and_independent_qwen_zip_are_assembled_for_public_serve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = valid_manifest(root)
            bundle = write_bundle(root, native)
            observed = []
            real_distribution = importlib.metadata.distribution

            def run(args, overlay):
                assembled = overlay / "vllm"
                observed.append((args, overlay, assembled))
                self.assertEqual(
                    (assembled / "config" / "vllm.py").read_bytes(), OVERLAY_SOURCE
                )
                self.assertEqual(
                    (assembled / "_C.abi3.so").resolve(),
                    (root / "vllm" / "_C.abi3.so").resolve(),
                )
                self.assertEqual((root / SOURCE_NAME).read_bytes(), STOCK_SOURCE)
                with patch.object(sys, "path", [str(overlay), *sys.path]):
                    distribution = real_distribution("vllm")
                    self.assertEqual(Path(distribution.locate_file("vllm")), assembled)
                    self.assertEqual(
                        Path(distribution.locate_file(SOURCE_NAME)).read_bytes(),
                        OVERLAY_SOURCE,
                    )
                return 0

            output = StringIO()
            with redirect_stdout(output):
                result, execute = self.run_serve(root, native, bundle, run)
            self.assertEqual(result, 0)
            execute.assert_called_once()
            self.assertEqual(observed[0][0], [str(root / "model"), "--enable"])
            self.assertEqual(execute.call_args.args[1], observed[0][1])
            receipt = json.loads(output.getvalue().removeprefix("KITEPOND_QWEN_RUNTIME "))
            self.assertEqual(receipt, {
                "stock_commit": QWEN_STOCK_COMMIT,
                "overlay_commit": OVERLAY_COMMIT,
                "overlay_path": str(observed[0][1]),
            })
            self.assertFalse(observed[0][1].exists())

    def test_missing_or_incorrect_bundle_is_rejected_before_subprocess(self):
        cases = []
        for name in (
            "missing bundle", "stock base changed", "payload changed",
            "target mismatch", "native payload mismatch", "stock equals payload",
            "GLM manifest",
        ):
            cases.append(name)
        for name in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                native = valid_manifest(root)
                bundle = root / "qwen-runtime.zip"
                if name != "missing bundle":
                    target = QWEN_STOCK_COMMIT if name == "target mismatch" else OVERLAY_COMMIT
                    payload = OVERLAY_SOURCE
                    if name == "payload changed":
                        payload = b"tampered payload\n"
                    if name == "stock equals payload":
                        native["python_files"][SOURCE_NAME] = hashlib.sha256(
                            STOCK_SOURCE
                        ).hexdigest()
                        payload = STOCK_SOURCE
                    bundle = write_bundle(root, native, target=target, payload=payload)
                    if name == "native payload mismatch":
                        native["python_files"][SOURCE_NAME] = "d" * 64
                    if name == "stock base changed":
                        (root / SOURCE_NAME).write_bytes(b"unexpected stock\n")
                    if name == "GLM manifest":
                        glm = bundle_manifest(root, native)
                        del glm["base_image"]
                        with ZipFile(bundle, "w") as archive:
                            archive.writestr("manifest.json", json.dumps(glm))
                            archive.writestr(f"overlay/{SOURCE_NAME}", OVERLAY_SOURCE)
                run = unittest.mock.Mock(return_value=0)
                with redirect_stderr(StringIO()):
                    result, execute = self.run_serve(root, native, bundle, run)
                self.assertEqual(result, 2)
                execute.assert_not_called()
                run.assert_not_called()

    def test_missing_native_manifest_fails_before_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            with (
                patch("kitepond.runtime.inspect_checkpoint", return_value=SimpleNamespace(
                    kind=CheckpointKind.QWEN38_FLASH_FP8
                )),
                patch("kitepond.runtime.QWEN_NATIVE_MANIFEST", root / "missing.json"),
                patch("kitepond.runtime._run_vllm") as run,
            ):
                with redirect_stderr(StringIO()):
                    self.assertEqual(serve([str(model), "--enable"]), 2)
            run.assert_not_called()

    def test_native_subprocess_receives_original_argv_and_isolated_runtime_dir(self):
        child = unittest.mock.MagicMock()
        child.wait.return_value = 0
        child.poll.return_value = 0
        child.__enter__.return_value = child
        child.__exit__.return_value = False
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            with patch("kitepond.runtime.subprocess.Popen", return_value=child) as popen:
                args = ["/model", "--enable", "--port=18230"]
                self.assertEqual(_run_vllm(args, runtime), 0)
        command = popen.call_args.args[0]
        self.assertEqual(command[:4], [sys.executable, "-P", "-c", unittest.mock.ANY])
        self.assertEqual(command[4:], ["serve", *args])
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["KITEPOND_RUNTIME_DIR"], str(runtime))
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(runtime))


class QwenNativeManifestTests(unittest.TestCase):
    def write_manifest(self, root, manifest):
        path = root / "qwen-runtime.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def verify(self, root, manifest):
        path = self.write_manifest(root, manifest)
        distribution = SimpleNamespace(locate_file=lambda child: root / child)
        with (
            patch("kitepond.runtime.QWEN_NATIVE_MANIFEST", path),
            patch("kitepond.runtime.importlib.metadata") as metadata,
        ):
            metadata.version.side_effect = lambda name: VERSIONS[name]
            metadata.distribution.return_value = distribution
            return verify_qwen_native()

    def test_stock_native_verification_does_not_require_preinstalled_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = valid_manifest(root)
            self.assertNotEqual(
                (root / SOURCE_NAME).read_bytes(), OVERLAY_SOURCE
            )
            self.assertEqual(self.verify(root, manifest), (root / "vllm").resolve())
            (root / "vllm" / "_C.abi3.so").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Native vLLM file"):
                self.verify(root, manifest)

    def test_unlisted_native_extension_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = valid_manifest(root)
            (root / "vllm" / "unlisted.abi3.so").write_bytes(b"unlisted")
            with self.assertRaisesRegex(ValueError, "native inventory"):
                self.verify(root, manifest)

    def test_missing_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "kitepond.runtime.QWEN_NATIVE_MANIFEST", Path(directory) / "absent.json"
            ):
                with self.assertRaisesRegex(ValueError, "not packaged"):
                    verify_qwen_native()

    def test_old_wip_placeholder_and_mismatched_identities_are_rejected(self):
        invalid = []
        for name, field, value in (
            ("old schema", "schema", 1),
            ("missing image", "base_image", None),
            ("image tag", "base_image", "vllm/vllm-openai:v0.34.0"),
            ("wrong image", "base_image", "vllm/vllm-openai@sha256:" + "0" * 64),
            ("old stock", "stock_commit", OLD_WIP_COMMIT),
            ("placeholder stock", "stock_commit", "0" * 40),
            ("old overlay", "overlay_commit", OLD_WIP_COMMIT),
            ("missing overlay", "overlay_commit", None),
            ("stock overlay", "overlay_commit", QWEN_STOCK_COMMIT),
            ("zero overlay", "overlay_commit", "0" * 40),
            ("placeholder overlay", "overlay_commit", "a" * 40),
            ("short overlay", "overlay_commit", "4b90e1a"),
            ("old distribution", "distributions", dict(VERSIONS, vllm="0.34.1rc0")),
            ("empty Python inventory", "python_files", {}),
            ("empty native inventory", "native", {}),
        ):
            manifest = {
                "schema": 2,
                "base_image": QWEN_STOCK_IMAGE,
                "stock_commit": QWEN_STOCK_COMMIT,
                "overlay_commit": OVERLAY_COMMIT,
                "distributions": dict(VERSIONS),
                "python_files": {SOURCE_NAME: "b" * 64},
                "native": {"vllm/_C.abi3.so": "c" * 64},
            }
            manifest[field] = value
            invalid.append((name, manifest))
        old_wip = invalid[0][1].copy()
        old_wip["source_commit"] = OLD_WIP_COMMIT
        invalid.append(("old WIP source field", old_wip))
        for name, manifest in invalid:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                path = self.write_manifest(Path(directory), manifest)
                with (
                    patch("kitepond.runtime.QWEN_NATIVE_MANIFEST", path),
                    patch("kitepond.runtime.verify_base") as verify_base,
                    self.assertRaises(ValueError),
                ):
                    verify_qwen_native()
                verify_base.assert_not_called()

    def test_invalid_inventory_paths_and_hashes_are_rejected(self):
        for name, inventory in (
            ("absolute", {"/vllm/config/vllm.py": "b" * 64}),
            ("escape", {"vllm/../config/vllm.py": "b" * 64}),
            ("not Python", {"vllm/config/vllm.txt": "b" * 64}),
            ("short hash", {SOURCE_NAME: "abc"}),
            ("record hash", {SOURCE_NAME: {"base": "b" * 64}}),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                manifest = valid_manifest(root)
                manifest["python_files"] = inventory
                with self.assertRaises(ValueError):
                    self.verify(root, manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = valid_manifest(root)
            manifest["native"] = {SOURCE_NAME: "c" * 64}
            with self.assertRaisesRegex(ValueError, "native inventory"):
                self.verify(root, manifest)

    def test_environment_cannot_substitute_a_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = valid_manifest(root)
            replacement = root / "replacement.json"
            replacement.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {
                "KITEPOND_QWEN_RUNTIME_MANIFEST": str(replacement),
                "QWEN_NATIVE_MANIFEST": str(replacement),
            }):
                self.assertEqual(self.verify(root, manifest), (root / "vllm").resolve())
            self.assertEqual(replacement.read_text(encoding="utf-8"), "{}")

    def test_capture_uses_stock_base_and_records_overlay_payload_without_preinstall(self):
        module = load_tool("capture_qwen_runtime")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = valid_manifest(root)
            bundle = bundle_manifest(root, native)
            sources = root / "sources.json"
            sources.write_text(json.dumps(bundle), encoding="utf-8")
            distribution = SimpleNamespace(locate_file=lambda child: root / child)
            with (
                patch.object(
                    module.importlib.metadata,
                    "version",
                    side_effect=lambda name: VERSIONS[name],
                ),
                patch.object(
                    module.importlib.metadata,
                    "distribution",
                    return_value=distribution,
                ),
            ):
                result = module.capture(OVERLAY_COMMIT, root / "manifest.json", sources)
                self.assertEqual((root / SOURCE_NAME).read_bytes(), STOCK_SOURCE)
                (root / SOURCE_NAME).write_bytes(OVERLAY_SOURCE)
                with self.assertRaisesRegex(ValueError, "Installed Python source"):
                    module.capture(OVERLAY_COMMIT, root / "rejected.json", sources)
            self.assertFalse((root / "rejected.json").exists())
            self.assertEqual(result["schema"], 2)
            self.assertEqual(result["base_image"], QWEN_STOCK_IMAGE)
            self.assertEqual(result["stock_commit"], QWEN_STOCK_COMMIT)
            self.assertEqual(result["overlay_commit"], OVERLAY_COMMIT)
            self.assertNotIn("source_commit", result)
            self.assertEqual(result["distributions"], VERSIONS)
            self.assertEqual(result["python_files"], native["python_files"])
            self.assertTrue((root / "manifest.json").is_file())
            with self.assertRaisesRegex(ValueError, "not declared"):
                module.capture(OLD_WIP_COMMIT, root / "old-wip.json", sources)
            self.assertFalse((root / "old-wip.json").exists())



class QwenSealTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.repo = self.root / "vllm-repo"
        self.repo.mkdir()
        self.module = load_tool("seal_qwen_runtime")
        self.paths = sorted(self.module.QWEN_OVERLAY_PYTHON_FILES)
        self.assertEqual(len(self.paths), 26)
        self.new_source = "vllm/models/qwen4_exp/nvidia/ops/qsa_dcp.py"
        self.component_source = "vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py"
        self.assertIn(self.new_source, self.paths)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Kitepond Test")
        self.git("config", "user.email", "kitepond@example.invalid")
        stock_sources = {}
        for name in [*self.paths, self.component_source]:
            if name == self.new_source:
                continue
            payload = f"stock {name}\n".encode()
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            stock_sources[name] = hashlib.sha256(payload).hexdigest()
        self.git("add", "vllm")
        self.git("commit", "--quiet", "-m", "stock")
        self.stock = self.git("rev-parse", "HEAD")
        for name in self.paths:
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"overlay {name}\n", encoding="utf-8")
        self.git("add", "vllm")
        self.git("commit", "--quiet", "-m", "overlay")
        self.overlay = self.git("rev-parse", "HEAD")
        native = valid_manifest(self.root / "installed")
        self.stock_manifest = self.root / "stock.json"
        self.stock_manifest.write_text(json.dumps({
            "schema": 1,
            "stock_revision": self.stock,
            "python": native["python"],
            "system": native["system"],
            "machine": native["machine"],
            "distributions": native["distributions"],
            "native": native["native"],
            "python_sources": stock_sources,
        }), encoding="utf-8")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def seal(self, commit=None, stock_manifest=None, component_patch=None):
        commit = commit or self.overlay
        with (
            patch(
                "kitepond.runtime.QWEN_ALLOWED_OVERLAY_COMMITS",
                frozenset({commit}),
            ),
            patch.object(self.module, "QWEN_STOCK_COMMIT", self.stock),
        ):
            return self.module.seal(
                self.repo,
                stock_manifest or self.stock_manifest,
                commit,
                self.root / "sealed.zip",
                component_patches=(component_patch,) if component_patch else (),
            )

    def test_seal_reads_exact_committed_26_file_inventory(self):
        changed = self.repo / self.paths[0]
        committed = changed.read_bytes()
        changed.write_bytes(b"uncommitted substitution\n")
        result = self.seal()
        self.assertEqual(set(result["python_files"]), set(self.paths))
        self.assertEqual(result["stock_revision"], self.stock)
        self.assertEqual(result["target_revision"], self.overlay)
        self.assertIsNone(result["python_files"][self.new_source]["base"])
        for name, record in result["python_files"].items():
            if name != self.new_source:
                stock = f"stock {name}\n".encode()
                self.assertEqual(record["base"], hashlib.sha256(stock).hexdigest())
            overlay = f"overlay {name}\n".encode()
            self.assertEqual(record["overlay"], hashlib.sha256(overlay).hexdigest())
        with ZipFile(self.root / "sealed.zip") as archive:
            self.assertEqual(archive.read(f"overlay/{self.paths[0]}"), committed)
            self.assertEqual(json.loads(archive.read("manifest.json")), result)

    def test_seal_applies_component_patch_without_editing_the_checkout(self):
        name = "vllm/v1/hisparse/layout.py"
        component_patch = self.root / "component.patch"
        component_patch.write_text(
            f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n"
            f"-overlay {name}\n+packed state pages\n",
            encoding="utf-8",
        )
        result = self.seal(component_patch=component_patch)
        payload = b"packed state pages\n"
        self.assertEqual(result["python_files"][name]["overlay"], hashlib.sha256(payload).hexdigest())
        self.assertEqual((self.repo / name).read_text(), f"overlay {name}\n")
        with ZipFile(self.root / "sealed.zip") as archive:
            self.assertEqual(archive.read(f"overlay/{name}"), payload)

    def test_seal_rejects_component_patch_that_adds_undeclared_files(self):
        component_patch = self.root / "component.patch"
        component_patch.write_text(
            "--- /dev/null\n+++ b/vllm/undeclared.py\n@@ -0,0 +1 @@\n+undeclared\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "file inventory"):
            self.seal(component_patch=component_patch)
        self.assertFalse((self.root / "sealed.zip").exists())

    def test_seal_accepts_only_declared_component_added_source(self):
        name = "vllm/v1/hisparse/qwen_index_pool.py"
        payload = b"INDEX_PAGE_BYTES = 425984\n"
        component_patch = self.root / "index.patch"
        component_patch.write_bytes(
            f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+".encode() + payload
        )
        result = self.seal(component_patch=component_patch)
        self.assertIsNone(result["python_files"][name]["base"])
        self.assertEqual(
            result["python_files"][name]["overlay"], hashlib.sha256(payload).hexdigest()
        )
        self.assertFalse((self.repo / name).exists())
        with ZipFile(self.root / "sealed.zip") as archive:
            self.assertEqual(archive.read(f"overlay/{name}"), payload)

    def test_seal_reads_stock_source_used_only_by_a_component_patch(self):
        name = self.component_source
        component_patch = self.root / "stride.patch"
        component_patch.write_text(
            f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n"
            f"-stock {name}\n+physical block stride\n",
            encoding="utf-8",
        )
        result = self.seal(component_patch=component_patch)
        self.assertEqual(len(result["python_files"]), 27)
        self.assertEqual(
            result["python_files"][name]["base"], hashlib.sha256(f"stock {name}\n".encode()).hexdigest()
        )
        with ZipFile(self.root / "sealed.zip") as archive:
            self.assertEqual(archive.read(f"overlay/{name}"), b"physical block stride\n")

    def test_seal_rejects_commit_outside_runtime_allowlist(self):
        with (
            patch.object(self.module, "QWEN_STOCK_COMMIT", self.stock),
            self.assertRaisesRegex(ValueError, "not declared"),
        ):
            self.module.seal(
                self.repo, self.stock_manifest, OLD_WIP_COMMIT,
                self.root / "sealed.zip",
            )
        self.assertFalse((self.root / "sealed.zip").exists())

    def test_seal_rejects_missing_commit_and_mismatched_head(self):
        missing = "0123456789abcdef0123456789abcdef01234567"
        with self.assertRaisesRegex(ValueError, "commit"):
            self.seal(missing)
        self.git("checkout", "--quiet", "--detach", self.stock)
        with self.assertRaisesRegex(ValueError, "HEAD"):
            self.seal()
        self.assertFalse((self.root / "sealed.zip").exists())

    def test_seal_rejects_undeclared_python_and_native_diffs(self):
        (self.repo / "vllm" / "undeclared.py").write_text("undeclared\n")
        self.git("add", "vllm/undeclared.py")
        self.git("commit", "--quiet", "-m", "undeclared Python")
        self.overlay = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(ValueError, "26"):
            self.seal()
        (self.repo / "vllm" / "changed.abi3.so").write_bytes(b"native")
        self.git("add", "vllm/changed.abi3.so")
        self.git("commit", "--quiet", "-m", "native")
        self.overlay = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(ValueError, "Python"):
            self.seal()
        self.assertFalse((self.root / "sealed.zip").exists())

    def test_seal_rejects_stock_manifest_disagreement(self):
        stock = json.loads(self.stock_manifest.read_text(encoding="utf-8"))
        name = next(name for name in self.paths if name != self.new_source)
        stock["python_sources"][name] = "0" * 64
        self.stock_manifest.write_text(json.dumps(stock), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stock"):
            self.seal()
        self.assertFalse((self.root / "sealed.zip").exists())


BUILD_REPOSITORY = os.environ.get("KITEPOND_TEST_VLLM_REPOSITORY")


@unittest.skipUnless(
    BUILD_REPOSITORY and shutil.which("uv"),
    "set KITEPOND_TEST_VLLM_REPOSITORY and provide uv for real release builds",
)
class QwenReleaseBuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parents[1]
        self.script = self.root / "tools" / "build_release.sh"

    def build(self, output, environment=None, root=None):
        root = Path(root) if root is not None else self.root
        env = os.environ.copy()
        for name in ("QWEN_BUNDLE", "QWEN_NATIVE_MANIFEST", "KITEPOND_INCLUDE_WIP"):
            env.pop(name, None)
        env.update(environment or {})
        return subprocess.run(
            [
                "uv", "run", "--python", sys.executable, "--no-project",
                "--with", "setuptools>=68", "--with", "wheel",
                "bash", str(root / "tools" / "build_release.sh"),
                BUILD_REPOSITORY, str(output),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )

    def assert_build_succeeded(self, result):
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_qwen_release_requires_both_resources_and_builds_with_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = valid_manifest(root)
            bundle = write_bundle(root, native)
            native_manifest = root / "qwen-runtime.json"
            native_manifest.write_text(json.dumps(native), encoding="utf-8")
            # CI inputs can come from a private workspace with umask 077.
            bundle.chmod(0o600)
            native_manifest.chmod(0o600)
            default_output = root / "default"
            candidate_output = root / "candidate"
            missing = self.build(default_output)
            self.assertEqual(missing.returncode, 1)
            self.assertIn("Qwen releases require QWEN_BUNDLE and QWEN_NATIVE_MANIFEST", missing.stderr)
            self.assertFalse(default_output.exists())
            self.assert_build_succeeded(self.build(
                candidate_output,
                {
                    "QWEN_BUNDLE": str(bundle),
                    "QWEN_NATIVE_MANIFEST": str(native_manifest),
                },
            ))

            candidate_wheel_path = next(candidate_output.glob("*.whl"))
            compat = self.root / "compat"
            with ZipFile(candidate_wheel_path) as wheel:
                names = set(wheel.namelist())
                patches = {
                    "kitepond/compat/vllm/v035/framework/runtime.patch",
                    "kitepond/compat/vllm/v035/models/qwen435b/hisparse-nvfp4.patch",
                }
                self.assertEqual({n for n in names if n.endswith(".patch")}, patches)
                for name in patches:
                    path = self.root / name.removeprefix("kitepond/")
                    self.assertEqual(wheel.read(name), path.read_bytes())
                with ZipFile(BytesIO(wheel.read("kitepond/v034-runtime.zip"))) as stock:
                    targets = [
                        line.removeprefix("+++ b/")
                        for patch_path in (compat / "vllm/v034/framework").glob("*.patch")
                        for line in patch_path.read_text(encoding="utf-8").splitlines()
                        if line.startswith("+++ b/vllm/")
                    ]
                    self.assertTrue(targets)
                    self.assertCountEqual(targets, set(targets))
                    for path in targets:
                        self.assertIn(f"overlay/{path}", stock.namelist())
                self.assertEqual(
                    names & {
                        "kitepond/v034-runtime.zip",
                        "kitepond/qwen-runtime.zip",
                        "kitepond/qwen-runtime.json",
                    },
                    {
                        "kitepond/v034-runtime.zip",
                        "kitepond/qwen-runtime.zip",
                        "kitepond/qwen-runtime.json",
                    },
                )
                self.assertEqual(wheel.read("kitepond/qwen-runtime.zip"), bundle.read_bytes())
                for member in ("kitepond/qwen-runtime.zip", "kitepond/qwen-runtime.json"):
                    self.assertEqual((wheel.getinfo(member).external_attr >> 16) & 0o777, 0o644)
                self.assertEqual(
                    wheel.read("kitepond/qwen-runtime.json"), native_manifest.read_bytes()
                )
                runtime = wheel.read("kitepond/runtime.py")
                self.assertIn(b"QWEN_BUNDLE", runtime)
                self.assertIn(b"_assemble_qwen_runtime", runtime)
            with tarfile.open(next(candidate_output.glob("*.tar.gz")), "r:gz") as source:
                shipped = {
                    item.name.split("/", 1)[1] for item in source
                    if item.isfile() and "/compat/" in item.name
                }
                self.assertEqual(shipped, {
                    path.relative_to(self.root).as_posix() for path in compat.rglob("*")
                    if path.suffix in {".patch", ".json"}
                })
                self.assertTrue(any(
                    name.endswith("/tools/seal_qwen_runtime.py") for name in source.getnames()
                ))

    def test_legacy_glm_only_release_accepts_no_qwen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = root / "repository"
            subprocess.run(
                ["git", "clone", "--quiet", "--shared", str(self.root), str(repository)],
                check=True,
            )
            project_path = repository / "pyproject.toml"
            project = project_path.read_text(encoding="utf-8")
            version = tomllib.loads(project)["project"]["version"]
            project_path.write_text(
                project.replace(f'version = "{version}"', 'version = "0.2.0"', 1)
                .replace(', "qwen-runtime.zip", "qwen-runtime.json"', ''),
                encoding="utf-8",
            )
            (repository / "compat/vllm/v034/models/qwen38flash/native-runtime.json").unlink()
            shutil.copyfile(self.script, repository / "tools" / "build_release.sh")

            output = root / "glm-only"
            self.assert_build_succeeded(self.build(
                output, {"KITEPOND_INCLUDE_WIP": "1"}, root=repository,
            ))
            with ZipFile(output / "kitepond-0.2.0-py3-none-any.whl") as wheel:
                self.assertIn("kitepond/v034-runtime.zip", wheel.namelist())
                self.assertNotIn("kitepond/qwen-runtime.zip", wheel.namelist())
                self.assertNotIn("kitepond/qwen-runtime.json", wheel.namelist())

    def test_default_build_validates_with_archived_allowlist_not_worktree(self):
        undeclared = "0123456789abcdef0123456789abcdef01234567"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = root / "repository"
            shutil.copytree(
                self.root,
                repository,
                ignore=shutil.ignore_patterns(
                    ".git", ".venv", ".ruff_cache", "__pycache__", "*.pyc"
                ),
            )

            def git(*args):
                return subprocess.run(
                    ["git", "-C", str(repository), *args],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            git("init", "--quiet")
            git("config", "user.name", "Kitepond Test")
            git("config", "user.email", "kitepond@example.invalid")
            git("add", ".")
            git("commit", "--quiet", "-m", "archived implementation")
            runtime_path = repository / "src" / "kitepond" / "runtime.py"
            runtime = runtime_path.read_text(encoding="utf-8")
            marker = "QWEN_ALLOWED_OVERLAY_COMMITS = frozenset({\n"
            self.assertEqual(runtime.count(marker), 1)
            runtime_path.write_text(
                runtime.replace(marker, marker + f'    "{undeclared}",\n'),
                encoding="utf-8",
            )
            self.assertEqual(git("diff", "--name-only"), "src/kitepond/runtime.py")

            payload_root = root / "payload"
            native = valid_manifest(payload_root)
            native["overlay_commit"] = undeclared
            bundle = write_bundle(payload_root, native, target=undeclared)
            native_manifest = root / "qwen-runtime.json"
            native_manifest.write_text(json.dumps(native), encoding="utf-8")
            output = root / "rejected"
            result = self.build(output, {
                "QWEN_BUNDLE": str(bundle),
                "QWEN_NATIVE_MANIFEST": str(native_manifest),
            }, root=repository)
            self.assertNotEqual(result.returncode, 0, msg=result.stdout)
            self.assertIn("not declared", result.stderr)
            self.assertFalse(list(output.glob("*.whl")))

    def test_pair_and_identity_failures_happen_before_a_wheel_is_built(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = valid_manifest(root)
            bundle = write_bundle(root, native)
            native_manifest = root / "qwen-runtime.json"
            native_manifest.write_text(json.dumps(native), encoding="utf-8")
            output = root / "rejected"
            result = self.build(output, {"QWEN_BUNDLE": str(bundle)})
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(list(output.glob("*.whl")))

            wrong_root = root / "wrong"
            valid_manifest(wrong_root)
            wrong = write_bundle(wrong_root, native, target=QWEN_STOCK_COMMIT)
            result = self.build(output, {
                "QWEN_BUNDLE": str(wrong),
                "QWEN_NATIVE_MANIFEST": str(native_manifest),
                "KITEPOND_INCLUDE_WIP": "1",
            })
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("target_revision", result.stderr)
            self.assertFalse(list(output.glob("*.whl")))


if __name__ == "__main__":
    unittest.main()
