# SPDX-License-Identifier: Apache-2.0
"""Run enabled vLLM serve with model-specific compatibility preflight."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from kitepond.checkpoints import CheckpointKind, inspect_checkpoint
from kitepond.models.qwen38flash.capability import QWEN_VLLM_VERSION

BUNDLE = Path(__file__).with_name("v034-runtime.zip")
QWEN_BUNDLE = Path(__file__).with_name("qwen-runtime.zip")
QWEN_NATIVE_MANIFEST = Path(__file__).with_name("qwen-runtime.json")
QWEN_STOCK_IMAGE = (
    "vllm/vllm-openai@sha256:"
    "cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
)
QWEN_STOCK_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
QWEN_ALLOWED_OVERLAY_COMMITS = frozenset({
    "66fd9f42c458b66af913c089c5175d906ef2506b",
})
QWEN_OVERLAY_PYTHON_FILES = frozenset({
    "vllm/config/vllm.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py",
    "vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py",
    "vllm/models/qwen4_exp/common/qsa_indexer.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_dcp.py",
    "vllm/models/qwen4_exp/nvidia/qsa.py",
    "vllm/models/qwen4_exp/nvidia/qsa_indexer.py",
    "vllm/v1/attention/backend.py",
    "vllm/v1/core/kv_cache_coordinator.py",
    "vllm/v1/core/kv_cache_planning.py",
    "vllm/v1/core/kv_cache_utils.py",
    "vllm/v1/core/single_type_kv_cache_manager.py",
    "vllm/v1/hisparse/binding.py",
    "vllm/v1/hisparse/layout.py",
    "vllm/v1/hisparse/runtime.py",
    "vllm/v1/kv_cache_interface.py",
    "vllm/v1/kv_offload/cpu/shared_offload_region.py",
    "vllm/v1/worker/gpu/attn_utils.py",
    "vllm/v1/worker/gpu/model_runner.py",
    "vllm/v1/worker/gpu/spec_decode/speculator.py",
    "vllm/v1/worker/utils.py",
})
QWEN_STOCK_DISTRIBUTIONS = {
    "vllm": QWEN_VLLM_VERSION,
    "torch": "2.14.0",
    "flashinfer-python": "0.7.3",
}
CLI = "from kitepond.vllm_cli import run_enabled_serve; run_enabled_serve()"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _package_path(name: str) -> Path:
    parts = PurePosixPath(name).parts
    if len(parts) < 2 or parts[0] != "vllm" or ".." in parts or "\\" in name:
        raise ValueError(f"Invalid runtime bundle path: {name!r}")
    return Path(*parts[1:])


def require_qwen_overlay_commit(value: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[0-9a-f]{40}", value) is None
        or len(set(value)) == 1
        or value == QWEN_STOCK_COMMIT
        or value not in QWEN_ALLOWED_OVERLAY_COMMITS
    ):
        raise ValueError("Qwen overlay commit is not declared by this Kitepond package")
    return value


def _validate_qwen_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict) or manifest.get("schema") != 2:
        raise ValueError("Qwen runtime manifest must use schema 2")
    if manifest.get("base_image") != QWEN_STOCK_IMAGE:
        raise ValueError("Qwen runtime manifest has an unexpected stock image")
    if manifest.get("stock_commit") != QWEN_STOCK_COMMIT:
        raise ValueError("Qwen runtime manifest has an unexpected stock commit")
    require_qwen_overlay_commit(manifest.get("overlay_commit"))
    if manifest.get("distributions") != QWEN_STOCK_DISTRIBUTIONS:
        raise ValueError("Qwen runtime manifest does not match the stock image distributions")
    if any(name not in manifest for name in ("python", "system", "machine")):
        raise ValueError("Qwen runtime manifest has incomplete platform identity")
    if "source_commit" in manifest:
        raise ValueError("Qwen runtime manifest must distinguish stock and overlay commits")
    for field, suffix in (("python_files", ".py"), ("native", ".so")):
        inventory = manifest.get(field)
        if not isinstance(inventory, dict) or not inventory:
            raise ValueError(f"Qwen runtime manifest has an empty {field} inventory")
        for name, expected in inventory.items():
            if not isinstance(name, str):
                raise ValueError(f"Invalid Qwen {field} inventory path")
            path = _package_path(name)
            if (
                path.suffix != suffix
                or not isinstance(expected, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected) is None
            ):
                raise ValueError(f"Invalid Qwen {field} inventory entry: {name}")


def verify_base(manifest: dict, *, exact_native: bool = False) -> Path:
    if manifest["python"] != list(sys.version_info[:2]):
        raise ValueError(f"Python must match the runtime bundle: {manifest['python']}")
    if manifest["system"] != platform.system() or manifest["machine"] != platform.machine():
        raise ValueError("This runtime bundle was built for a different operating system or architecture")
    for name, expected in manifest["distributions"].items():
        observed = importlib.metadata.version(name)
        if observed != expected:
            raise ValueError(f"Expected {name} {expected}; found {observed}")
    distribution = importlib.metadata.distribution("vllm")
    package = Path(distribution.locate_file("vllm")).resolve(strict=True)
    if exact_native:
        observed = {
            f"vllm/{path.relative_to(package).as_posix()}"
            for path in package.rglob("*.so")
        }
        if observed != set(manifest["native"]):
            raise ValueError("Qwen native inventory differs from the qualified image")
    for name, expected in manifest["native"].items():
        path = package / _package_path(name)
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Native vLLM file differs from the qualified image: {name}")
    return package


def _read_qwen_native() -> tuple[Path, dict]:
    if not QWEN_NATIVE_MANIFEST.is_file():
        raise ValueError("Qwen native ABI manifest is not packaged")
    manifest = json.loads(QWEN_NATIVE_MANIFEST.read_text(encoding="utf-8"))
    _validate_qwen_manifest(manifest)
    return verify_base(manifest, exact_native=True), manifest


def verify_qwen_native() -> Path:
    return _read_qwen_native()[0]


def _validate_qwen_bundle(native: dict, bundle: dict) -> None:
    if not isinstance(bundle, dict) or bundle.get("schema") != 1:
        raise ValueError("Qwen runtime bundle must use the sealed overlay schema")
    if bundle.get("base_image") != QWEN_STOCK_IMAGE:
        raise ValueError("Qwen runtime bundle has an unexpected stock image")
    if bundle.get("stock_revision") != native["stock_commit"]:
        raise ValueError("Qwen runtime bundle has an unexpected stock commit")
    if bundle.get("target_revision") != native["overlay_commit"]:
        raise ValueError("Qwen runtime bundle target_revision does not match overlay_commit")
    for field in ("python", "system", "machine", "distributions", "native"):
        if bundle.get(field) != native[field]:
            raise ValueError(f"Qwen runtime bundle has inconsistent stock {field}")
    records = bundle.get("python_files")
    final = native["python_files"]
    if not isinstance(records, dict) or not records or records.keys() != final.keys():
        raise ValueError("Qwen runtime bundle payload inventory does not match the native manifest")
    distinct = False
    for name, expected in final.items():
        record = records[name]
        path = _package_path(name)
        if path.suffix != ".py" or not isinstance(record, dict):
            raise ValueError(f"Invalid Qwen runtime bundle payload entry: {name}")
        base, overlay = record.get("base"), record.get("overlay")
        if (
            (base is not None and (
                not isinstance(base, str) or re.fullmatch(r"[0-9a-f]{64}", base) is None
            ))
            or overlay != expected
        ):
            raise ValueError(f"Qwen runtime bundle payload hash mismatch: {name}")
        distinct |= base != overlay
    if not distinct:
        raise ValueError("Qwen runtime bundle must contain sources distinct from stock")


def validate_qwen_bundle_archive(archive: ZipFile, native: dict) -> dict:
    bundle = json.loads(archive.read("manifest.json"))
    _validate_qwen_bundle(native, bundle)
    expected_entries = {
        "manifest.json", *(f"overlay/{name}" for name in bundle["python_files"])
    }
    entries = archive.namelist()
    if len(entries) != len(expected_entries) or set(entries) != expected_entries:
        raise ValueError("Qwen runtime archive has an unexpected entry inventory")
    for name, record in bundle["python_files"].items():
        payload = archive.read(f"overlay/{name}")
        if hashlib.sha256(payload).hexdigest() != record["overlay"]:
            raise ValueError(f"Qwen runtime bundle payload failed verification: {name}")
    return bundle


def _assemble_qwen_runtime(
    archive: ZipFile, native: dict, source: Path, target: Path
) -> None:
    bundle = validate_qwen_bundle_archive(archive, native)
    assemble_tree(archive, bundle, source, target)
    metadata = [
        path for path in source.parent.glob("vllm-*.dist-info") if path.is_dir()
    ]
    if len(metadata) != 1:
        raise ValueError("Qwen stock installation must have exactly one vLLM dist-info")
    (target.parent / metadata[0].name).symlink_to(metadata[0], target_is_directory=True)
    for name, expected in native["python_files"].items():
        path = target / _package_path(name)
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Assembled Qwen vLLM source failed verification: {name}")


def assemble_tree(archive: ZipFile, manifest: dict, source: Path, target: Path) -> None:
    replacements = {}
    for name, record in manifest["python_files"].items():
        path = _package_path(name)
        if path.suffix != ".py":
            raise ValueError(f"Only Python sources may be overlaid: {name}")
        original = source / path
        expected = record["base"]
        matches = (
            not os.path.lexists(original)
            if expected is None
            else original.is_file() and file_sha256(original) == expected
        )
        if not matches:
            raise ValueError(f"Base vLLM source differs from the qualified image: {name}")
        payload = archive.read(f"overlay/{name}")
        if hashlib.sha256(payload).hexdigest() != record["overlay"]:
            raise ValueError(f"Runtime bundle source failed checksum verification: {name}")
        replacements[path] = payload

    # An ordinary Python package resolves through one directory. Preserve the
    # complete base package shape, including its compiled native extensions.
    shutil.copytree(
        source,
        target,
        copy_function=os.symlink,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for path, payload in replacements.items():
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            destination.unlink()
        with destination.open("xb") as stream:
            stream.write(payload)


def _run_vllm(args: list[str], overlay: Path) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(overlay), env.get("PYTHONPATH")))
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["KITEPOND_RUNTIME_DIR"] = str(overlay)
    with subprocess.Popen([sys.executable, "-P", "-c", CLI, "serve", *args], env=env) as child:
        def forward(signum: int, _frame) -> None:
            if child.poll() is None:
                child.send_signal(signum)

        signals = (signal.SIGINT, signal.SIGTERM)
        previous = {sig: signal.signal(sig, forward) for sig in signals}
        try:
            result = child.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return result if result >= 0 else 128 - result


def _without_enable(args: list[str]) -> list[str]:
    option_end = args.index("--") if "--" in args else len(args)
    return [arg for arg in args[:option_end] if arg != "--enable"] + args[option_end:]


def _serve_model(args: list[str]) -> str | None:
    native = _without_enable(args)
    option_end = native.index("--") if "--" in native else len(native)
    if native and not native[0].startswith("-") and not any(
        arg == "--model" or arg.startswith("--model=") for arg in native[:option_end]
    ):
        # vLLM gives the leading positional model precedence over YAML.
        return native[0]
    if not native:
        return None

    from kitepond.vllm_cli import parse_serve_model

    return parse_serve_model(native)


def _serve_checkpoint_kind(args: list[str]) -> CheckpointKind | None:
    selected = _serve_model(args)
    if not selected:
        return None
    model = Path(selected).expanduser()
    if not model.is_dir():
        return None
    return inspect_checkpoint(model).kind


def serve(args: list[str]) -> int:
    try:
        kind = _serve_checkpoint_kind(args)
        if kind == CheckpointKind.QWEN4_35B_NVFP4:
            from kitepond.models.qwen435b.runtime import assemble_qwen4_runtime

            with TemporaryDirectory(prefix="kitepond-qwen4-vllm-") as tmp:
                overlay = Path(tmp)
                assemble_qwen4_runtime(overlay)
                return _run_vllm(args, overlay)
        if kind == CheckpointKind.QWEN38_FLASH_FP8:
            package, native = _read_qwen_native()
            with ZipFile(QWEN_BUNDLE) as archive, TemporaryDirectory(
                prefix="kitepond-qwen-vllm-"
            ) as tmp:
                overlay = Path(tmp)
                _assemble_qwen_runtime(archive, native, package, overlay / "vllm")
                print("KITEPOND_QWEN_RUNTIME " + json.dumps({
                    "stock_commit": native["stock_commit"],
                    "overlay_commit": native["overlay_commit"],
                    "overlay_path": str(overlay),
                }, sort_keys=True), flush=True)
                return _run_vllm(args, overlay)
        with ZipFile(BUNDLE) as archive, TemporaryDirectory(prefix="kitepond-vllm-") as tmp:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest.get("schema") != 1:
                raise ValueError("Unsupported version of the runtime bundle")
            package = verify_base(manifest)
            overlay = Path(tmp)
            assemble_tree(archive, manifest, package, overlay / "vllm")
            return _run_vllm(args, overlay)
    except (OSError, ValueError, KeyError, BadZipFile, ImportError) as exc:
        print(f"Kitepond runtime preflight failed: {exc}", file=sys.stderr)
        return 2
