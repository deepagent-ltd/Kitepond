# SPDX-License-Identifier: Apache-2.0
"""Build isolated vLLM 0.35 source trees from the framework and model patches."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

VLLM_VERSION = "0.35.0rc1.dev335+g4f086f584"

# Wheels install compat/ inside kitepond. Source checkouts keep it beside src/.
_PACKAGE = Path(__file__).resolve().parents[2]
_COMPAT = _PACKAGE / "compat"
if _PACKAGE.parent.name == "src" and not _COMPAT.is_dir():
    _COMPAT = _PACKAGE.parents[1] / "compat"
COMPAT_DIR = _COMPAT / "vllm/v035"


@dataclass(frozen=True)
class SourcePatch:
    path: Path
    # File hashes immediately before and after this layer.
    sources: dict[str, tuple[str, str]]


FRAMEWORK = SourcePatch(
    COMPAT_DIR / "framework/runtime.patch",
    {
        "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py": (
            "c2dde762cc540570258f8504a33c7c75426d6e74e3f772263b2a6b2b4aaae5e5",
            "e8049aadda071235d7623e550feb7f600caed264d1121e389f0718ba23f70773",
        ),
        "vllm/model_executor/layers/linear.py": (
            "086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
            "14d1f58b98d350528fd4b679a78bdb11be7a17fc958dcf070a6a6be4e15dd8a5",
        ),
        "vllm/v1/core/kv_cache_coordinator.py": (
            "6e82b81fda262db8ecb6dad86cd7beec2410349ffaaec296020e211145c902f1",
            "dfde46a4660dfe3e5ea1bd658f05ebd9937042aa8fc3e2399926af30117adcb9",
        ),
        "vllm/v1/hisparse/coordinator.py": (
            "042a6087337fbe960a4ff2fd4cde199608505d4461a20e27c027a35d062d3575",
            "cb98d33576c9e9c6b7d9df713f00c3eb199ccd3fb41e9b4955cc2039f00a1b27",
        ),
        "vllm/v1/hisparse/layout.py": (
            "a3cf287fc58b13ccfd53121d690785dac174ecd5b1d2cdc77ccb4dc7fa2a60a7",
            "fae09342d94fbb3f8390e8b925314d6275e0f10c7921d2f6a5f1940699b5fdf0",
        ),
        "vllm/v1/hisparse/runtime.py": (
            "f76faf95413f49894d255e7aad7168c59fca1967818b3e7e218486d25ae70239",
            "8f10882a85c69b522597912b89370b25c61a61bd0dbce8d8edeb0156af2425b5",
        ),
    },
)


def _vllm_root() -> Path:
    installed = distribution("vllm")
    if installed.version != VLLM_VERSION:
        raise ValueError(f"Kitepond requires vLLM {VLLM_VERSION}; found {installed.version}")
    return Path(installed.locate_file("vllm")).parent


def _verify_sources(root: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"vLLM source mismatch: {name}")


def runtime_patches(model: SourcePatch | None = None) -> tuple[SourcePatch, ...]:
    """Resolve the ordered patches and check any shared file boundaries."""
    if model is None:
        return (FRAMEWORK,)
    for name in FRAMEWORK.sources.keys() & model.sources.keys():
        if FRAMEWORK.sources[name][1] != model.sources[name][0]:
            raise ValueError(f"Incompatible vLLM patch inputs: {name}")
    return FRAMEWORK, model


def verify_runtime(model: SourcePatch | None = None) -> None:
    expected = {
        name: after
        for layer in runtime_patches(model)
        for name, (_, after) in layer.sources.items()
    }
    _verify_sources(_vllm_root(), expected)


def assemble_runtime(overlay: Path, model: SourcePatch | None = None) -> None:
    root = _vllm_root()
    metadata = root / f"vllm-{VLLM_VERSION}.dist-info"
    if not metadata.is_dir():
        raise ValueError("Kitepond requires vLLM distribution metadata beside the sources")

    # Only patch regular copies. A model may extend a file from the framework
    # layer, so verify its input against the intermediate tree, not the wheel.
    staged = overlay / "patch-input"
    expected = {}
    for layer in runtime_patches(model):
        for name, (before, _) in layer.sources.items():
            if name in expected:
                continue
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, destination)
            expected[name] = before
        _verify_sources(staged, expected)
        result = subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            cwd=staged, input=layer.path.read_bytes(), capture_output=True, check=False,
        )
        if result.returncode:
            detail = (result.stdout + result.stderr).decode(errors="replace").strip()
            raise ValueError(f"Cannot apply {layer.path.name}: {detail}")
        expected.update({name: after for name, (_, after) in layer.sources.items()})
        _verify_sources(staged, expected)

    shutil.copytree(
        root / "vllm", overlay / "vllm", copy_function=os.symlink,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (overlay / metadata.name).symlink_to(metadata, target_is_directory=True)
    for name in expected:
        (staged / name).replace(overlay / name)
