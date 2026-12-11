# SPDX-License-Identifier: Apache-2.0
"""Install the TP1 HiSparse change into an isolated vLLM 0.35 source view."""

from hashlib import sha256
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil
import subprocess

VLLM_VERSION = "0.35.0rc1.dev335+g4f086f584"
PATCH_FILE = Path(__file__).with_name("vllm-v035-hisparse-nvfp4.patch")
SOURCES = {
    "vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py": (
        "6c05aaafb23107c62b4ba10bc5599d6737d19691fd9a4f42474177da6a84ad5e",
        "2e6ea96956506ea4f5d33fec70b6101cb27049dc298f8203890622c4913677a1",
    ),
    "vllm/models/qwen4_exp/nvidia/qsa.py": (
        "bba8ebb4f038ef6f2db7b2e88475587c898135726c242265b9f2bde86d195d69",
        "85d97ddc70bc1937737b5f10080afbc4a32bb11164d2edcf2fc47506f4a1eaa7",
    ),
    "vllm/models/qwen4_exp/nvidia/qsa_hisparse.py": (
        "ee06f50b7b044d08b0fac2ab36c65e9e4fde1f1b125683f9c63fe88be361517b",
        "bf94c18fc8c0c8366c0fb1a94713431265b5f8cdf0256d2df746bf0238596f8b",
    ),
    "vllm/v1/hisparse/layout.py": (
        "a3cf287fc58b13ccfd53121d690785dac174ecd5b1d2cdc77ccb4dc7fa2a60a7",
        "105c2fd4a75e9b8642c889112ecd3358a061ab5264165a76ed0bf6195036d628",
    ),
    "vllm/v1/hisparse/runtime.py": (
        "f76faf95413f49894d255e7aad7168c59fca1967818b3e7e218486d25ae70239",
        "0c0d424f3058555f9e568ffea9b47dd7a825185114e3e5515c8026d7b738a097",
    ),
}


def _vllm_root() -> Path:
    installed = distribution("vllm")
    if installed.version != VLLM_VERSION:
        raise ValueError(f"Qwen4 TP1 requires vLLM {VLLM_VERSION}; found {installed.version}")
    return Path(installed.locate_file("vllm")).parent


def _verify_sources(root: Path, *, patched: bool) -> None:
    for name, (base_hash, patched_hash) in SOURCES.items():
        expected = patched_hash if patched else base_hash
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            mode = "patched" if patched else "base"
            raise ValueError(f"Qwen4 TP1 {mode} source mismatch: {name}")


def verify_qwen4_runtime() -> None:
    _verify_sources(_vllm_root(), patched=True)


def assemble_qwen4_runtime(overlay: Path) -> None:
    root = _vllm_root()
    _verify_sources(root, patched=False)
    metadata = root / f"vllm-{VLLM_VERSION}.dist-info"
    if not metadata.is_dir():
        raise ValueError("Qwen4 TP1 requires vLLM distribution metadata beside the sources")
    # Patch regular copies first so the source view cannot modify the base tree.
    staged = overlay / "patch-input"
    for name in SOURCES:
        destination = staged / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
    result = subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        cwd=staged, input=PATCH_FILE.read_bytes(), capture_output=True, check=False,
    )
    if result.returncode:
        detail = (result.stdout + result.stderr).decode(errors="replace").strip()
        raise ValueError(f"Cannot apply Qwen4 TP1 HiSparse patch: {detail}")
    _verify_sources(staged, patched=True)
    shutil.copytree(
        root / "vllm", overlay / "vllm", copy_function=os.symlink,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (overlay / metadata.name).symlink_to(metadata, target_is_directory=True)
    for name in SOURCES:
        (staged / name).replace(overlay / name)
