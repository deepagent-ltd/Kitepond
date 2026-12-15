#!/usr/bin/env python3
"""Seal an exact Qwen vLLM commit against the stock source manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from kitepond.runtime import (
    QWEN_OVERLAY_PYTHON_FILES,
    QWEN_STOCK_COMMIT,
    QWEN_STOCK_DISTRIBUTIONS,
    QWEN_STOCK_IMAGE,
    require_qwen_overlay_commit,
)

QWEN_COMPONENT_SOURCE_FILES = {
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py",
    "vllm/models/qwen4_exp/nvidia/model.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/hisparse/coordinator.py",
    "vllm/v1/worker/gpu/cudagraph_utils.py",
    "vllm/v1/worker/gpu/input_batch.py",
}
QWEN_COMPONENT_NEW_SOURCE_FILES = {"vllm/v1/hisparse/qwen_index_pool.py"}
COMPAT_DIR = Path(__file__).resolve().parents[1] / "compat/vllm/v034"
COMPONENT_PATCH_DIR = COMPAT_DIR / "models/qwen38flash"


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Git command failed for Qwen commit inventory: {detail}")
    return result


def _resolve_commit(root: Path, commit: str) -> None:
    resolved = _git(root, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if resolved.stdout.decode().strip() != commit:
        raise ValueError(f"Qwen revision is not the exact commit object: {commit}")


def _apply_component_patches(
    contents: dict[str, bytes], patches: tuple[Path, ...], added: set[str]
) -> None:
    """Apply Kitepond's Qwen component patches to an isolated source snapshot."""
    with TemporaryDirectory(prefix="kitepond-qwen-patch-") as temporary:
        root = Path(temporary)
        for name, payload in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        for patch in patches:
            _git(root, "apply", "--whitespace=error", str(patch))
        actual = {
            path.relative_to(root).as_posix() for path in root.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        expected = contents.keys() | added
        if actual != expected or any((root / name).is_symlink() for name in actual):
            raise ValueError("Qwen component patch changed the declared file inventory")
        for name in sorted(actual):
            contents[name] = (root / name).read_bytes()


def seal(
    vllm_root: Path, stock_manifest: Path, overlay_commit: str, output: Path,
    *, component_patches: tuple[Path, ...] = (),
) -> dict:
    require_qwen_overlay_commit(overlay_commit)
    _resolve_commit(vllm_root, overlay_commit)
    _resolve_commit(vllm_root, QWEN_STOCK_COMMIT)
    head = _git(vllm_root, "rev-parse", "--verify", "HEAD").stdout.decode().strip()
    if head != overlay_commit:
        raise ValueError("Qwen vLLM HEAD must equal the requested overlay commit")

    changed = set(_git(
        vllm_root,
        "diff",
        "--name-only",
        "--no-renames",
        QWEN_STOCK_COMMIT,
        overlay_commit,
        "--",
        "vllm/",
    ).stdout.decode().splitlines())
    non_python = sorted(name for name in changed if not name.endswith(".py"))
    if non_python:
        raise ValueError(
            "Qwen overlay commit may only change vLLM Python sources: "
            + ", ".join(non_python)
        )
    if changed != QWEN_OVERLAY_PYTHON_FILES:
        missing = sorted(QWEN_OVERLAY_PYTHON_FILES - changed)
        unexpected = sorted(changed - QWEN_OVERLAY_PYTHON_FILES)
        raise ValueError(
            f"Qwen overlay commit must change exactly the declared "
            f"{len(QWEN_OVERLAY_PYTHON_FILES)} Python files; "
            f"missing={missing}, unexpected={unexpected}"
        )

    component_patches = tuple(patch.resolve(strict=True) for patch in component_patches)
    added = set()
    if component_patches:
        numstat = _git(
            vllm_root, "apply", "--numstat", *(str(patch) for patch in component_patches)
        ).stdout.decode().splitlines()
        patch_targets = {line.split("\t", 2)[2] for line in numstat}
        allowed_components = QWEN_COMPONENT_SOURCE_FILES | QWEN_COMPONENT_NEW_SOURCE_FILES
        if not patch_targets or patch_targets - changed - allowed_components:
            raise ValueError("Qwen component patch changed the declared file inventory")
        added = patch_targets & QWEN_COMPONENT_NEW_SOURCE_FILES
        changed |= patch_targets

    stock = json.loads(stock_manifest.read_text(encoding="utf-8"))
    if not isinstance(stock, dict):
        raise ValueError("Invalid Qwen stock source manifest")
    stock_hashes = stock.get("python_sources")
    if (
        stock.get("schema") != 1
        or stock.get("stock_revision") != QWEN_STOCK_COMMIT
        or stock.get("distributions") != QWEN_STOCK_DISTRIBUTIONS
        or not isinstance(stock.get("native"), dict)
        or not stock["native"]
        or not isinstance(stock_hashes, dict)
        or not stock_hashes
        or any(name not in stock for name in ("python", "system", "machine"))
    ):
        raise ValueError("Invalid Qwen stock source manifest")
    for name, expected in stock_hashes.items():
        if (
            not isinstance(name, str)
            or not name.startswith("vllm/")
            or not name.endswith(".py")
            or not isinstance(expected, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected) is None
        ):
            raise ValueError(f"Invalid Qwen stock source inventory entry: {name}")

    payloads = {}
    contents = {}
    for name in sorted(changed):
        stock_object = _git(
            vllm_root, "ls-tree", "-z", QWEN_STOCK_COMMIT, "--", name
        ).stdout
        stock_payload = (
            _git(vllm_root, "show", f"{QWEN_STOCK_COMMIT}:{name}").stdout
            if stock_object
            else None
        )
        base = stock_hashes.get(name)
        if stock_payload is None:
            if base is not None:
                raise ValueError(f"Qwen stock manifest names an absent stock file: {name}")
        elif base is None or hashlib.sha256(stock_payload).hexdigest() != base:
            raise ValueError(f"Qwen stock manifest differs from the stock commit: {name}")
        if name in added:
            if stock_payload is not None or _git(
                vllm_root, "ls-tree", "-z", overlay_commit, "--", name
            ).stdout:
                raise ValueError(f"Qwen component source already exists in the base tree: {name}")
        else:
            contents[name] = _git(vllm_root, "show", f"{overlay_commit}:{name}").stdout
        payloads[name] = {"base": base}
    if component_patches:
        _apply_component_patches(contents, component_patches, added)
    for name, payload in contents.items():
        payloads[name]["overlay"] = hashlib.sha256(payload).hexdigest()
    if all(record["base"] == record["overlay"] for record in payloads.values()):
        raise ValueError("Qwen overlay must contain sources distinct from stock")
    manifest = {
        "schema": 1,
        "base_image": QWEN_STOCK_IMAGE,
        "stock_revision": QWEN_STOCK_COMMIT,
        "target_revision": overlay_commit,
        "python": stock["python"],
        "system": stock["system"],
        "machine": stock["machine"],
        "distributions": stock["distributions"],
        "native": stock["native"],
        "python_files": payloads,
    }
    with ZipFile(output, "x") as archive:
        archive.writestr(
            ZipInfo("manifest.json"), json.dumps(manifest, sort_keys=True), ZIP_DEFLATED
        )
        for name, payload in contents.items():
            archive.writestr(ZipInfo(f"overlay/{name}"), payload, ZIP_DEFLATED)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--stock-manifest", type=Path, required=True)
    parser.add_argument("--overlay-commit", required=True)
    parser.add_argument(
        "--component-patch", type=Path, action="append",
        help="Override the ordered Qwen model patches after the shared framework patch",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = seal(
        args.vllm_root, args.stock_manifest, args.overlay_commit, args.output,
        component_patches=(
            COMPAT_DIR / "framework/runtime.patch",
            *(args.component_patch or sorted(COMPONENT_PATCH_DIR.glob("*.patch"))),
        ),
    )
    print(json.dumps({
        "status": "QWEN_RUNTIME_SEALED",
        "base_image": manifest["base_image"],
        "stock_commit": manifest["stock_revision"],
        "overlay_commit": manifest["target_revision"],
        "python_files": len(manifest["python_files"]),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
