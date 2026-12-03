#!/usr/bin/env python3
"""Capture the exact native ABI manifest for a Qwen candidate installation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from pathlib import Path

from kitepond.runtime import (
    QWEN_STOCK_COMMIT,
    QWEN_STOCK_DISTRIBUTIONS,
    QWEN_STOCK_IMAGE,
    require_qwen_overlay_commit,
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(overlay_commit: str, output: Path, source_manifest: Path | None = None) -> dict:
    require_qwen_overlay_commit(overlay_commit)
    distributions = {
        name: importlib.metadata.version(name)
        for name in QWEN_STOCK_DISTRIBUTIONS
    }
    if distributions != QWEN_STOCK_DISTRIBUTIONS:
        raise ValueError(f"Unexpected Qwen stock distributions: {distributions}")
    distribution = importlib.metadata.distribution("vllm")
    stock = Path(distribution.locate_file("")).resolve(strict=True)
    python_files = {}
    if source_manifest is not None:
        sources = json.loads(source_manifest.read_bytes())
        if (
            not isinstance(sources, dict)
            or sources.get("schema") != 1
            or sources.get("base_image") != QWEN_STOCK_IMAGE
            or sources.get("stock_revision") != QWEN_STOCK_COMMIT
            or sources.get("target_revision") != overlay_commit
        ):
            raise ValueError("The Qwen bundle has inconsistent stock/overlay identities")
        files = sources.get("python_files")
        if not isinstance(files, dict) or not files:
            raise ValueError("The Qwen Python source inventory must not be empty")
        for name, record in sorted(files.items()):
            path = Path(name)
            if (
                path.is_absolute()
                or path.parts[0] != "vllm"
                or ".." in path.parts
                or path.suffix != ".py"
                or not isinstance(record, dict)
            ):
                raise ValueError(f"Invalid Qwen Python source path: {name}")
            base, overlay = record.get("base"), record.get("overlay")
            if (
                (base is not None and re.fullmatch(r"[0-9a-f]{64}", base) is None)
                or not isinstance(overlay, str)
                or re.fullmatch(r"[0-9a-f]{64}", overlay) is None
            ):
                raise ValueError(f"Invalid Qwen Python source hash: {name}")
            installed = stock / path
            if base is None:
                if installed.exists():
                    raise ValueError(f"Stock Python source unexpectedly exists: {name}")
            elif not installed.is_file() or sha256(installed) != base:
                raise ValueError(f"Installed Python source differs from the stock base: {name}")
            python_files[name] = overlay
    native = {
        path.relative_to(stock).as_posix(): sha256(path)
        for path in sorted((stock / "vllm").rglob("*.so"))
    }
    if not native:
        raise ValueError("The candidate vLLM native extension inventory is empty")
    if source_manifest is not None and (
        sources.get("native") != native
        or sources.get("distributions") != distributions
    ):
        raise ValueError("The Qwen bundle and stock native ABI inventories disagree")
    manifest = {
        "schema": 2,
        "base_image": QWEN_STOCK_IMAGE,
        "stock_commit": QWEN_STOCK_COMMIT,
        "overlay_commit": overlay_commit,
        "python": list(sys.version_info[:2]),
        "system": platform.system(),
        "machine": platform.machine(),
        "distributions": distributions,
        "python_files": python_files,
        "native": native,
    }
    if not python_files:
        raise ValueError("The Qwen Python source inventory must not be empty")
    with output.open("xb") as stream:
        stream.write((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay-commit", required=True)
    parser.add_argument("--python-source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = capture(args.overlay_commit, args.output, args.python_source_manifest)
    print(json.dumps({
        "status": "QWEN_NATIVE_MANIFEST_CAPTURED",
        "base_image": manifest["base_image"],
        "stock_commit": manifest["stock_commit"],
        "overlay_commit": manifest["overlay_commit"],
        "distributions": manifest["distributions"],
        "python_files": len(manifest["python_files"]),
        "native_files": len(manifest["native"]),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
