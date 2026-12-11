#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Normalize archive permissions across build hosts.
umask 022

if [[ $# != 2 ]]; then
    printf 'Usage: %s VLLM_GIT_REPOSITORY OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
include_wip=${KITEPOND_INCLUDE_WIP:-0}
if [[ $include_wip != 0 && $include_wip != 1 ]]; then
    printf 'KITEPOND_INCLUDE_WIP must be 0 or 1\n' >&2
    exit 2
fi
qwen_bundle=${QWEN_BUNDLE:-}
qwen_native=${QWEN_NATIVE_MANIFEST:-}
if [[ ( -n $qwen_bundle && -z $qwen_native ) || ( -z $qwen_bundle && -n $qwen_native ) ]]; then
    printf 'QWEN_BUNDLE and QWEN_NATIVE_MANIFEST must be provided together\n' >&2
    exit 2
fi
with_qwen=0
if [[ -n $qwen_bundle ]]; then
    with_qwen=1
    if [[ ! -f $qwen_bundle || ! -f $qwen_native ]]; then
        printf 'QWEN_BUNDLE and QWEN_NATIVE_MANIFEST must name existing files\n' >&2
        exit 2
    fi
fi

scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
mkdir "$scratch/source" "$scratch/sdist"

export SOURCE_DATE_EPOCH
SOURCE_DATE_EPOCH=$(git -C "$root" show -s --format=%ct HEAD)
export LC_ALL=C.UTF-8
git -C "$root" archive HEAD | tar -x -C "$scratch/source"
if [[ $include_wip == 1 ]]; then
    if ! git -C "$root" diff --quiet HEAD --; then
        git -C "$root" diff --binary HEAD > "$scratch/tracked-wip.patch"
        (cd "$scratch/source" && git apply "$scratch/tracked-wip.patch")
    fi
    if [[ -f $root/tools/seal_qwen_runtime.py ]]; then
        cp "$root/tools/seal_qwen_runtime.py" "$scratch/source/tools/seal_qwen_runtime.py"
    fi
fi
release=$(python - "$scratch/source" "$with_qwen" <<'PY'
import sys
import tomllib
from pathlib import Path

source = Path(sys.argv[1])
with_qwen = sys.argv[2] == "1"
metadata = tomllib.loads((source / "pyproject.toml").read_text())
project = metadata["project"]
package_data = metadata.get("tool", {}).get("setuptools", {}).get("package-data", {})
runtime_files = set(package_data.get("kitepond", ()))
qwen_files = {"qwen-runtime.zip", "qwen-runtime.json"}
declares_qwen = (
    project["version"] == "0.2.1"
    or bool(qwen_files & runtime_files)
    or (source / "compat/vllm-v034/qwen-native-runtime.json").is_file()
)
if declares_qwen and not with_qwen:
    raise SystemExit("Qwen releases require QWEN_BUNDLE and QWEN_NATIVE_MANIFEST.")
if with_qwen and not qwen_files <= runtime_files:
    raise SystemExit("Qwen releases must declare both runtime resources in pyproject.toml.")
print(f"{project['name']}-{project['version']}")
PY
)
if [[ $with_qwen == 1 ]]; then
    cp "$qwen_bundle" "$scratch/source/src/kitepond/qwen-runtime.zip"
    cp "$qwen_native" "$scratch/source/src/kitepond/qwen-runtime.json"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$scratch/source/src${PYTHONPATH:+:$PYTHONPATH}" python - "$qwen_native" "$qwen_bundle" <<'PY'
import json
import sys
from zipfile import ZipFile

from kitepond.runtime import _validate_qwen_manifest, validate_qwen_bundle_archive

with open(sys.argv[1], encoding="utf-8") as stream:
    native = json.load(stream)
_validate_qwen_manifest(native)
with ZipFile(sys.argv[2]) as archive:
    validate_qwen_bundle_archive(archive, native)
print(f"Validated Qwen stock/overlay payload: {native['overlay_commit']}")
PY
fi

upstream=$(cd "$1" && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)

cd "$scratch/source"
patches=(compat/vllm-v034/*.patch)
last_patch=$((${#patches[@]} - 1))
target=$(sed -n '1s/^From \([0-9a-f]\{40\}\) .*/\1/p' "${patches[$last_patch]}")
if [[ -z $target ]]; then
    # An unformatted compatibility patch has no upstream commit header.
    # Pin the Git revision of the exact selected patch set instead.
    target=$(git -C "$root" rev-parse HEAD)
fi

if install -D -m 0644 /dev/null "$scratch/install-probe/file" 2>/dev/null; then
    bash tools/stage_v034_runtime.sh "$upstream" "$scratch/runtime-sources"
else
    staging="$scratch/v034-stock"
    mkdir "$staging" "$scratch/runtime-sources"
    git -C "$upstream" archive 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca vllm | tar -x -C "$staging"
    for patch in "$scratch/source"/compat/vllm-v034/*.patch; do
        git -C "$staging" apply --include='vllm/**' "$patch"
        git -C "$staging" apply --numstat --include='vllm/**' "$patch" | cut -f3
    done | sort -u | while IFS= read -r path; do
        [[ $path == vllm/*.py ]]
        mkdir -p "$scratch/runtime-sources/$(dirname "$path")"
        cp "$staging/$path" "$scratch/runtime-sources/$path"
        chmod 0644 "$scratch/runtime-sources/$path"
    done
fi
python tools/seal_v034_runtime.py \
    --stock-manifest compat/vllm-v034/stock-runtime.json \
    --sources "$scratch/runtime-sources" --output src/kitepond/v034-runtime.zip \
    --target "$target"

python -c 'import sys; from setuptools.build_meta import build_sdist; build_sdist(sys.argv[1])' "$scratch"
tar -xzf "$scratch/$release.tar.gz" -C "$scratch/sdist"

# Normalize the setuptools archive, including generated metadata timestamps.
if tar --sort=name --version >/dev/null 2>&1; then
    tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
        -C "$scratch/sdist" -cf - "$release" | gzip -n > "$output/$release.tar.gz"
else
    python - "$SOURCE_DATE_EPOCH" "$scratch/sdist" "$release" <<'PY' | gzip -n > "$output/$release.tar.gz"
import sys
import tarfile
from pathlib import Path

epoch, root, release = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.GNU_FORMAT) as archive:
    for path in sorted(root.rglob("*")):
        info = archive.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = epoch
        if info.isfile():
            with path.open("rb") as stream:
                archive.addfile(info, stream)
        else:
            archive.addfile(info)
PY
fi
cd "$scratch/sdist/$release"
python -c 'import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])' "$output"

cd "$output"
python - "$release-py3-none-any.whl" "$with_qwen" <<'PY'
import sys
from zipfile import ZipFile

with_qwen = sys.argv[2] == "1"
with ZipFile(sys.argv[1]) as wheel:
    if not wheel.read("kitepond/v034-runtime.zip"):
        raise ValueError("The wheel must include the sealed vLLM runtime")
    if not wheel.read("kitepond/models/qwen435b/vllm-v035-hisparse-nvfp4.patch"):
        raise ValueError("The wheel must include the Qwen4 vLLM patch")
    if with_qwen:
        for name in ("kitepond/qwen-runtime.zip", "kitepond/qwen-runtime.json"):
            if not wheel.read(name):
                raise ValueError(f"The wheel must include {name}")
        runtime = wheel.read("kitepond/runtime.py")
        if b"QWEN_BUNDLE" not in runtime or b"_assemble_qwen_runtime" not in runtime:
            raise ValueError("Qwen artifacts require the independent runtime assembly implementation")
PY
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$release-py3-none-any.whl" "$release.tar.gz" > SHA256SUMS
else
    shasum -a 256 -- "$release-py3-none-any.whl" "$release.tar.gz" > SHA256SUMS
fi
