#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s OVERLAY_DIR\n' "$0" >&2
    exit 2
fi

python3 -m pip install --no-deps --require-hashes --target "$1" -r /dev/stdin <<'REQUIREMENTS'
vllm @ https://wheels.vllm.ai/4f086f584f278420bc675d92c0dbaf97b92f9173/vllm-0.35.0rc1.dev335%2Bg4f086f584-cp38-abi3-manylinux_2_28_x86_64.whl --hash=sha256:f2db06ed59af27c0998cdef323468e7981d2f3618fb89cd99fe1cc71e61f0cd8
REQUIREMENTS
