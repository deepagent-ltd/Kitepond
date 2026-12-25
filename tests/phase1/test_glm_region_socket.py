# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mmap
import subprocess
import sys
from pathlib import Path

import pytest

import kitepond
from kitepond.models.glm5next.region_socket import RegionPublisher
from kitepond.models.glm5next.shared_region import NativeHiSparseMemfdRegion


def _run_child(owner, script, *args, after_send=None):
    package = Path(kitepond.__file__).parents[1]
    cmd = [sys.executable, "-I", "-S", "-B", "-c", script, str(package), *args]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as child:
        try:
            served = owner.serve_one(accept_timeout=10)
            if after_send is not None:
                after_send()
            child.communicate(timeout=10)
            assert child.returncode == 0
            return served
        finally:
            if child.poll() is None:
                child.kill()


PEER = """
import fcntl
import os
import pathlib
import sys
sys.path.insert(0, sys.argv[1])
from kitepond.models.glm5next.region_socket import join_region
region = join_region(
    pathlib.Path(sys.argv[2]), authority_engine_id="P", authority_boot_id="boot",
    source_rank=12, layout_sha256="c" * 64, peer=True,
)
try:
    sys.stdin.read()  # Owner updated its existing buffer after sending the FD.
    assert os.fstat(region.fd).st_ino == int(sys.argv[3])
    assert fcntl.fcntl(region.fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
    assert memoryview(region.mapping).readonly
    assert region.mapping[:4] == b"late"
    try:
        region.tensor()
    except ValueError:
        pass
    else:
        raise AssertionError("read-only peer exposed a writable tensor")
finally:
    region.close()
"""


def test_peer_shares_live_pages_read_only_without_changing_dcp(tmp_path):
    directory = tmp_path / "dp"
    directory.mkdir(mode=0o700)
    args = {
        "authority_engine_id": "P",
        "authority_boot_id": "boot",
        "source_rank": 12,
        "layout_sha256": "c" * 64,
    }
    with pytest.raises(ValueError):
        NativeHiSparseMemfdRegion.create(mmap.PAGESIZE, **args)
    region = NativeHiSparseMemfdRegion.create(mmap.PAGESIZE, peer=True, **args)
    server = RegionPublisher(directory, region)
    try:
        assert _run_child(
            server,
            PEER,
            str(directory),
            str(region.descriptor.inode),
            after_send=lambda: region.mapping.write(b"late"),
        )
    finally:
        server.close()
        region.close()


CHILD = """
import pathlib
import sys
sys.path.insert(0, sys.argv[1])
from kitepond.models.glm5next.region_socket import join_region
try:
    region = join_region(
        pathlib.Path(sys.argv[2]), authority_engine_id="D",
        authority_boot_id=sys.argv[3],
        source_rank=2, layout_sha256="b" * 64,
    )
except ValueError:
    assert sys.argv[3] == "wrong"
else:
    try:
        assert sys.argv[3] == "same" and region.mapping[:4] == b"same"
        region.mapping[4:9] = b"pages"
    finally:
        region.close()
"""


def test_child_process_attaches_exact_d_generation_without_inheriting_fds(tmp_path):
    directory = tmp_path / "socket"
    directory.mkdir(mode=0o700)
    region = NativeHiSparseMemfdRegion.create(
        mmap.PAGESIZE,
        authority_engine_id="D",
        authority_boot_id="same",
        source_rank=2,
        layout_sha256="b" * 64,
    )
    owner = RegionPublisher(directory, region)
    region.mapping[:4] = b"same"
    try:
        for boot in ("wrong", "same"):
            assert _run_child(owner, CHILD, str(directory), boot) is (boot == "same")
        assert region.mapping[:9] == b"samepages"
    finally:
        owner.close()
        region.close()
    assert not owner.path.exists()
