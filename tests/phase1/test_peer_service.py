# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the optional Linux peer transport with CPU-only schedulers."""

import multiprocessing
import sys

import pytest

from kitepond.core.peer_prefix import NativePin, PeerPrefixDirectory
from kitepond.core.peer_service import PeerGrant, PeerService, PeerTicket, worker_read

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux peer transport")


def _read_until_released(directory, transfer_id, pipe):
    with pipe, worker_read(directory, transfer_id) as binding:
        pipe.send_bytes(binding)
        assert pipe.poll(15)
        pipe.recv_bytes()


def test_disconnect_and_reset_keep_a_source_pinned_until_all_workers_drain(tmp_path):
    releases = []

    def pin(handle, start, end):
        return NativePin(handle[start:end], lambda: releases.append(handle))

    owner = PeerPrefixDirectory(23, pin, max_tokens=128)
    (offer,) = owner.publish(range(13), {11: b"hello world"}, namespace_sha256="a" * 64)

    def grant(request):
        read = owner.acquire(
            offer, reader_rank=2, request_id=request.decode(), local_tokens=6
        )
        return PeerGrant.from_read(
            owner, read, lambda suffix: read.transfer_id.encode() + b":" + suffix
        )

    service = PeerService(tmp_path, owner.rank, grant)
    ticket = PeerTicket(tmp_path, owner.rank, b"request")
    assert ticket.poll() is None
    assert service.poll() == 1
    payload = ticket.poll()
    key, suffix = payload.split(b":")
    assert suffix == b"world"
    ctx = multiprocessing.get_context("spawn")
    pipe, child = ctx.Pipe()
    process = ctx.Process(
        target=_read_until_released, args=(tmp_path, key.decode(), child)
    )
    process.start()
    child.close()
    try:
        assert pipe.poll(15)
        assert pipe.recv_bytes() == payload
        with worker_read(tmp_path, key.decode()) as other:
            assert other == payload
            ticket.close()
            assert not owner.reset()
            assert service.poll() == 1
            assert not service.close()
        assert not service.close()
        assert not releases
        pipe.send_bytes(b"drained")
        process.join(15)
        assert process.exitcode == 0
        assert service.close()
        assert owner.reset()
        assert releases == [b"hello world"]
        with pytest.raises(FileNotFoundError), worker_read(tmp_path, key.decode()):
            pytest.fail("A retired binding cannot be reissued")
    finally:
        pipe.close()
        ticket.close()
        if process.is_alive():
            process.terminate()
            process.join(5)
        service.close()


def test_failed_binding_encoder_returns_its_source_to_the_owner():
    releases = []

    def pin(handle, start, end):
        return NativePin(handle, lambda: releases.append(handle))

    def encode(source):
        raise ValueError("unsupported layout")

    owner = PeerPrefixDirectory(0, pin, max_tokens=12)
    (offer,) = owner.publish(range(9), {7: "page"}, namespace_sha256="f" * 64)
    read = owner.acquire(offer, reader_rank=1, request_id="rq", local_tokens=1)
    with pytest.raises(ValueError, match="unsupported layout"):
        PeerGrant.from_read(owner, read, encode)
    assert releases == ["page"]
    assert owner.reset()


def test_miss_and_paused_admission_do_not_retain_tickets(tmp_path):
    seen = []
    service = PeerService(tmp_path, 1, seen.append)
    for accept in (True, False):
        ticket = PeerTicket(tmp_path, 1, b"lookup")
        assert service.poll(accept=accept) == 0
        assert ticket.poll() == b""
    assert seen == [b"lookup"]
    assert service.close()


def test_unsent_grant_is_retired_and_next_request_can_use_the_slot(tmp_path):
    released = []

    def grant(message):
        return PeerGrant("1" * 32, message, lambda: released.append(message))

    service = PeerService(tmp_path, 1, grant, limit=1)
    abandoned = PeerTicket(tmp_path, 1, b"cancelled")
    abandoned.close()
    assert service.poll() == 0
    assert released == [b"cancelled"]

    live = PeerTicket(tmp_path, 1, b"-")
    assert service.poll() == 1
    assert live.poll() == b"-"
    live.close()
    assert service.poll() == 0
    assert released == [b"cancelled", b"-"]
    assert service.close()
