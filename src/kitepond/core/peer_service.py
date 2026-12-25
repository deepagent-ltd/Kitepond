# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional node-local scheduler RPC and read fences for Linux DP peers.

All native callbacks run on the polling scheduler, including on an idle rank.
Only opaque bindings travel over the local socket. A worker holds a shared
file lock through its last source read, even if the reader disconnects.
The owner polls for retirement without blocking the scheduling thread.
"""

from __future__ import annotations

import fcntl
import os
import re
import socket
import stat
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from kitepond.core.peer_prefix import PeerPrefixDirectory, PeerRead

_PACKET = 64 * 1024


def _name(directory: Path, rank: int) -> Path:
    m = directory.lstat()
    if (
        type(rank) is not int
        or rank < 0
        or not stat.S_ISDIR(m.st_mode)
        or m.st_uid != os.geteuid()
        or m.st_mode & 0o077
    ):
        raise ValueError("Expected a private job directory and a DP rank")
    return directory / f"prefix-{rank}.sock"


def _lease(directory: Path, transfer_id: str) -> Path:
    if type(transfer_id) is not str or not re.fullmatch("[0-9a-f]{32}", transfer_id):
        raise ValueError("Invalid peer transfer")
    return directory / f"read-{transfer_id}"


@contextmanager
def worker_read(directory: Path, transfer_id: str) -> Iterator[bytes]:
    """Hold until all local CPU and device reads of this grant have drained."""
    with _lease(directory, transfer_id).open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        # A revoke may have won between open and flock.
        if not os.fstat(f.fileno()).st_nlink:
            raise LookupError("Peer read has been retired")
        data = f.read(_PACKET + 1)
        if not 0 < len(data) <= _PACKET:
            raise ValueError("Invalid peer binding")
        yield data


class PeerTicket:
    """A single nonblocking request. Close unused tickets and drained reads."""

    def __init__(self, directory: Path, rank: int, message: bytes):
        if type(message) is not bytes or not 0 < len(message) <= _PACKET:
            raise ValueError("Invalid peer request")
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self._sock.setblocking(False)
            self._sock.connect(str(_name(directory, rank)))
            if self._sock.send(message) != len(message):
                raise OSError("Short peer request")
        except BaseException:
            self.close()
            raise

    def poll(self) -> bytes | None:
        """Return None while outstanding, b'' on a miss, else one grant."""
        try:
            packet = self._sock.recv(_PACKET + 1)
        except BlockingIOError:
            return None
        except OSError:
            packet = b""
        if not packet or len(packet) > _PACKET:
            self.close()
            return b""
        return packet

    def close(self) -> None:
        self._sock.close()


@dataclass(frozen=True)
class PeerGrant:
    """Opaque worker binding and a callback to retire the owner's pin."""

    transfer_id: str
    payload: bytes
    release: Callable[[], None]

    @classmethod
    def from_read(
        cls,
        owner: PeerPrefixDirectory,
        read: PeerRead,
        encode: Callable[[object], bytes],
    ) -> PeerGrant:
        """Hand a fresh read to the service or retire it if encoding fails.

        Encode only a worker binding including the transfer ID. The service
        calls release after revoking that binding and draining worker locks.
        """
        drained = False

        def release() -> None:
            nonlocal drained
            drained = True
            owner.retire(read)

        source = owner.dispatch(read, drained=lambda: drained)
        try:
            return cls(read.transfer_id, encode(source), release)
        except BaseException:
            release()
            raise


@dataclass
class _Connection:
    sock: socket.socket
    started: float
    grant: PeerGrant | None = None
    path: Path | None = None

    def withdraw(self) -> bool:
        self.sock.close()
        if self.path is not None:
            with self.path.open("rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                self.path.unlink()
            self.path = None
        if self.grant is not None:
            grant, self.grant = self.grant, None
            grant.release()
        return True


class PeerService:
    """Run a bounded number of requests on the owner scheduler.

    Use a private directory per job incarnation. The handler pins the
    source and returns a unique grant or None for a miss. Workers must hold
    worker_read through their last access to any data named by a grant.
    """

    def __init__(
        self,
        directory: Path,
        rank: int,
        handler: Callable[[bytes], PeerGrant | None],
        *,
        limit: int = 64,
    ):
        if not callable(handler) or type(limit) is not int or not 0 < limit <= 1024:
            raise ValueError("Invalid peer handler or service bound")
        self._thread = threading.get_ident()
        self._directory = directory
        self._handler = handler
        self._limit = limit
        self._path = _name(directory, rank)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._pending: dict[socket.socket, _Connection] = {}
        try:
            self._listener.setblocking(False)
            self._listener.bind(str(self._path))
            self._listener.listen(limit)
        except BaseException:
            self._listener.close()
            raise

    def _check(self) -> None:
        if self._thread != threading.get_ident():
            raise RuntimeError("Only the owner scheduler may poll this service")

    def _advance(self, entry: _Connection, accept: bool) -> bool:
        """Keep a live ticket, discard a miss or a closed reader."""
        if entry.sock.fileno() < 0:
            return False
        try:
            msg = entry.sock.recv(_PACKET + 1)
        except BlockingIOError:
            # A grant has no timer. A long-running copy must keep its pins.
            return entry.grant is not None or time.monotonic() - entry.started < 2
        except OSError:
            return False
        if entry.grant is not None or not accept or not 0 < len(msg) <= _PACKET:
            return False
        grant = self._handler(msg)
        if grant is None:
            return False  # EOF is a miss, so every nonempty payload is valid.
        entry.grant = grant
        if type(grant.payload) is not bytes or not 0 < len(grant.payload) <= _PACKET:
            return False
        path = _lease(self._directory, grant.transfer_id)
        with path.open("xb") as f:
            entry.path = path
            f.write(grant.payload)
        try:
            return entry.sock.send(grant.payload) == len(grant.payload)
        except OSError:
            return False

    def poll(self, *, accept: bool = True) -> int:
        self._check()
        while self._listener.fileno() >= 0 and len(self._pending) < self._limit:
            try:
                client, _ = self._listener.accept()
            except BlockingIOError:
                break
            client.setblocking(False)
            self._pending[client] = _Connection(client, time.monotonic())
        for client, entry in tuple(self._pending.items()):
            keep = False
            try:
                keep = self._advance(entry, accept)
            finally:
                if not keep and entry.withdraw():
                    del self._pending[client]
        return len(self._pending)

    def close(self) -> bool:
        """Stop admissions. Call again until all worker locks have drained."""
        self._check()
        if self._listener.fileno() >= 0:
            self._listener.close()
            self._path.unlink()
        for client, entry in tuple(self._pending.items()):
            if entry.withdraw():
                del self._pending[client]
        return not self._pending
