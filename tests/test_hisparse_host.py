# SPDX-License-Identifier: Apache-2.0
import ctypes
import json
import mmap
import multiprocessing
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from kitepond.hisparse_host import POLICY_ENV, acquire, acquire_peer_backing


@dataclass(frozen=True)
class _Lease:
    buffer: object
    release: object


def _modules():
    runtime = ModuleType("vllm.v1.hisparse.runtime")
    runtime.HiSparseHostMemoryLease = _Lease
    torch = ModuleType("torch")
    torch.int8 = "int8"
    torch.frombuffer = lambda region, *, dtype: memoryview(region).cast("b")
    return {runtime.__name__: runtime, torch.__name__: torch}


def _attempt_acquire(queue, policy, dp_rank):
    with (
        patch.dict(os.environ, {POLICY_ENV: policy}),
        patch.dict("sys.modules", _modules()),
    ):
        try:
            lease = acquire(
                instance_id="other-worker", dp_rank=dp_rank, size_bytes=mmap.PAGESIZE
            )
        except RuntimeError:
            queue.put(False)
        else:
            lease.release()
            queue.put(True)


class HostBackingTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.policy = Path(directory) / "host.json"
        self._write_policy()
        self.enterContext(patch.dict(os.environ, {POLICY_ENV: str(self.policy)}))
        self.enterContext(patch.dict("sys.modules", _modules()))

    def _write_policy(self, *, rank_bytes=mmap.PAGESIZE, total_bytes=8 * mmap.PAGESIZE):
        self.policy.write_text(
            json.dumps({"rank_bytes": rank_bytes, "total_bytes": total_bytes})
        )

    def _acquire(self, rank=0, size=mmap.PAGESIZE):
        return acquire(instance_id="engine", dp_rank=rank, size_bytes=size)

    def test_opt_in_and_budget_validation(self):
        with patch.dict(os.environ):
            del os.environ[POLICY_ENV]
            with self.assertRaisesRegex(ValueError, "absolute policy file"):
                self._acquire()
        self._write_policy(total_bytes=7 * mmap.PAGESIZE)
        with self.assertRaisesRegex(ValueError, "must fit in total_bytes"):
            self._acquire()
        self._write_policy()
        with self.assertRaisesRegex(ValueError, "rank budget"):
            self._acquire(size=2 * mmap.PAGESIZE)
        with self.assertRaisesRegex(ValueError, "DP rank"):
            self._acquire(rank=8)
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            self._acquire(size=mmap.PAGESIZE - 1)

    def test_exact_alignment_and_independent_backing(self):
        leases = [self._acquire(rank) for rank in range(8)]
        buffers = [lease.buffer for lease in leases]
        addresses = [
            ctypes.addressof(ctypes.c_byte.from_buffer(buf)) for buf in buffers
        ]
        self.assertEqual(len(set(addresses)), 8)
        for rank, (address, buf) in enumerate(zip(addresses, buffers)):
            self.assertEqual(address % mmap.PAGESIZE, 0)
            self.assertEqual(buf.nbytes, mmap.PAGESIZE)
            self.assertEqual(buf[0], 0)
            buf[0] = rank + 1
        self.assertEqual([buf[0] for buf in buffers], list(range(1, 9)))
        for lease in leases:
            lease.release()

    def test_lock_remains_until_alias_dies(self):
        lease = self._acquire()
        alias = lease.buffer[:1]
        lease.release()
        lease.release()
        del lease
        with self.assertRaisesRegex(RuntimeError, "already holds a host lease"):
            self._acquire()
        del alias
        self._acquire().release()

    def test_duplicate_request_from_separate_worker(self):
        ctx = multiprocessing.get_context("spawn")
        lease = self._acquire()

        def contender():
            results = ctx.Queue()
            worker = ctx.Process(
                target=_attempt_acquire,
                args=(results, str(self.policy), 0),
            )
            worker.start()
            try:
                acquired = results.get(timeout=10)
            finally:
                worker.join(timeout=10)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                results.close()
            self.assertEqual(worker.exitcode, 0)
            return acquired

        self.assertFalse(contender())
        lease.release()
        del lease
        self.assertTrue(contender())

    def test_mapping_failure_releases_rank(self):
        with (
            patch("kitepond.hisparse_host.mmap.mmap", side_effect=OSError("failed")),
            self.assertRaisesRegex(OSError, "failed"),
        ):
            self._acquire()
        self._acquire().release()

    def _peer(self, rank, **kwargs):
        return acquire_peer_backing(
            instance_id="worker",
            dp_rank=rank,
            size_bytes=mmap.PAGESIZE,
            boot_id="session",
            layout_sha256="f" * 64,
            directory=self.policy.parent,
            **kwargs,
        )

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux memfd registration")
    def test_peer_budget_uses_the_actual_number_of_owners(self):
        for count in (2, 12):
            self._write_policy(total_bytes=count * mmap.PAGESIZE)
            with self.assertRaisesRegex(ValueError, "DP rank"):
                self._peer(count, dp_size=count)
            with self.assertRaisesRegex(ValueError, "must fit in total_bytes"):
                self._peer(0, dp_size=count + 1)
            backing, _, retire = self._peer(count - 1, dp_size=count)
            self.assertEqual(backing.nbytes, mmap.PAGESIZE)
            retire()
            del backing

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux memfd registration")
    def test_failed_peer_publication_returns_the_slot_for_immediate_retry(self):
        path = self.policy.parent / "peer-region-0.sock"
        path.write_bytes(b"busy")
        with self.assertRaises(OSError):
            self._peer(0)
        self.assertEqual(path.read_bytes(), b"busy")
        path.unlink()
        with (
            patch("torch.frombuffer", side_effect=RuntimeError("registration failed")),
            self.assertRaisesRegex(RuntimeError, "registration failed"),
        ):
            self._peer(0)
        self.assertFalse(path.exists())
        self._acquire(0).release()

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux memfd registration")
    def test_peer_publication_uses_the_same_budget_and_follows_tensor_lifetime(self):
        backing, serve, retire = self._peer(7)
        alias = backing[:1]
        retire()
        retire()
        del backing
        with self.assertRaises(RuntimeError):
            serve(accept_timeout=0.1)
        with self.assertRaisesRegex(RuntimeError, "already holds a host lease"):
            self._acquire(7)
        del alias
        self._acquire(7).release()
