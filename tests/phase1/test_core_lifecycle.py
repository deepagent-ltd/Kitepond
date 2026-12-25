# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise portable policy with one CPU ownership model."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from kitepond.core.contracts import Wait
from kitepond.core.foreground import ForegroundInterestTable
from kitepond.core.peer_prefix import NativePin, PeerPrefixDirectory, PeerReceive
from kitepond.core.policy import (
    ColdJobScheduler,
    IdlePolicy,
    LaneBudget,
    NativeModelColdAdapter,
    NativeModelColdJob,
)

NS = 1_000_000_000
NOW = 1_800 * NS


class PeerReadLifecycle(unittest.TestCase):
    def setUp(self):
        self.page = Handle(0)
        self.directory = PeerPrefixDirectory(3, self.pin, max_tokens=32, max_entries=2)
        self.offer = self.directory.publish(
            range(10), {8: self.page}, namespace_sha256="b" * 64
        )[0]

    def pin(self, page, start, end):
        if page.on_disk:
            return None
        page.live_reads += 1

        def release():
            page.live_reads -= 1

        return NativePin((start, end), release)

    def borrow(self, rank):
        return self.directory.acquire(
            self.offer, reader_rank=rank, request_id="r", local_tokens=4
        )

    def test_reset_and_cancellation_do_not_settle_an_inflight_read(self):
        self.assertEqual(self.page.live_reads, 0)
        read = self.borrow(1)
        done = False
        pages = self.directory.dispatch(read, drained=lambda: done)
        self.assertEqual(pages, (4, 8))
        with self.assertRaises(ValueError):
            self.directory.dispatch(read, drained=lambda: True)
        self.assertFalse(self.directory.reset())
        self.assertFalse(self.directory.retire(read))
        self.assertIsNone(self.borrow(2))
        self.assertEqual(self.page.live_reads, 1)
        done = True
        self.assertTrue(self.directory.retire(read))
        self.assertTrue(self.directory.reset())
        self.assertEqual(self.page.live_reads, 0)

    def test_pin_is_per_reader_and_a_replayed_receipt_cannot_free_a_new_pin(self):
        a = self.borrow(0)
        self.assertIsNone(self.borrow(0))
        self.assertIsNone(self.borrow(3))
        b = self.borrow(1)
        self.assertEqual(self.page.live_reads, 2)
        self.assertTrue(self.directory.retire(a))
        c = self.borrow(0)
        for stale in (a, replace(c)):
            with self.assertRaises(ValueError):
                self.directory.retire(stale)
        self.assertEqual(self.page.live_reads, 2)
        self.assertTrue(self.directory.retire(c))
        self.assertTrue(self.directory.retire(b))
        self.assertEqual(self.page.live_reads, 0)

    def test_withdrawing_a_hint_does_not_release_a_worker_read(self):
        read = self.borrow(2)
        done = False
        self.directory.dispatch(read, drained=lambda: done)
        count = self.directory.withdraw_if(
            lambda handle, end: handle is self.page and end == 8
        )
        self.assertEqual(count, 1)
        self.assertIsNone(self.borrow(1))
        self.assertFalse(self.directory.retire(read))
        self.assertEqual(self.page.live_reads, 1)
        done = True
        self.assertTrue(self.directory.retire(read))
        self.assertEqual(self.page.live_reads, 0)

    def test_eviction_before_acquire_withdraws_stale_offer(self):
        self.page.on_disk = True
        self.assertIsNone(self.borrow(4))
        self.assertFalse(self.directory.offers())
        self.assertEqual(self.page.live_reads, 0)

    def test_temporary_pressure_preserves_a_valid_offer_for_retry(self):
        attempts = []

        def pin(page, start, end):
            attempts.append((start, end))
            if len(attempts) == 1:
                return Wait("BUSY")
            return self.pin(page, start, end)

        owner = PeerPrefixDirectory(17, pin, max_tokens=32, max_reads=1)
        (offer,) = owner.publish(range(10), {8: self.page}, namespace_sha256="b" * 64)

        def borrow(rank):
            return owner.acquire(
                offer, reader_rank=rank, request_id="r", local_tokens=3
            )

        self.assertIsNone(borrow(30))
        read = borrow(30)
        self.assertIsNone(borrow(31))
        self.assertEqual(attempts, [(3, 8), (3, 8)])
        self.assertTrue(owner.retire(read))
        self.assertTrue(owner.retire(borrow(31)))
        self.assertEqual(self.page.live_reads, 0)

    def test_invalidating_during_pin_releases_the_unissued_read(self):
        def pin(page, start, end):
            lock = self.pin(page, start, end)
            owner.reset()
            return lock

        owner = PeerPrefixDirectory(1, pin, max_tokens=32)
        (offer,) = owner.publish(range(10), {8: self.page}, namespace_sha256="b" * 64)
        read = owner.acquire(offer, reader_rank=0, request_id="r", local_tokens=0)
        self.assertIsNone(read)
        self.assertEqual(self.page.live_reads, 0)
        self.assertTrue(owner.reset())

    def test_only_the_owning_scheduler_can_release_a_read(self):
        read = self.borrow(1)
        with ThreadPoolExecutor(max_workers=1) as pool, self.assertRaises(RuntimeError):
            pool.submit(self.directory.retire, read).result()
        self.assertEqual(self.page.live_reads, 1)
        self.assertTrue(self.directory.retire(read))

    def test_a_delayed_worker_grant_cannot_start_after_reset(self):
        read = self.borrow(1)
        self.assertFalse(self.directory.reset())
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            self.directory.dispatch(read, drained=lambda: True)
        self.assertTrue(self.directory.retire(read))
        self.assertEqual(self.page.live_reads, 0)

    def test_hint_eviction_cannot_reclaim_a_live_source(self):
        read = self.borrow(2)
        self.directory.publish(
            range(11), {6: Handle(0), 10: Handle(0)}, namespace_sha256="b" * 64
        )
        self.assertIsNone(self.borrow(0))
        self.assertEqual(self.page.live_reads, 1)
        self.assertTrue(self.directory.retire(read))
        self.assertEqual(self.page.live_reads, 0)

    def test_failed_batch_is_invisible(self):
        with self.assertRaises(ValueError):
            self.directory.publish(
                range(9), {2: Handle(0), 9: Handle(0)}, namespace_sha256="b" * 64
            )
        self.assertEqual(self.directory.offers(), (self.offer,))

    def test_receive_requires_a_fresh_complete_set_and_counts_only_the_suffix(self):
        read = self.borrow(1)
        recv = PeerReceive(read, {"part-1": 10, "part-2": 20})
        with self.assertRaisesRegex(ValueError, "Stale"):
            recv.complete("earlier attempt", "part-1", 10)
        recv.complete(read.transfer_id, "part-2", 20)
        with self.assertRaisesRegex(ValueError, "Unsettled"):
            recv.finish()
        recv.complete(read.transfer_id, "part-1", 10)
        self.assertEqual(recv.finish(), 4)
        with self.assertRaises(ValueError):
            recv.finish()
        self.directory.retire(read)

    def test_cancelled_receiver_rejects_late_parts_and_cannot_release_the_source(self):
        read = self.borrow(1)
        recv = PeerReceive(read, {"a": 4, "b": 6})
        recv.complete(read.transfer_id, "a", 4)
        recv.cancel()
        with self.assertRaises(ValueError):
            recv.complete(read.transfer_id, "b", 6)
        with self.assertRaises(ValueError):
            recv.finish()
        self.assertEqual(self.page.live_reads, 1)
        self.assertTrue(self.directory.retire(read))

    def test_bad_or_duplicate_payload_invalidates_the_attempt(self):
        read = self.borrow(1)
        for part, size in (("a", 10), ("b", 9), ("c", 10)):
            recv = PeerReceive(read, {"a": 10, "b": 10})
            recv.complete(read.transfer_id, "a", 10)
            with self.assertRaises(ValueError):
                recv.complete(read.transfer_id, part, size)
            with self.assertRaises(ValueError):
                recv.finish()
        self.directory.retire(read)

    def test_same_content_refresh_keeps_old_reads_on_their_original_page(self):
        active = self.borrow(0)
        new_page = Handle(0)
        self.directory.publish(range(10), {8: new_page}, namespace_sha256="b" * 64)
        self.assertEqual(self.directory.offers(), (self.offer,))
        later = self.borrow(2)
        self.assertEqual((self.page.live_reads, new_page.live_reads), (1, 1))
        self.directory.retire(active)
        self.assertEqual((self.page.live_reads, new_page.live_reads), (0, 1))
        self.directory.retire(later)

    def test_reader_rechecks_identity_and_coverage_before_copy(self):
        read = self.borrow(1)
        args = {
            "tokens": range(10),
            "namespace_sha256": "b" * 64,
            "reader_rank": 1,
            "request_id": "r",
            "local_tokens": 4,
            "max_tokens": 32,
        }
        self.assertTrue(read.matches(**args))
        for mismatch in (
            {"tokens": range(1, 11)},
            {"namespace_sha256": "a" * 64},
            {"reader_rank": 0},
            {"request_id": "other"},
            {"local_tokens": 0},
        ):
            self.assertFalse(read.matches(**(args | mismatch)))
        self.directory.retire(read)
        retry = self.borrow(1)
        self.assertNotEqual(read.transfer_id, retry.transfer_id)
        self.directory.retire(retry)


@dataclass(eq=False)
class Handle:
    last_use_ns: int
    live_reads: int = 0
    on_disk: bool = False
    borrowed: bool = False


class OwnerJob(NativeModelColdJob):
    def __init__(self, mode, budget, owner, handle):
        super().__init__(mode, budget)
        self.owner = owner
        self.handle = handle
        self.state = "PENDING"
        self.cancel_requested = False

    def poll(self):
        return self.state

    def cancel(self):
        self.cancel_requested = True

    def finish(self, state):
        if self.state != "PENDING":
            raise RuntimeError("Already finished")
        self.state = state
        if state == "COMMITTED":
            self.handle.on_disk = True
        if state != "VERIFIED":
            self.handle.borrowed = False

    def reap(self):
        if self.state == "PENDING":
            raise RuntimeError("I/O still pending")
        self.owner.jobs.pop(self.handle)


class Owner(NativeModelColdAdapter):
    def __init__(self):
        self.jobs = {}
        self.ram_full = False

    def last_business_use_ns(self, handle):
        return handle.last_use_ns

    def start(self, handle, mode, budget):
        if handle.borrowed:
            raise RuntimeError("Duplicate native borrow")
        handle.borrowed = True
        job = OwnerJob(mode, budget, self, handle)
        self.jobs[handle] = job
        return job

    def begin_store(
        self, handle, *, observed_last_use_ns, idle_cutoff_ns, max_inflight_bytes
    ):
        if (
            handle.last_use_ns != observed_last_use_ns
            or handle.last_use_ns > idle_cutoff_ns
        ):
            return Wait("BUSINESS_TIME_CHANGED")
        if handle.live_reads:
            return Wait("NATIVE_REFERENCES_BUSY")
        return self.start(handle, "STORE", max_inflight_bytes)

    def begin_restore(self, handle, *, max_inflight_bytes):
        if not handle.on_disk:
            return Wait("COLD_MISS")
        if self.ram_full:
            return Wait("RAM_ADMISSION_WAIT")
        return self.start(handle, "RESTORE", max_inflight_bytes)


class ColdJobSchedulerTest(unittest.TestCase):
    def setUp(self):
        self.owner = Owner()
        self.core = ColdJobScheduler(
            self.owner,
            idle=IdlePolicy(15),
            foreground=LaneBudget(1, 32, 32),
            background=LaneBudget(1, 16, 16),
            max_jobs=3,
        )

    def test_idle_store_and_restore_hold_one_native_owner(self):
        handle = Handle(NOW - 899 * NS)
        job = self.core.submit("STORE", handle)
        self.core.tick(now_ns=NOW)
        self.assertEqual(self.core.view(job).wait_reason, "BUSINESS_IDLE_WAIT")
        self.assertFalse(handle.borrowed)
        self.core.tick(now_ns=NOW + NS)
        self.assertTrue(handle.borrowed)
        self.assertEqual(self.core.usage("STORE"), (1, 16))
        self.owner.jobs[handle].finish("COMMITTED")
        self.core.tick(now_ns=NOW + NS)
        self.assertEqual(self.core.reap(job).state, "COMMITTED")

        self.owner.ram_full = True
        restore = self.core.submit("RESTORE", handle)
        self.core.tick(now_ns=NOW + NS)
        self.assertEqual(self.core.view(restore).wait_reason, "RAM_ADMISSION_WAIT")
        self.assertFalse(handle.borrowed)
        self.assertEqual(self.core.usage("RESTORE"), (0, 0))

        self.owner.ram_full = False
        self.core.tick(now_ns=NOW + NS)
        self.owner.jobs[handle].finish("VERIFIED")
        self.core.tick(now_ns=NOW + NS)
        self.assertEqual(self.core.reap(restore).state, "VERIFIED")
        self.assertTrue(handle.borrowed)
        self.assertEqual(handle.last_use_ns, NOW - 899 * NS)

    def test_inflight_cancel_waits_actual_completion(self):
        handle = Handle(0)
        job = self.core.submit("STORE", handle)
        self.core.tick(now_ns=NOW)
        view = self.core.cancel(job)
        self.assertEqual(view.state, "PENDING")
        self.assertTrue(self.owner.jobs[handle].cancel_requested)
        self.assertTrue(handle.borrowed)
        with self.assertRaisesRegex(RuntimeError, "completion"):
            self.core.reap(job)
        self.owner.jobs[handle].finish("CANCELLED")
        self.core.tick(now_ns=NOW)
        self.assertEqual(self.core.reap(job).state, "CANCELLED")
        self.assertFalse(handle.borrowed)
        self.assertEqual(self.owner.jobs, {})

    def test_live_references_block_store_until_owner_releases(self):
        handle = Handle(0, live_reads=1)
        job = self.core.submit("STORE", handle)
        self.core.tick(now_ns=NOW)
        self.assertEqual(self.core.view(job).wait_reason, "NATIVE_REFERENCES_BUSY")
        self.assertFalse(handle.borrowed)
        handle.live_reads = 0
        self.core.tick(now_ns=NOW)
        self.assertTrue(handle.borrowed)

    def test_restore_and_store_have_separate_limits(self):
        store = self.core.submit("STORE", Handle(0))
        restore = self.core.submit("RESTORE", Handle(0, on_disk=True))
        waiting = self.core.submit("STORE", Handle(0))
        self.core.tick(now_ns=NOW)
        self.assertTrue(self.core.view(store).native_started)
        self.assertTrue(self.core.view(restore).native_started)
        self.assertEqual(self.core.view(waiting).wait_reason, "COLD_IO_ADMISSION_WAIT")
        self.assertEqual(self.core.usage("STORE"), (1, 16))
        self.assertEqual(self.core.usage("RESTORE"), (1, 32))
        self.assertEqual(self.core.cancel(waiting).state, "CANCELLED")
        self.assertFalse(self.core.reap(waiting).native_started)

    def test_owner_failure_reaps_without_fabricating_success(self):
        handle = Handle(0, on_disk=True)
        restore = self.core.submit("RESTORE", handle)
        self.core.tick(now_ns=NOW)
        self.owner.jobs[handle].finish("FAILED")
        self.core.tick(now_ns=NOW)
        self.assertEqual(self.core.reap(restore).state, "FAILED")
        self.assertFalse(handle.borrowed)

    def test_duplicate_handle_and_clock_rollback_are_rejected(self):
        handle = Handle(0)
        self.core.submit("STORE", handle)
        with self.assertRaisesRegex(ValueError, "existing job"):
            self.core.submit("RESTORE", handle)
        self.core.tick(now_ns=NOW)
        with self.assertRaisesRegex(ValueError, "monotonic"):
            self.core.tick(now_ns=NOW - 1)
        self.assertTrue(handle.borrowed)


class ForegroundInterestTest(unittest.TestCase):
    def test_metadata_expiry_does_not_release_native_state(self):
        table = ForegroundInterestTable(limit=1, lease_ns=10)
        handle = Handle(0, borrowed=True)
        first = table.begin(handle, "probe", now_ns=100)
        again = table.begin(handle, "probe", now_ns=103)
        self.assertIs(first, again)
        wait = table.begin(Handle(0), "other", now_ns=104)
        self.assertEqual(wait, Wait("FOREGROUND_LOOKUP_ADMISSION_WAIT"))
        self.assertEqual(table.expire(now_ns=113), 1)
        self.assertTrue(handle.borrowed)
        self.assertIsNone(table.renew(first.token, now_ns=114))
