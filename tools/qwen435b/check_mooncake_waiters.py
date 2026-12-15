#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 page selection and early pulls in the installed Mooncake runtime."""

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import msgspec

from kitepond.models.qwen435b.runtime import verify_qwen4_runtime
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc


class MooncakePageTests(unittest.TestCase):
    def test_only_computed_host_and_index_pages_are_offered_for_transfer(self):
        verify_qwen4_runtime()
        scheduler = object.__new__(mc.MooncakeConnectorScheduler)
        scheduler._lease_reqs = {}
        scheduler._reqs_need_send = {}
        scheduler._is_hma_required = True
        scheduler.blocks_per_sw = [0, 0, 0]
        scheduler.is_kv_consumer = False
        scheduler.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        )
        host = SimpleNamespace(host_resident=True, block_size=576, dcp_sharded=True)
        index = SimpleNamespace(
            host_resident=False, block_size=1600, dcp_sharded=True,
            manager_cls=mc.FullAttentionManager,
        )
        state = SimpleNamespace(host_resident=False, dcp_sharded=False)
        scheduler.kv_cache_config = SimpleNamespace(
            transfer_group_ids=[0, 1, 2], transfer_groups=[host, index, state],
        )
        request = SimpleNamespace(
            request_id="producer", status=mc.RequestStatus.FINISHED_LENGTH_CAPPED,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "transfer"},
        )
        # MTP may reserve a new page at an exact host or index boundary.
        # A decoder with a partial hit takes a suffix of the offered pages.
        blocks = (list(range(11, 23)), [31, 32, 33], [0, 0, 64, 65, 66, 67])
        scheduler.qsa_handoff_group_size = 4
        for rows, tokens, host_count, index_count in (
            (576, 6908, 3, 2), (576, 6912, 3, 2), (576, 6916, 4, 2),
            (320, 1276, 1, 1), (320, 1280, 1, 1), (320, 1284, 2, 1),
            (320, 6396, 5, 1), (320, 6400, 5, 1), (320, 6404, 6, 2),
            (320, 12796, 10, 2), (320, 12800, 10, 2), (320, 12804, 11, 3),
        ):
            with self.subTest(rows=rows, tokens=tokens):
                host.block_size = rows
                request.num_prompt_tokens = tokens
                scheduler.request_finished(request, blocks)
                _, selected = scheduler._reqs_need_send[request.request_id]
                self.assertEqual(selected[0], blocks[0][:host_count])
                self.assertEqual(selected[1], blocks[1][:index_count])
                self.assertEqual(selected[2], blocks[2])
                self.assertEqual(list(map(len, blocks)), [12, 3, 6])
        request.num_prompt_tokens = 1280
        index.dcp_sharded = False
        scheduler.request_finished(request, blocks)
        self.assertEqual(scheduler._reqs_need_send["producer"][1][1], blocks[1])
        index.dcp_sharded = True
        scheduler.qsa_handoff_group_size = 0
        scheduler.request_finished(request, blocks)
        self.assertEqual(scheduler._reqs_need_send["producer"][1], list(blocks))

    def test_only_live_state_crosses_a_complete_qwen4_mtp_window(self):
        worker = object.__new__(mc.MooncakeConnectorWorker)
        worker._physical_blocks_per_logical_kv_block = 1
        attention = SimpleNamespace(manager_cls=mc.FullAttentionManager)
        state = SimpleNamespace(manager_cls=mc.MambaManager)
        worker.kv_cache_config = SimpleNamespace(transfer_groups=[attention, state])
        regions = [mc.TransferRegion(str(i), i, 0, 32, 32, i) for i in (0, 1)]
        # The producer still holds the previous state. Neither endpoint's
        # live page has the lowest physical id. A prefix hit skips KV page 1.
        source = [0, 24, 0, 23, 12, 14, 16]
        dest = [0, 31, 17, 21, 19]
        for qsa, apc, drafts, local, remote, expected in (
            (4, True, 3, source, dest, [(23, 31)]),
            (4, True, 3, source, [], []),
            (4, True, 3, source, [0, 31], [(16, 31)]),
            (4, True, 3, source, [31, 0, 17, 21, 19], None),
            (4, True, 3, [23, 0, 12, 14, 16], dest, None),
            (4, True, 0, source, dest, None),
            (4, False, 3, source, dest, None),
            (0, True, 3, source, dest, None),
        ):
            with self.subTest(qsa=qsa, apc=apc, drafts=drafts, src=local, dst=remote):
                worker.qsa_handoff_group_size = qsa
                state.manager_config = SimpleNamespace(
                    params=mc.MambaManager.Params(
                        enable_prefix_caching=apc, num_speculative_blocks=drafts,
                    ),
                )
                src = SimpleNamespace(local_block_ids=[[1, 2], local.copy()])
                dst = SimpleNamespace(req_blocks={"d": ("x", [[3], remote.copy()])})
                kv, recurrent = worker._get_request_block_runs(
                    "d", src, dst, regions, regions,
                )
                self.assertEqual(list(zip(*kv[:2])), [(2, 3)])
                self.assertCountEqual(
                    list(zip(*recurrent[:2])),
                    expected if expected is not None
                    else [(23, 31), (12, 17), (14, 21), (16, 19)],
                )
                self.assertEqual(src.local_block_ids[1], local)
                self.assertEqual(dst.req_blocks["d"][1][1], remote)

    def test_stopped_prefill_hands_off_only_a_completed_qwen4_prefix(self):
        from vllm.v1.core.sched.utils import check_stop

        scheduler = object.__new__(mc.MooncakeConnectorScheduler)
        scheduler._lease_reqs = {}
        scheduler._reqs_need_send = {}
        scheduler._reqs_not_processed = set()
        scheduler.is_kv_consumer = False
        scheduler._is_hma_required = False
        scheduler.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        )
        host = SimpleNamespace(host_resident=True, block_size=320, dcp_sharded=True)
        scheduler.kv_cache_config = SimpleNamespace(
            transfer_group_ids=[0], transfer_groups=[host],
        )
        for token, group, computed, limit, output, send in (
            (7, 4, 1280, 1, 1, True),    # EOS
            (9, 4, 1280, 1, 1, True),    # explicit stop token
            (7, 0, 1280, 1, 1, False),   # other layouts
            (7, 4, 1279, 1, 1, False),   # partial prompt
            (7, 4, 1280, 2, 1, False),   # multi-token producer
            (7, 4, 1280, 1, 0, False),   # stopped without producing a token
            (None, 4, 1280, 1, 1, False),  # aborted
        ):
            with self.subTest(
                token=token, group=group, computed=computed, limit=limit, output=output,
            ):
                scheduler._reqs_need_send.clear()
                scheduler._reqs_not_processed.clear()
                scheduler.qsa_handoff_group_size = group
                request = SimpleNamespace(
                    request_id="producer", status=mc.RequestStatus.FINISHED_ABORTED,
                    kv_transfer_params={"do_remote_decode": True, "transfer_id": "x"},
                    num_prompt_tokens=1280, num_computed_tokens=computed,
                    num_output_tokens=output, max_tokens=limit,
                    pooling_params=None, output_token_ids=[token],
                    sampling_params=SimpleNamespace(
                        eos_token_id=7, stop_token_ids_set={9},
                    ),
                )
                if token is not None:
                    self.assertTrue(check_stop(request, 4096))
                    self.assertEqual(request.status, mc.RequestStatus.FINISHED_STOPPED)
                result = scheduler.request_finished(request, ([11, 22],))
                self.assertEqual(result, (send, None))
                if send:
                    self.assertEqual(scheduler._reqs_need_send["producer"][1], [[11]])
                    self.assertFalse(scheduler._reqs_not_processed)
                else:
                    self.assertFalse(scheduler._reqs_need_send)
                    self.assertEqual(scheduler._reqs_not_processed, {"x"})


class MooncakePullTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        verify_qwen4_runtime()
        # Exercise the real worker state machine without allocating a transfer
        # engine. Pulls in these tests request no data blocks.
        worker = object.__new__(mc.MooncakeConnectorWorker)
        worker.qsa_handoff_group_size = 4
        worker.qsa_index_shards = 4
        worker.tp_size, worker.tp_rank, worker.pp_size = 4, 0, 1
        worker.opaque_packed_storages = []
        worker._prepare_transfer_regions = lambda meta: ([], [], None)
        worker._producer_cache_is_replicated = lambda: True
        worker._encoder = msgspec.msgpack.Encoder()
        worker.reqs_need_send = {}
        worker._expired_transfer_ids = {}
        worker.use_mla = False
        worker.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
        worker.transfer_topo = SimpleNamespace(handshake_target_ranks=lambda tp: [0])
        worker._kv_lease_duration = None
        self.worker = worker
        self.socket = AsyncMock()
        self.pending = worker.reqs_need_send

    def pull(self, key, index_shards=4):
        meta = mc.MooncakeXferMetadata(
            remote_hostname="localhost", remote_port=1234, remote_tp_size=4,
            remote_tp_rank=0, remote_dcp_size=4, qsa_handoff_group_size=4,
            qsa_index_shards=index_shards,
            req_blocks={key: (key, [])}, kv_caches_base_addr=[], block_lens=[],
            kv_block_lens=[],
        )
        return self.worker.send_kv_to_decode(b"decoder", self.socket, meta)

    async def register(self, blocks):
        metadata = mc.MooncakeConnectorMetadata()
        metadata.reqs_to_send["producer"] = ("transfer", blocks)
        await self.worker.record_send_reqs(metadata)

    async def test_replicated_index_peer_is_rejected_before_transfer(self):
        await self.pull("legacy", index_shards=1)
        self.assertFalse(self.pending)
        _, data = self.socket.send_multipart.await_args.args[0]
        response = msgspec.msgpack.decode(data, type=mc.MooncakeXferResponse)
        self.assertEqual(response.status, mc.MooncakeXferResponseStatus.ERROR)
        self.assertIn("index sharding", response.err_msg)

    async def abort_pending(self):
        while not self.pending.get("transfer") or not self.pending["transfer"].waiters:
            await asyncio.sleep(0)
        metadata = mc.MooncakeConnectorMetadata()
        metadata.reqs_not_processed.add("transfer")
        await self.worker.record_send_reqs(metadata)

    async def test_aborted_producer_releases_early_and_late_pulls(self):
        async with asyncio.timeout(5):
            await self.register([])
            first = asyncio.create_task(self.pull("transfer"))
            await self.abort_pending()
            await first
            await self.pull("transfer")
        self.assertFalse(self.pending)
        self.assertEqual(self.socket.send_multipart.await_count, 2)
        for call in self.socket.send_multipart.await_args_list:
            response = msgspec.msgpack.decode(call.args[0][1], type=mc.MooncakeXferResponse)
            self.assertEqual(response.status, mc.MooncakeXferResponseStatus.FINISH)
            self.assertEqual(response.err_reqs, ["transfer"])
            self.assertFalse(response.ok_reqs)

    async def test_aborted_pull_cannot_consume_a_replacement(self):
        async with asyncio.timeout(5):
            first = asyncio.create_task(self.pull("transfer"))
            await self.abort_pending()
            await self.register([])
            await self.register([[1, 2]])
            await first
        self.assertEqual(self.pending["transfer"].sent, 0)
        self.assertTrue(self.pending["transfer"].ready.is_set())
        _, data = self.socket.send_multipart.await_args.args[0]
        response = msgspec.msgpack.decode(data, type=mc.MooncakeXferResponse)
        self.assertEqual(response.err_reqs, ["transfer"])
        self.assertFalse(response.ok_reqs)

    async def test_unmatched_pulls_expire(self):
        with patch.object(mc.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0):
            await asyncio.gather(*(self.pull(str(i)) for i in range(32)))
        await asyncio.sleep(0)
        self.assertEqual(self.socket.send_multipart.await_count, 32)
        self.assertFalse(self.pending)

    async def test_timeout_during_prefill_preserves_producer(self):
        await self.timeout_after(self.register)
        await self.register([[1, 2]])
        self.assertTrue(self.pending["transfer"].ready.is_set())

    async def test_stale_timeout_leaves_replacement_intact(self):
        async def replace(_):
            metadata = mc.MooncakeConnectorMetadata()
            metadata.reqs_not_processed.add("transfer")
            await self.worker.record_send_reqs(metadata)
            await self.register([])

        await self.timeout_after(replace)
        self.assertEqual(self.pending["transfer"].p_req_id, "producer")

    async def timeout_after(self, before_timeout):
        async def timeout(tasks, **_):
            await asyncio.sleep(0)
            await before_timeout([])
            return set(), set(tasks)

        with patch.object(mc.asyncio, "wait", timeout):
            await self.pull("transfer")
        await asyncio.sleep(0)

    async def test_only_last_waiter_releases_an_unmatched_pull(self):
        ready = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]
        slots = iter(range(2))

        async def timeout(tasks, **_):
            i = next(slots)
            await asyncio.sleep(0)
            ready[i].set()
            await release[i].wait()
            return set(), set(tasks)

        async with asyncio.timeout(5):
            with patch.object(mc.asyncio, "wait", timeout):
                first = asyncio.create_task(self.pull("transfer"))
                await ready[0].wait()
                second = asyncio.create_task(self.pull("transfer"))
                await ready[1].wait()
                release[0].set()
                await first
                self.assertIn("transfer", self.pending)
                release[1].set()
                await second
                self.assertFalse(self.pending)


if __name__ == "__main__":
    unittest.main()
