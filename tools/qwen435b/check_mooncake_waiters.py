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
    def test_only_computed_host_pages_are_offered_for_transfer(self):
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
        scheduler.kv_cache_config = SimpleNamespace(
            transfer_group_ids=[0, 1, 2],
            transfer_groups=[
                host, SimpleNamespace(host_resident=False), SimpleNamespace(host_resident=False),
            ],
        )
        request = SimpleNamespace(
            request_id="producer", status=mc.RequestStatus.FINISHED_LENGTH_CAPPED,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "transfer"},
        )
        # Indexer blocks and GDN state/scratch blocks must remain intact.
        blocks = ([11, 22, 33, 44], [21, 32, 43, 54], [0, 0, 64, 65, 66, 67])
        for tokens, expected in ((6908, 3), (6912, 3), (6916, 4)):
            with self.subTest(tokens=tokens):
                request.num_prompt_tokens = tokens
                scheduler.qsa_handoff_group_size = 4
                scheduler.request_finished(request, blocks)
                _, selected = scheduler._reqs_need_send[request.request_id]
                self.assertEqual(selected, [blocks[0][:expected], *blocks[1:]])
                self.assertEqual(len(blocks[0]), 4)
        request.num_prompt_tokens = 6912
        scheduler.qsa_handoff_group_size = 0
        scheduler.request_finished(request, blocks)
        self.assertEqual(scheduler._reqs_need_send["producer"][1], list(blocks))


class MooncakePullTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        verify_qwen4_runtime()
        # Exercise the real worker state machine without allocating a transfer
        # engine. No requests in these tests have any ready blocks to send.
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
