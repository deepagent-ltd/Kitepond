# SPDX-License-Identifier: Apache-2.0
"""Keep the actual worker's True retirement witness through the RPC wrapper."""

from concurrent.futures import Future
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.vllm.checkpoint import CheckpointReadReceipt
from kitepond.integrations.vllm.glm_resident_tp_launch import GlmResidentTpPrefillWorker
from kitepond.integrations.vllm.glm_tp_return_native import (
    GlmResidentTpReturnReservation,
    GlmResidentTpReturnWorker,
)
from kitepond.integrations.vllm.glm_tp_return_scheduler import (
    POLL_RETURN,
    RETIRE_RETURN,
    GlmNativeTpReturnOwner,
    _Pending,
)
from kitepond.integrations.vllm.glm_tp_return_wire import release_body, seal_origin


class _DetachedWorker(GlmResidentTpPrefillWorker):
    def _connector(self):
        return self.connector


def _scenario(*, live_read=True, corrupt=None, pending_rank=None):
    """The only stand-ins are enclosing executor, owned device page, and fenced receive."""
    request = SimpleNamespace(request_id='return-request', is_finished=lambda: False)
    deadline = monotonic_ns() + 60 * 10**9
    source_id = SimpleNamespace(source_engine_id='D', source_boot_id='D-boot', epoch=9,
                                transfer_id='old-transfer', deadline_monotonic_ns=deadline)
    source = SimpleNamespace(lease=SimpleNamespace(sha256='a' * 64, identity=source_id,
                                                   requested_common_tokens=4099))
    grant = SimpleNamespace(engine_id='D', boot_id='D-boot', request_id=request.request_id,
                            epoch=10, transfer_id='new-transfer')
    route = SimpleNamespace(grant=grant, imported_tokens=4099)
    reservation = GlmResidentTpReturnReservation(request.request_id, source, ((7,),), None, route)
    permit = SimpleNamespace(sha256='b' * 64)
    destinations = tuple(f'{rank + 1:064x}' for rank in range(4))
    attested_read = SimpleNamespace(permit=permit, destinations=destinations, local_tokens=0)
    attempts = tuple(RankWindowAttempt(request.request_id, grant.transfer_id, grant.epoch, rank,
                                      source_id.source_boot_id, 'c' * 64, destinations[rank], 'd' * 64)
                     for rank in range(4))
    relay = SimpleNamespace(key=b'k' * 32, identity=('P', 'P-boot', 'D', 'D-boot'))
    proof = seal_origin(relay, 'release', release_body(source.lease, attested_read, attempts, ('acked',) * 4))

    wrappers = []
    for rank in range(4):
        impl = object.__new__(GlmResidentTpReturnWorker)
        impl.rank = rank
        impl._prepared = (reservation, None)
        impl._published_route = impl._retired = None
        future = Future()
        if rank != pending_rank:
            future.set_result((CheckpointReadReceipt(permit.sha256, rank, 'acked', 0), 0, 256))
        impl._active = (reservation, future, None, None) if live_read else None
        worker = object.__new__(_DetachedWorker)
        worker.connector = SimpleNamespace(reverse_worker=impl)
        wrappers.append(worker)

    events, released, collected = [], [], []

    def rpc(method, *, timeout, args):
        assert timeout == 5 and method in (POLL_RETURN, RETIRE_RETURN)
        rows = [getattr(worker, method)(*args) for worker in wrappers]
        if method == RETIRE_RETURN:
            collected.append(list(rows))
            if corrupt == 'missing':
                return rows[:3]
            if corrupt in ('false', 'none'):
                rows[2] = False if corrupt == 'false' else None
        return rows

    config = SimpleNamespace(host_group_ids=(), kv_cache_groups=[SimpleNamespace(enable_kv_transfer=True)])
    page = SimpleNamespace(block_id=7, is_null=False, ref_cnt=1)
    allocation = SimpleNamespace(kv_cache_config=config, get_blocks=lambda rid: SimpleNamespace(blocks=((page,),)))
    scheduler = SimpleNamespace(kv_cache_manager=allocation, _rpc=rpc, _publish_native_return=events.append)
    owner = GlmNativeTpReturnOwner(scheduler, SimpleNamespace(relay=relay))
    owner.prefix = SimpleNamespace(release=lambda: released.append(True))
    owner.pending = _Pending(SimpleNamespace(deadline_monotonic_ns=deadline), source, False, request=request,
                            observed=((7,),), reservation=reservation, read=attested_read if live_read else None,
                            attempts=attempts, prepare_started=True)
    return owner, request, proof, wrappers, events, released, collected


def test_native_publish_propagates_all_four_worker_fences():
    owner, request, proof, workers, events, released, collected = _scenario()
    try:
        assert owner.publish(proof) is True
    except ValueError:
        assert collected == [[None, None, None, None]]
        assert not events and not released
        raise
    assert collected == [[True, True, True, True]]
    assert released == [True] and owner.prefix is None and owner.pending.published
    assert events[0].finished_recving == {request.request_id} and len(events) == 1
    for worker in workers:
        impl = worker.connector.reverse_worker
        assert impl._published_route is owner.pending.reservation.route
        assert worker.kitepond_retire_mixed_tp_return(owner.pending.reservation, True) is True
        with pytest.raises(ValueError, match='changed the settled native retirement disposition'):
            worker.kitepond_retire_mixed_tp_return(owner.pending.reservation, False)


def test_partially_prepared_abort_propagates_all_worker_fences():
    owner, request, _, _, events, released, collected = _scenario(live_read=False)
    try:
        owner.retire_request(request)
    except ValueError:
        assert collected == [[None, None, None, None]]
        raise
    assert owner.pending is None and collected == [[True, True, True, True]]
    assert not events and not released


@pytest.mark.parametrize('corrupt', ['false', 'none', 'missing'])
def test_nonpositive_or_missing_worker_fence_preserves_unpublished_pages(corrupt):
    owner, _, proof, _, events, released, _ = _scenario(corrupt=corrupt)
    with pytest.raises(ValueError, match='four native workers retire'):
        owner.publish(proof)
    assert not owner.pending.published and owner.prefix is not None
    assert owner.ledger is None and not events and not released


def test_pending_worker_does_not_supply_retirement_approval():
    owner, _, _, workers, events, released, _ = _scenario(pending_rank=1)
    with pytest.raises(RuntimeError, match='before its fence'):
        workers[1].kitepond_retire_mixed_tp_return(owner.pending.reservation, True)
    assert owner.poll() is None
    assert not owner.pending.published and owner.prefix is not None
    assert owner.ledger is None and not events and not released
