# SPDX-License-Identifier: Apache-2.0
"""Selected D worker's native receives and admitted terminal sender controls."""

import asyncio

import torch

from kitepond.integrations.mooncake.live_receive import mooncake_receive_pool
from vllm.distributed.kv_transfer import get_kv_transfer_group

from .glm_dcp_prefill_dp_decode import GlmDcpPrefillDpDecode
from .glm_dp_decode_ingress import INGRESS_PARAM, GlmDpDecodeIngressMooncakeConnector
from .glm_resident_dp_terminal_frames import GlmSelectedDpTerminalWorker


class GlmDpDecodeIngressWorker(GlmSelectedDpTerminalWorker):
    _mixed_ingress_receive = None

    def _transport(self):
        connector = get_kv_transfer_group()
        if (
            type(connector) is not GlmDpDecodeIngressMooncakeConnector
            or connector.terminal_transport is None
            or connector.terminal_transport.worker is not connector.connector_worker
        ):
            raise ValueError(
                "Mixed D terminal listener was not enrolled before cache registration"
            )
        return connector.terminal_transport

    def kitepond_bind_mixed_dp_terminal(self, reservation):
        active = self._mixed_ingress_receive
        if active is None or active[0] != reservation or not active[1].done():
            raise ValueError("Resident D worker lacks a completed native reservation")
        receipt = active[1].result()
        if receipt.aborted or not active[3].transport_settled:
            raise ValueError("Resident D worker lacks settled native inbound writes")
        runner = self._resident_runner()
        previous = getattr(runner, "_resident_material", None)
        if previous is not None and previous._receiver is active[3]:
            if previous._used:
                raise ValueError(
                    "Resident D cannot bind its retired native reservation"
                )
            return True
        runner.bind_resident_material(active[3], self._transport())
        return True

    def kitepond_drop_resident_dp_frame(self, identity):
        dropped = super().kitepond_drop_resident_dp_frame(identity)
        active = self._mixed_ingress_receive
        material = getattr(self._resident_runner(), "_resident_material", None)
        if active is None or material is None or material._receiver is not active[3]:
            return dropped
        reservation = active[0]
        scope, prior = reservation.scope, reservation.scope.transfer
        if (
            identity.request_id,
            identity.transfer_id,
            identity.epoch,
            identity.source_boot_id,
            identity.source_engine_id,
        ) != (
            reservation.native_request_id,
            f"{prior.transfer_id}.return",
            prior.epoch,
            scope.decode_boot_id,
            scope.decode_engine_id,
        ):
            return dropped
        closed = material.abandon_unaccepted()
        return dropped or closed

    def _sender_call(self, operation):
        try:
            future = asyncio.run_coroutine_threadsafe(
                operation, self._transport().worker.sender_loop
            )
        except BaseException:
            operation.close()
            raise
        # A timed out operation must not be cancelled or guessed closed.
        return future.result(timeout=4)

    def _material(self):
        material = getattr(self._resident_runner(), "_resident_material", None)
        if material is None:
            raise ValueError("Resident D has no exact admitted terminal material")
        return material

    def kitepond_open_mixed_dp_terminal(self, lease, read, local, prefix):
        return self._sender_call(
            self._material().open(
                lease,
                read,
                local_tokens=local,
                local_prefix_sha256=prefix,
            )
        )

    def kitepond_report_mixed_dp_terminal(self, read):
        writer = self._transport()

        async def current():
            try:
                proofs = await writer.proofs(read)
            except ValueError:
                return None
            if len(proofs) != 4:
                return None
            return await self._material().retire(read, proofs)

        return self._sender_call(current())

    def kitepond_stop_mixed_dp_terminal(self, read):
        async def current():
            try:
                await self._transport().stop(read)
            except ValueError:
                return False
            return True

        return self._sender_call(current())

    def kitepond_discard_unused_mixed_dp_terminal(self, lease):
        return self._sender_call(self._material().discard_unopened(lease))

    def kitepond_withdraw_unopened_mixed_dp_terminal(self, lease, read):
        return self._sender_call(self._material().withdraw_unopened(lease, read))

    def kitepond_start_glm_dp_decode_ingress(
        self, reservation, controls, bootstrap, timeout
    ):
        connector = get_kv_transfer_group()
        profile = self.vllm_config.additional_config[INGRESS_PARAM]
        if (
            type(connector) is not GlmDpDecodeIngressMooncakeConnector
            or connector.connector_worker is None
            or reservation.scope.decode_dp_owner != profile["decode_dp_owner"]
        ):
            raise ValueError(
                "Mixed D ingress reached a different native Mooncake worker"
            )
        reservation.verify_routes(controls, bootstrap, timeout)
        previous = self._mixed_ingress_receive
        if previous is not None:
            if previous[0] == reservation:
                return
            if not previous[1].done() or previous[1].exception() is not None:
                raise ValueError("Mixed D worker still retains its prior destination")

        worker = connector.connector_worker
        receiver = GlmDcpPrefillDpDecode.from_reservation(
            reservation, self.model_runner, profile["decode_boot_id"]
        )
        ready = reservation.ready
        enrolled = dict(ready.enrolled_regions)
        stream = torch.cuda.Stream(device=self.device)
        pool = mooncake_receive_pool(worker.engine, 2)

        async def receive():
            try:
                results = await asyncio.gather(
                    *(
                        receiver.receive_ready_rank(
                            worker,
                            control,
                            bootstrap,
                            pool,
                            ready.attempt,
                            ready.receipts,
                            enrolled,
                            stream=stream,
                            observe=lambda _outcome: None,
                            timeout=timeout,
                        )
                        for control in controls
                    ),
                    return_exceptions=True,
                )
                settled = receiver.settled_reservation()
                if settled is None:
                    failure = next(
                        (
                            result
                            for result in results
                            if isinstance(result, BaseException)
                        ),
                        None,
                    )
                    raise RuntimeError(
                        "Mixed D ingress lacks four settled source writes"
                    ) from failure
                return settled
            finally:
                pool.close()

        operation = receive()
        try:
            future = asyncio.run_coroutine_threadsafe(operation, worker.receiver_loop)
        except BaseException:
            operation.close()
            pool.close()
            raise
        # Keep the registered scratch reachable if any remote write cannot be
        # drained. Such a failed attempt stays quarantined until shutdown.
        self._mixed_ingress_receive = reservation, future, pool, receiver

    def kitepond_poll_glm_dp_decode_ingress(self, reservation):
        active = self._mixed_ingress_receive
        if active is None or active[0] != reservation:
            raise ValueError(
                "Mixed D poll does not match the current worker reservation"
            )
        return active[1].result() if active[1].done() else None
