# SPDX-License-Identifier: Apache-2.0
"""Observe writes to the selected DP owner's graph-resident KPool tail."""

from dataclasses import dataclass

import torch

from vllm.models.glm5next.common.attention import Glm5NextTailCache
from vllm.triton_utils import tl, triton
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import CircularBufferSpec, UniformTypeKVCacheSpecs

from .glm_terminal_worker import GlmTerminalMTP
from .terminal_checkpoint import TerminalPinLease, TerminalTransferIdentity


@triton.jit
def _mark_draft_rows(start_ptr, last_ptr, mask_ptr, capacity, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    begin, last = tl.load(start_ptr + req), tl.load(last_ptr + req)
    if begin >= 0 and last >= begin and last < capacity:
        for offset in range(begin, last + 1, BLOCK):
            rows = offset + tl.arange(0, BLOCK)
            tl.store(mask_ptr + rows, 1, mask=rows <= last)


class ResidentTerminalMTP(GlmTerminalMTP):
    """Update the fixed native draft mask before entering each prefill graph."""

    def __init__(self, config, device, observe_query, scoped):
        super().__init__(config, device, observe_query)
        self.kpool_valid_query_rows = torch.ones_like(
            self.input_buffers.positions, dtype=torch.bool
        )
        self._scoped_kpool = scoped
        self._kpool_rows_scoped = False

    def on_prefill_begin(self, num_reqs):
        self._kpool_rows_scoped = self._scoped_kpool()
        if self._kpool_rows_scoped:
            if num_reqs != 1:
                raise ValueError("Resident terminal draft requires one native request")
            mask = self.kpool_valid_query_rows
            mask.zero_()
            _mark_draft_rows[(num_reqs,)](
                self.input_buffers.query_start_loc,
                self.last_token_indices,
                mask,
                mask.numel(),
                BLOCK=128,
            )
        super().on_prefill_begin(num_reqs)

    def reset_kpool_rows(self):
        if self._kpool_rows_scoped:
            self.kpool_valid_query_rows.fill_(True)
            self._kpool_rows_scoped = False

    def on_prefill_end(self, num_reqs):
        try:
            super().on_prefill_end(num_reqs)
        finally:
            self.reset_kpool_rows()


@dataclass(frozen=True)
class NativeKpoolRows:
    layer: str
    block_id: int
    positions: tuple[int, ...]


class ResidentKpoolWitness:
    """Enroll actual owning layers before capture and consume only fresh stamps."""

    def __init__(self, runner, draft_mask):
        parallel = runner.vllm_config.parallel_config
        cache_config = runner.kv_cache_config
        context = runner.compilation_config.static_forward_context
        groups = {}
        draft = []
        layers = {}
        if (
            parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 4
            or parallel.data_parallel_rank != parallel.data_parallel_index
            or cache_config.host_group_ids
        ):
            raise ValueError("KPool witness requires the resident native DP owner")

        for group_id, group in enumerate(cache_config.kv_cache_groups):
            for name in group.layer_names:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[name]
                if not isinstance(spec, CircularBufferSpec):
                    continue
                layer = context[name]
                if (
                    not isinstance(layer, Glm5NextTailCache)
                    or name in layers
                    or group.host_resident
                    or not group.enable_kv_transfer
                    or spec.block_size != 8
                    or spec.dcp_sharded
                ):
                    raise ValueError("KPool witness does not own the exact native tail")
                cache = layer.kv_cache
                if (
                    layer.kpool_write_positions is not None
                    or layer.kpool_valid_query_rows is not None
                    or cache.ndim != 4
                    or cache.shape[1:] != (2, 8, 128)
                    or cache.dtype is not torch.bfloat16
                    or cache.device != draft_mask.device
                ):
                    raise ValueError("KPool witness requires unbound native ring views")
                layers[name] = layer
                groups[name] = group_id
                if spec.is_draft or getattr(layer, "is_draft_layer", False):
                    draft.append(layer)

        if (
            len(layers) != 12
            or len(draft) != 1
            or len({layer.kv_cache.data_ptr() for layer in layers.values()})
            != len(layers)
            or draft_mask.ndim != 1
            or draft_mask.dtype is not torch.bool
            or not draft_mask.is_contiguous()
            or not draft_mask.numel()
        ):
            raise ValueError("KPool witness requires all 11 target rings and one draft")
        stamps = {
            name: torch.full(
                (layer.kv_cache.shape[0], 8),
                -1,
                dtype=torch.int32,
                device=layer.kv_cache.device,
            )
            for name, layer in layers.items()
        }
        try:
            for name, layer in layers.items():
                layer.bind_kpool_write_positions(stamps[name])
            draft[0].bind_kpool_valid_query_rows(draft_mask)
        except BaseException:
            # A startup failure may revert only our own newly attached buffers.
            # After construction these addresses belong to captured graphs.
            for name, layer in layers.items():
                if layer.kpool_write_positions is stamps[name]:
                    layer.kpool_write_positions = None
            if draft[0].kpool_valid_query_rows is draft_mask:
                draft[0].kpool_valid_query_rows = None
            raise
        self._stamps = stamps
        self._groups = groups
        self._active = None
        self._started = False
        self._invalid = False

    @property
    def can_capture(self) -> bool:
        return self._active is not None and self._started and not self._invalid

    def begin(self, identity: TerminalTransferIdentity):
        if type(identity) is not TerminalTransferIdentity or self._active is not None:
            raise ValueError("KPool witness already belongs to another native request")
        self._active = identity
        self._started = False
        self._invalid = False

    def before_step(self, output: SchedulerOutput):
        if self._active is None:
            return
        if not isinstance(output, SchedulerOutput):
            raise TypeError("KPool witness requires the real native scheduled step")
        key = self._active.request_id
        if key in output.finished_req_ids or key in (output.preempted_req_ids or ()):
            self._invalid = True
        if key not in output.num_scheduled_tokens or self._invalid:
            return
        if len(output.num_scheduled_tokens) != 1:
            self._invalid = True
            return
        if not self._started:
            # On the same native stream, just before this request's first
            # execution. Writes from an intervening ordinary request cannot
            # satisfy this request's same-position proof after block reuse.
            for stamps in self._stamps.values():
                stamps.fill_(-1)
            self._started = True

    def drop(self, identity: TerminalTransferIdentity):
        if self._active is None or self._active != identity:
            return False
        self._active = None
        return True

    def record_accepted(self, lease: TerminalPinLease) -> tuple[NativeKpoolRows, ...]:
        """Called only after the matching native sampler fence has completed."""
        if (
            type(lease) is not TerminalPinLease
            or self._active != lease.identity
            or not self.can_capture
        ):
            raise ValueError("KPool witness lacks the fresh native epoch and step")
        stop = lease.requested_common_tokens
        start = stop - stop % 4
        expected = tuple(range(start, stop))
        ring_offset = start % 8
        result = []
        for name, stamps in self._stamps.items():
            group_id = self._groups[name]
            if group_id >= len(lease.groups):
                raise ValueError("KPool native lease omitted a tail group")
            group = lease.groups[group_id]
            if (
                group.group_id != group_id
                or group.location != "device"
                or name not in group.layer_names
                or len(group.block_ids) != 1
                or not 0 < group.block_ids[0] < stamps.shape[0]
            ):
                raise ValueError(
                    "KPool witness does not match the native lease's tail block"
                )
            (block,) = group.block_ids
            if expected:
                observed = tuple(
                    stamps[block, ring_offset : ring_offset + len(expected)].tolist()
                )
                if expected != observed:
                    raise ValueError("KPool tail has stale or missing native writes")
            result.append(NativeKpoolRows(name, block, expected))
        return tuple(result)
