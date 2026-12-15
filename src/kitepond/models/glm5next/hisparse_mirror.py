# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Address contracts for private interleave-4 HiSparse DCP shards."""

from vllm.v1.hisparse.types import SparseKVRowMirror

from kitepond.integrations.vllm.hisparse_mirror import (
    localize_row_mirrors as _localize_row_mirrors,
)


def localize_row_mirrors(
    mirrors: tuple[SparseKVRowMirror, ...],
    *,
    block_size: int,
    dcp_world_size: int,
    dcp_rank: int,
) -> tuple[SparseKVRowMirror, ...]:
    """Convert scheduler global-page envelopes to one rank's physical rows.

    Source and destination page ids are preserved. The scheduler numbers a
    physical B-row page over B*DCP logical tokens; DMA numbers its local B rows.
    Selecting this rank's interleaved rows makes each interval local-contiguous.
    """
    if dcp_world_size == 1:
        if dcp_rank != 0:
            raise ValueError("DCP1 has only rank zero.")
        return mirrors
    if (
        dcp_world_size != 4
        or not 0 <= dcp_rank < 4
        or block_size <= 0
        or block_size % 4
    ):
        raise ValueError("HiSparse row mirrors require DCP4 and interleave-4 pages.")
    return _localize_row_mirrors(
        mirrors,
        block_size=block_size,
        dcp_size=dcp_world_size,
        dcp_rank=dcp_rank,
        interleave=4,
        allow_page_zero=True,
    )
