# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map logical HiSparse DMA intervals to one DCP rank's physical rows."""

from vllm.v1.hisparse.types import SparseKVRowMirror


def dcp_prefix_rows(offset: int, dcp_size: int, dcp_rank: int, interleave: int) -> int:
    """Count rows owned by this rank in the half-open interval [0, offset)."""
    stripes, remainder = divmod(offset, interleave * dcp_size)
    return stripes * interleave + min(
        max(remainder - dcp_rank * interleave, 0), interleave
    )


def localize_row_mirrors(
    mirrors: tuple[SparseKVRowMirror, ...],
    *,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    interleave: int,
    allow_page_zero: bool = False,
) -> tuple[SparseKVRowMirror, ...]:
    """Keep page IDs while translating row offsets from logical to local pages."""
    if (
        not 0 <= dcp_rank < dcp_size
        or interleave <= 0
        or block_size <= 0
        or block_size % interleave
    ):
        raise ValueError("Invalid HiSparse DCP mirror geometry.")
    span = block_size * dcp_size
    # The native block pool reserves page zero. Private views are zero-based.
    first_page = 0 if allow_page_zero else 1
    localized = []
    for mirror in mirrors:
        destination_page, offset = divmod(mirror.destination_start, span)
        end = offset + mirror.num_rows
        if destination_page < first_page or mirror.num_rows <= 0 or end > span:
            raise ValueError("Invalid HiSparse mirror destination or logical page span.")

        source_pages = []
        for start in mirror.source_starts:
            source_page, source_offset = divmod(start, span)
            if source_page < first_page or source_offset != offset:
                raise ValueError("Invalid HiSparse DCP mirror source span.")
            source_pages.append(source_page)

        begin = dcp_prefix_rows(offset, dcp_size, dcp_rank, interleave)
        count = dcp_prefix_rows(end, dcp_size, dcp_rank, interleave) - begin
        if count:
            localized.append(
                SparseKVRowMirror(
                    source_starts=tuple(page * block_size + begin for page in source_pages),
                    destination_start=destination_page * block_size + begin,
                    num_rows=count,
                )
            )
    return tuple(localized)
