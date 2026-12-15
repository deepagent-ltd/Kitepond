# SPDX-License-Identifier: Apache-2.0
"""DCP row ranges used by the shared vLLM worker and model adapters."""

import pytest
from vllm.v1.hisparse.types import SparseKVRowMirror

from kitepond.integrations.vllm.hisparse_mirror import localize_row_mirrors


@pytest.mark.parametrize("size,interleave", [(1, 1), (4, 1), (4, 4), (8, 4)])
def test_local_ranges_cover_exactly_the_owned_rows(size, interleave):
    block = 16
    span = block * size
    for start in (0, 1, interleave, span - 1):
        for stop in {start + 1, min(start + 2 * interleave, span), span}:
            mirror = SparseKVRowMirror(
                (2 * span + start, 3 * span + start), span + start, stop - start
            )
            for rank in range(size):
                result = localize_row_mirrors(
                    (mirror,), block_size=block, dcp_size=size,
                    dcp_rank=rank, interleave=interleave,
                )
                owned = [i for i in range(span) if i // interleave % size == rank]
                offsets = [i for i, row in enumerate(owned) if start <= row < stop]
                if not offsets:
                    assert not result
                    continue
                first = offsets[0]
                assert result == (SparseKVRowMirror(
                    (2 * block + first, 3 * block + first), block + first, len(offsets)
                ),)


def test_zero_based_private_views_do_not_relax_native_page_checks():
    geometry = {"block_size": 16, "dcp_size": 4, "dcp_rank": 0, "interleave": 4}
    for source, destination in ((0, 64), (64, 0)):
        mirrors = (SparseKVRowMirror((source,), destination, 4),)
        with pytest.raises(ValueError):
            localize_row_mirrors(mirrors, **geometry)
        assert localize_row_mirrors(mirrors, allow_page_zero=True, **geometry) == (
            SparseKVRowMirror((source // 4,), destination // 4, 4),
        )


@pytest.mark.parametrize("source,destination,rows", [(65, 64, 2), (127, 127, 2), (64, 64, 0)])
def test_invalid_mirrors_are_rejected_even_on_a_rank_with_no_rows(source, destination, rows):
    with pytest.raises(ValueError):
        localize_row_mirrors(
            (SparseKVRowMirror((source,), destination, rows),),
            block_size=16, dcp_size=4, dcp_rank=3, interleave=4,
        )
