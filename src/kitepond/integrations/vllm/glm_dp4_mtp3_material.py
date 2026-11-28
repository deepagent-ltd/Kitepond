# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical resident MTP3 state spans for one GLM native owner."""

from collections.abc import Mapping
from math import prod

import torch

from vllm.v1.kv_cache_interface import CircularBufferSpec, MambaSpec


def mtp3_kda_state_parts(cache, spec, blocks, *, accepted_row=0, selector=None):
    """Export the accepted conv history and recurrent page, or receive in slot 0."""
    if (
        not isinstance(spec, MambaSpec)
        or spec.num_speculative_blocks != 3
        or len(spec.shapes) != 2
        or len(spec.shapes[0]) != 2
        or spec.shapes[0][0] != 6
        or tuple(spec.dtypes) != (torch.bfloat16, torch.float32)
        or not 0 <= accepted_row < 4
        or len(blocks) != 4
        or len(set(blocks)) != 4
        or any(type(block) is not int or not 0 < block < len(cache) for block in blocks)
    ):
        raise ValueError("Resident MTP3 KDA geometry differs from its native plan")
    if selector is None:
        if accepted_row != 0:
            raise ValueError(
                "Resident MTP3 destination must begin in canonical slot zero"
            )
        conv_block = recurrent_block = blocks[0]
    else:
        if not isinstance(selector, Mapping):
            raise ValueError("Resident MTP3 source needs the native KDA selector")
        if set(selector) == {"spec_state_indices_tensor"}:
            [selected] = selector["spec_state_indices_tensor"]
            if tuple(selected) != blocks:
                raise ValueError(
                    "Resident MTP3 native speculative KDA slots differ from the pin"
                )
            conv_block, recurrent_block = selected[0], selected[accepted_row]
        elif set(selector) == {"non_spec_state_indices_tensor"} and accepted_row == 0:
            [selected] = selector["non_spec_state_indices_tensor"]
            if selected != blocks[0]:
                raise ValueError(
                    "Resident MTP3 native base KDA slot differs from the pin"
                )
            conv_block = recurrent_block = selected
        else:
            raise ValueError("Resident MTP3 source did not prove the accepted KDA slot")

    pages = [cache[block] for block in (conv_block, recurrent_block)]
    if any(
        page.dtype not in (torch.int8, torch.uint8)
        or page.shape != (1, 1, spec.state_content_size_bytes)
        or not page.is_contiguous()
        or page.storage_offset() % spec.state_alignment
        for page in pages
    ):
        raise ValueError("Resident MTP3 KDA source is not a valid packed native page")
    conv_bytes = prod(spec.shapes[0]) * spec.dtypes[0].itemsize
    recurrent_bytes = prod(spec.shapes[1]) * spec.dtypes[1].itemsize
    recurrent_start = (
        (conv_bytes + spec.state_alignment - 1)
        // spec.state_alignment
        * spec.state_alignment
    )
    if recurrent_start + recurrent_bytes > spec.state_content_size_bytes:
        raise ValueError("Resident MTP3 KDA states overrun the packed page")

    conv = pages[0][0, 0, :conv_bytes].view(torch.bfloat16).view(spec.shapes[0])
    recurrent = pages[1][
        0, 0, recurrent_start : recurrent_start + recurrent_bytes
    ].view(torch.uint8)
    history = conv[accepted_row : accepted_row + 3].view(torch.uint8)
    scratch = conv[3:].view(torch.uint8) if selector is None else None
    return {"conv": history, "recurrent": recurrent}, scratch


def mtp3_tail_rows(cache, spec, block, boundary, *, write_positions=None):
    """Use physical ring placement at the accepted pool frontier (size 4, ring 8)."""
    if (
        not isinstance(spec, CircularBufferSpec)
        or spec.block_size != 8
        or cache.ndim != 4
        or cache.shape[1:] != (2, 8, 128)
        or cache.dtype != torch.bfloat16
        or type(block) is not int
        or not 0 < block < len(cache)
        or type(boundary) is not int
        or boundary <= 0
    ):
        raise ValueError("Resident MTP3 KPOOL tail differs from its native ring")
    end = boundary % 4
    first = boundary - end
    head = first % 8
    positions = tuple(range(first, boundary))
    if write_positions is not None and (
        len(write_positions) != 8
        or tuple(write_positions[head : head + end]) != positions
    ):
        raise ValueError(
            "Resident MTP3 KPOOL rows lack actual accepted write positions: "
            f"block={block} boundary={boundary} expected={positions} "
            f"ring={tuple(write_positions)}"
        )
    return cache[block, :, head : head + end].view(torch.uint8)
