# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json

import pytest

from kitepond.core.lookup import (
    MAX_CANDIDATES,
    NativeLookupCandidate,
    match_prefix_candidates,
    prefix_token_sha256_many,
)
from kitepond.core.peer_prefix import PeerPrefix, match_peer_prefixes


def _hash(tokens):
    return hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode()
    ).hexdigest()


def test_many_exact_prefix_hashes_share_a_single_bounded_pass():
    tokens = list(range(14_000))
    boundaries = [13, 4097, 5000, 9810, 13]
    result = prefix_token_sha256_many(tokens, boundaries, max_tokens=14_000)
    assert result.processed_tokens == max(boundaries)
    assert result.largest_chunk == 4096
    assert result.digests == {i: _hash(tokens[:i]) for i in set(boundaries)}


def test_ns_boundary_and_next_token_required_even_when_cache_looks_resident():
    tokens = list(range(20))
    ns = "a" * 64
    candidates = [
        NativeLookupCandidate("0" * 64, 11, _hash(tokens[:11]), 11, ns, False),
        NativeLookupCandidate("1" * 64, 11, _hash(tokens[:11]), 11, ns, True),
        NativeLookupCandidate("2" * 64, 14, _hash(tokens[:14]), 14, "b" * 64, True),
        NativeLookupCandidate("3" * 64, 15, _hash(tokens[:15]), 16, ns, True),
        NativeLookupCandidate("4" * 64, 18, _hash(tokens[:18]), 18, ns, False),
        NativeLookupCandidate("5" * 64, 12, _hash(tokens[:11]), 12, ns, True),
    ]
    result = match_prefix_candidates(
        tokens, candidates, namespace_sha256=ns, prompt_tokens=18, max_tokens=18
    )
    assert result.candidates == (candidates[1], candidates[0])
    assert result.hashes.processed_tokens == 12


def test_peer_candidates_preserve_backup_owners_but_never_displace_a_local_hit():
    tokens = list(range(25))
    ns = "a" * 64

    def offer(rank, end, *, prefix=tokens, space=ns, extra=0, resident=True):
        return PeerPrefix(
            rank,
            NativeLookupCandidate(
                f"{rank:064x}", end, _hash(prefix[:end]), end + extra, space, resident
            ),
        )

    rows = (
        offer(1, 23),  # already local
        offer(2, 22, space="b" * 64),
        offer(3, 21, extra=1),
        offer(4, 20, prefix=list(reversed(tokens))),
        offer(5, 20),
        offer(6, 16),
        offer(7, 20),
        offer(8, 14),  # already covered by a verified terminal
        offer(9, 24, resident=False),
    )
    hits = match_peer_prefixes(
        tokens,
        rows,
        namespace_sha256=ns,
        reader_rank=1,
        covered_tokens=14,
        max_tokens=25,
    )
    assert hits == (rows[4], rows[6], rows[5])


def test_empty_peer_prompt_cannot_borrow_a_checkpoint():
    assert not match_peer_prefixes(
        [], [], namespace_sha256="b" * 64, reader_rank=0, covered_tokens=0, max_tokens=1
    )
    with pytest.raises(ValueError):
        match_prefix_candidates(
            [], [], namespace_sha256="b" * 64, prompt_tokens=0, max_tokens=1
        )


def test_peers_share_one_prompt_pass_even_across_full_owner_directories():
    class Prompt(list):
        scanned = 0

        def __getitem__(self, index):
            result = super().__getitem__(index)
            if isinstance(index, slice):
                self.scanned += len(result)
            return result

    tokens = list(range(MAX_CANDIDATES + 13))
    ns = "b" * 64
    rows = [
        PeerPrefix(
            i % 2,
            NativeLookupCandidate(f"{i:064x}", i, _hash(tokens[:i]), i, ns, True),
        )
        for i in range(1, len(tokens))
    ]
    prompt = Prompt(tokens)
    hits = match_peer_prefixes(
        prompt,
        rows,
        namespace_sha256=ns,
        reader_rank=2,
        covered_tokens=0,
        max_tokens=len(tokens),
    )
    assert hits == tuple(reversed(rows))
    assert prompt.scanned == len(tokens) - 1
    with pytest.raises(ValueError):
        match_prefix_candidates(
            tokens,
            [row.candidate for row in rows],
            namespace_sha256=ns,
            prompt_tokens=len(tokens),
            max_tokens=len(tokens),
        )
