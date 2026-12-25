# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct same-model prefix reuse between data-parallel replicas.

Only PeerPrefix records are shared. Their opaque identifiers are never page
addresses. The issuing scheduler validates a hit against its native cache at
acquisition time and keeps the read pinned until its local worker is done.
"""

from __future__ import annotations

import secrets
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from threading import get_ident

from kitepond.core.contracts import Wait
from kitepond.core.lookup import (
    MAX_CANDIDATES,
    NativeLookupCandidate,
    _match_candidates,
    prefix_token_sha256_many,
)


def _rank(value: int) -> bool:
    return type(value) is int and value >= 0


@dataclass(frozen=True)
class PeerPrefix:
    rank: int
    candidate: NativeLookupCandidate

    def __post_init__(self) -> None:
        if not _rank(self.rank) or type(self.candidate) is not NativeLookupCandidate:
            raise ValueError("Invalid prefix owner or native candidate")


def match_peer_prefixes(
    tokens: Sequence[int],
    offers: Sequence[PeerPrefix],
    *,
    namespace_sha256: str,
    reader_rank: int,
    covered_tokens: int,
    max_tokens: int,
) -> tuple[PeerPrefix, ...]:
    """Find longer peer prefixes without choosing where to run the request.

    Pass only the prompt and the best independently verified local or terminal
    coverage. Multiple peers may offer the same boundary with different bytes.
    Preserve alternatives so an eviction between discovery and pin is a miss.
    """
    if (
        not _rank(reader_rank)
        or type(covered_tokens) is not int
        or type(max_tokens) is not int
        or not 0 <= covered_tokens <= len(tokens) <= max_tokens
    ):
        raise ValueError("Invalid reader or covered prefix")
    # A bounded directory per owner can yield more than MAX_CANDIDATES
    # across ranks. Match all distinct cuts in one pass over the prompt.
    eligible = {}
    for offer in offers:
        if type(offer) is not PeerPrefix:
            raise ValueError("Expected a peer prefix advertisement")
        c = offer.candidate
        if (
            offer.rank != reader_rank
            and c.ram_observed
            and c.boundary_tokens > covered_tokens
        ):
            eligible[offer] = c
    candidates, _ = _match_candidates(
        tokens, tuple(eligible.values()), namespace_sha256, len(tokens), max_tokens
    )
    matched = set(candidates)
    return tuple(
        sorted(
            (offer for offer, c in eligible.items() if c in matched),
            key=lambda h: (-h.candidate.boundary_tokens, h.rank),
        )
    )


@dataclass(frozen=True)
class NativePin:
    """One complete owner-validated read. Release runs on the scheduler thread."""

    source: object
    release: Callable[[], None]

    def __post_init__(self) -> None:
        if self.source is None or not callable(self.release):
            raise ValueError("Invalid native pin")


@dataclass(frozen=True, eq=False)
class PeerRead:
    """Transfer identity. Only the original object can settle a source pin."""

    offer: PeerPrefix
    reader_rank: int
    request_id: str
    local_tokens: int
    transfer_id: str = field(default_factory=lambda: secrets.token_hex(16))

    def __post_init__(self) -> None:
        if (
            type(self.offer) is not PeerPrefix
            or not _rank(self.reader_rank)
            or self.reader_rank == self.offer.rank
            or type(self.local_tokens) is not int
            or not 0 <= self.local_tokens < self.offer.candidate.boundary_tokens
            or any(
                type(v) is not str or not v for v in (self.request_id, self.transfer_id)
            )
        ):
            raise ValueError("Invalid peer read identity or prefix extent")

    def matches(
        self,
        tokens: Sequence[int],
        *,
        namespace_sha256: str,
        reader_rank: int,
        request_id: str,
        local_tokens: int,
        max_tokens: int,
    ) -> bool:
        """Revalidate the receiving request before binding any writable pages."""
        return (
            self.reader_rank == reader_rank
            and self.request_id == request_id
            and self.local_tokens == local_tokens
            and bool(
                match_peer_prefixes(
                    tokens,
                    (self.offer,),
                    namespace_sha256=namespace_sha256,
                    reader_rank=reader_rank,
                    covered_tokens=local_tokens,
                    max_tokens=max_tokens,
                )
            )
        )


class PeerReceive:
    """Require one local completion per expected part before reporting a hit.

    Derive the expected byte counts from the destination layout. A worker can
    batch multiple parts into one local event. Only acknowledge a part after
    all its bytes have landed. Cancellation never releases a native allocation.
    """

    def __init__(self, read: PeerRead, expected: Mapping[Hashable, int]):
        if not isinstance(read, PeerRead):
            raise TypeError("Expected a verified peer read")
        if not expected or any(type(n) is not int or n < 1 for n in expected.values()):
            raise ValueError("Expected non-empty peer payloads")
        self._read = read
        self._remaining = dict(expected)
        self._closed = False

    def complete(self, transfer_id: str, part: Hashable, nbytes: int) -> None:
        if transfer_id != self._read.transfer_id or self._closed:
            raise ValueError("Stale peer completion")
        if type(nbytes) is not int or self._remaining.get(part) != nbytes:
            self.cancel()
            raise ValueError("Unexpected, short or duplicate peer payload")
        del self._remaining[part]

    def finish(self) -> int:
        """Return the verified external suffix exactly once, in tokens."""
        if self._closed or self._remaining:
            raise ValueError("Unsettled or inactive peer transfer")
        self._closed = True
        return self._read.offer.candidate.boundary_tokens - self._read.local_tokens

    def cancel(self) -> None:
        self._closed = True
        self._remaining.clear()


@dataclass
class _Pending:
    pin: NativePin
    drained: Callable[[], bool] | None = None
    withdrawn: bool = False


class PeerPrefixDirectory:
    """Bounded hints and pinned reads for a single scheduler incarnation.

    The model supplies the confirmed checkpoint boundaries and lightweight
    handles. Its pin callback resolves all required groups or returns None
    for stale metadata. Return Wait under temporary pressure. Both outcomes
    must leave no native references. Publication stores no KV payload.
    """

    def __init__(
        self,
        rank: int,
        pin: Callable[[object, int, int], NativePin | Wait | None],
        *,
        max_tokens: int,
        max_entries: int = MAX_CANDIDATES,
        max_reads: int = 64,
    ):
        if (
            not _rank(rank)
            or not callable(pin)
            or type(max_tokens) is not int
            or max_tokens <= 0
            or type(max_entries) is not int
            or not 1 <= max_entries <= MAX_CANDIDATES
            or type(max_reads) is not int
            or max_reads < 1
        ):
            raise ValueError("Invalid rank, pin callback or capacity")
        self.rank = rank
        self._pin = pin
        self._max_tokens = max_tokens
        self._max_entries = max_entries
        self._max_reads = max_reads
        self._thread = get_ident()
        self._entries: OrderedDict[str, tuple[PeerPrefix, object]] = OrderedDict()
        self._reads: dict[PeerRead, _Pending] = {}

    def _check_thread(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError("Peer reads belong to the source scheduler")

    def publish(
        self,
        tokens: Sequence[int],
        handles: Mapping[int, object],
        *,
        namespace_sha256: str,
    ) -> tuple[PeerPrefix, ...]:
        """Offer committed checkpoints after the native write fence."""
        self._check_thread()
        if (
            len(tokens) > self._max_tokens
            or len(handles) > self._max_entries
            or any(
                type(end) is not int or not 0 < end < len(tokens) or handle is None
                for end, handle in handles.items()
            )
        ):
            raise ValueError("Invalid peer checkpoint or missing next token")
        hashes = prefix_token_sha256_many(
            tokens, tuple(handles), max_tokens=self._max_tokens
        )
        # Refresh the native handle for identical content without forcing
        # retries of outstanding lookups or crowding out other sessions.
        previous = {
            (c.boundary_tokens, c.prefix_token_sha256, c.lookahead_token_id): key
            for key, (offer, _) in self._entries.items()
            if (c := offer.candidate).cache_namespace_sha256 == namespace_sha256
        }
        offers = tuple(
            PeerPrefix(
                self.rank,
                NativeLookupCandidate(
                    entry_id=previous.get((end, hashes.digests[end], tokens[end]))
                    or secrets.token_hex(32),
                    boundary_tokens=end,
                    prefix_token_sha256=hashes.digests[end],
                    lookahead_token_id=tokens[end],
                    cache_namespace_sha256=namespace_sha256,
                    ram_observed=True,
                ),
            )
            for end in handles
        )
        for offer in offers:
            c = offer.candidate
            self._entries[c.entry_id] = offer, handles[c.boundary_tokens]
            self._entries.move_to_end(c.entry_id)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return offers

    def withdraw_if(self, expired: Callable[[object, int], bool]) -> int:
        """Forget unbacked hints without touching already granted reads."""
        self._check_thread()
        stale = [
            key
            for key, (offer, handle) in self._entries.items()
            if expired(handle, offer.candidate.boundary_tokens)
        ]
        for key in stale:
            del self._entries[key]
        return len(stale)

    def offers(self) -> tuple[PeerPrefix, ...]:
        self._check_thread()
        return tuple(offer for offer, _ in self._entries.values())

    def acquire(
        self,
        offer: PeerPrefix,
        *,
        reader_rank: int,
        request_id: str,
        local_tokens: int,
    ) -> PeerRead | None:
        """Pin a matched hint on its original owner, never on the gateway."""
        self._check_thread()
        if type(offer) is not PeerPrefix:
            raise ValueError("Expected a peer prefix advertisement")
        c = offer.candidate
        entry = self._entries.get(c.entry_id)
        if (
            entry is None
            or entry[0] != offer
            or not _rank(reader_rank)
            or reader_rank == self.rank
            or type(request_id) is not str
            or not request_id
            or type(local_tokens) is not int
            or not 0 <= local_tokens < c.boundary_tokens
            or len(self._reads) >= self._max_reads
            or any(
                r.reader_rank == reader_rank and r.request_id == request_id
                for r in self._reads
            )
        ):
            return None
        read = PeerRead(offer, reader_rank, request_id, local_tokens)
        pin = self._pin(entry[1], local_tokens, c.boundary_tokens)
        if isinstance(pin, Wait):
            return None
        if pin is None:
            if self._entries.get(c.entry_id) is entry:
                del self._entries[c.entry_id]
            return None
        if not isinstance(pin, NativePin):
            raise TypeError("Expected a native pin, Wait or None")
        # A synchronous allocator callback may have invalidated this offer.
        if self._entries.get(c.entry_id) is not entry:
            pin.release()
            return None
        self._entries.move_to_end(c.entry_id)
        self._reads[read] = _Pending(pin)
        return read

    def dispatch(self, read: PeerRead, *, drained: Callable[[], bool]) -> object:
        """Expose source pages only after registering a local completion fence."""
        self._check_thread()
        pending = self._reads.get(read)
        if (
            pending is None
            or pending.withdrawn
            or pending.drained is not None
            or not callable(drained)
        ):
            raise ValueError("Unknown, withdrawn or already dispatched peer read")
        pending.drained = drained
        return pending.pin.source

    def retire(self, read: PeerRead) -> bool:
        """Return an unused offer or drain a dispatched read, even on cancel."""
        self._check_thread()
        pending = self._reads.get(read)
        if pending is None:
            raise ValueError("Unknown peer read")
        if pending.drained is not None and pending.drained() is not True:
            return False
        self._reads.pop(read).pin.release()
        return True

    def reset(self) -> bool:
        """Withdraw all advertisements. Active transfers still own their pins."""
        self._check_thread()
        self._entries.clear()
        for pending in self._reads.values():
            pending.withdrawn = True
        return not self._reads
