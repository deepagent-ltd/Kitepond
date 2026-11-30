# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native device-page identity shared by the mixed P scheduler and worker."""

from dataclasses import asdict, dataclass

from kitepond.core.readiness import ReadyAttempt
from kitepond.integrations.mooncake.live_receive import RankWindowAttempt
from kitepond.integrations.mooncake.window import manifest_digest

from .terminal_checkpoint import TerminalCacheGroup


@dataclass(frozen=True)
class MixedPrefillReservation:
    request_id: str
    engine_id: str
    boot_id: str
    owner: int
    source_lease_sha256: str
    boundary: int
    groups: tuple[TerminalCacheGroup, ...]
    forward_attempt: ReadyAttempt

    @property
    def sha256(self) -> str:
        return manifest_digest(asdict(self))


@dataclass(frozen=True)
class MixedPrefillNeverOpened:
    """The owning P worker's proof that no native write was started."""

    request_id: str
    reservation_sha256: str
    permit_sha256: str


@dataclass(frozen=True)
class DecodeTerminalRankUnopened:
    """A local D rank closed before registering any writer to the P destination."""

    attempt: RankWindowAttempt
    receiver: MixedPrefillNeverOpened
