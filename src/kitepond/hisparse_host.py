# SPDX-License-Identifier: Apache-2.0
"""Provide exclusive, page-aligned host backing for single-node HiSparse."""

from __future__ import annotations

import fcntl
import json
import logging
import mmap
import os
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from vllm.v1.hisparse.runtime import HiSparseHostMemoryLease

POLICY_ENV = "KITEPOND_HISPARSE_HOST_POOL_POLICY"
DP_SIZE = 8
logger = logging.getLogger(__name__)


def read_policy(path: Path, *, num_ranks: int = DP_SIZE) -> tuple[Path, int, int]:
    """Resolve one policy file and validate its per-rank and aggregate budgets."""
    if type(num_ranks) is not int or num_ranks < 1:
        raise ValueError("HiSparse host policy needs a positive rank count")
    path = path.resolve(strict=True)
    with path.open(encoding="utf-8") as file:
        budgets = json.load(file)
    if not isinstance(budgets, dict) or budgets.keys() != {
        "rank_bytes",
        "total_bytes",
    }:
        raise ValueError("HiSparse host policy requires rank_bytes and total_bytes")

    rank_bytes = budgets["rank_bytes"]
    total_bytes = budgets["total_bytes"]
    if (
        type(rank_bytes) is not int
        or rank_bytes < mmap.PAGESIZE
        or rank_bytes % mmap.PAGESIZE
        or type(total_bytes) is not int
        or num_ranks * rank_bytes > total_bytes
    ):
        raise ValueError(
            f"{num_ranks} page-aligned rank_bytes budgets must fit in total_bytes"
        )
    return path, rank_bytes, total_bytes


def _unlock_rank(fds: list[int]) -> None:
    for fd in reversed(fds):
        os.close(fd)


def _reserve_rank(path: Path, rank: int) -> list[int]:
    # All providers using one policy share the same rank slots.
    fds: list[int] = []
    try:
        for suffix in (f"rank{rank}", f"dcp-rank{rank}"):
            lock_path = path.with_name(f"{path.name}.{suffix}.lock")
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            fds.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        _unlock_rank(fds)
        raise
    return fds


def _acquire_rank_backing(
    *,
    instance_id: str,
    rank: int,
    size: int,
    policy_env: str,
    owner: str,
    num_ranks: int = DP_SIZE,
    allocate: Callable[[int], mmap.mmap] | None = None,
) -> tuple[torch.Tensor, Callable[[], None]]:
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError(f"HiSparse {owner} backing requires a non-empty instance_id")

    value = os.environ.get(policy_env)
    if not value or not Path(value).is_absolute():
        raise ValueError(f"{policy_env} must name an absolute policy file")
    policy, rank_bytes, total_bytes = read_policy(Path(value), num_ranks=num_ranks)
    mapped = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    if mapped > rank_bytes:
        raise ValueError(
            f"HiSparse {owner} rank {rank} requested {mapped} mapped bytes "
            f"with a {rank_bytes}-byte rank budget"
        )

    import torch

    try:
        fds = _reserve_rank(policy, rank)
    except BlockingIOError as error:
        raise RuntimeError(
            f"HiSparse {owner} rank {rank} already holds a host lease"
        ) from error

    try:
        region: mmap.mmap | None = (
            allocate(mapped)
            if allocate is not None
            else mmap.mmap(-1, mapped, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        )
        backing = torch.frombuffer(region, dtype=torch.int8)
    except BaseException:
        _unlock_rank(fds)
        raise

    # Torch storage retains the mmap, so any live view also retains the locks.
    def release_rank() -> None:
        _unlock_rank(fds)
        logger.info(
            "HiSparse %s host backing released: instance=%s rank=%d mmap_bytes=%d",
            owner,
            instance_id,
            rank,
            mapped,
        )

    reservation = weakref.finalize(region, release_rank)
    reservation.atexit = False

    def release() -> None:
        nonlocal region
        region = None

    logger.info(
        "HiSparse %s host backing acquired: instance=%s rank=%d "
        "requested_bytes=%d mmap_bytes=%d rank_budget=%d total_budget=%d policy=%s",
        owner,
        instance_id,
        rank,
        size,
        mapped,
        rank_bytes,
        total_bytes,
        policy,
    )
    return backing, release


def acquire_peer_backing(
    *,
    instance_id: str,
    dp_rank: int,
    size_bytes: int,
    boot_id: str,
    layout_sha256: str,
    directory: Path,
    dp_size: int = DP_SIZE,
) -> tuple[torch.Tensor, Callable[..., bool], Callable[[], None]]:
    """Share one host tensor with read-only GLM peers on the same node.

    Call instead of acquire, before native registration. The returned functions
    serve one peer mapping request and retire the publisher respectively. Stop
    serving, drain all reads and unregister before retirement. Torch views
    retain the rank lock independently of the publisher. Pass the same dp_size
    for every owner using this policy.
    """
    from .models.glm5next.region_socket import RegionPublisher
    from .models.glm5next.shared_region import NativeHiSparseMemfdRegion

    _validate_dp(dp_rank, size_bytes, dp_size)
    publisher: RegionPublisher | None = None

    def allocate(nbytes: int) -> mmap.mmap:
        nonlocal publisher
        region = NativeHiSparseMemfdRegion.create(
            nbytes,
            authority_engine_id=instance_id,
            authority_boot_id=boot_id,
            source_rank=dp_rank,
            layout_sha256=layout_sha256,
            peer=True,
        )
        try:
            publisher = RegionPublisher(directory, region)
        except BaseException:
            region.close()
            raise
        return region.mapping

    try:
        backing, release = _acquire_rank_backing(
            instance_id=instance_id,
            rank=dp_rank,
            size=size_bytes,
            policy_env=POLICY_ENV,
            owner="DP",
            num_ranks=dp_size,
            allocate=allocate,
        )
    except BaseException:
        if publisher is not None:
            try:
                publisher.close()
            finally:
                publisher.region.close()
        raise

    def serve_one(*, accept_timeout: float) -> bool:
        if publisher is None:
            raise RuntimeError("DP peer region retired")
        return publisher.serve_one(accept_timeout=accept_timeout)

    def retire() -> None:
        nonlocal publisher
        if publisher is None:
            return
        active, publisher = publisher, None
        try:
            active.close()
        finally:
            # Do not close the mmap while a native alias may still exist.
            os.close(active.region.fd)
            release()

    return backing, serve_one, retire


def _validate_dp(dp_rank: int, size_bytes: int, dp_size: int = DP_SIZE) -> None:
    if type(dp_size) is not int or dp_size < 1:
        raise ValueError("HiSparse host backing needs a positive DP size")
    if type(dp_rank) is not int or not 0 <= dp_rank < dp_size:
        raise ValueError(f"HiSparse host backing requires a DP rank in [0, {dp_size})")
    if type(size_bytes) is not int or size_bytes <= 0 or size_bytes % mmap.PAGESIZE:
        raise ValueError("HiSparse host backing size must be positive and page-aligned")


def acquire(
    *, instance_id: str, dp_rank: int, size_bytes: int
) -> HiSparseHostMemoryLease:
    """Reserve one RAM region in the configured DP8 deployment.

    vLLM registers the pages and calls release after unregistering them.
    A surviving tensor view keeps the reservation until its storage dies.
    """
    _validate_dp(dp_rank, size_bytes)

    from vllm.v1.hisparse.runtime import HiSparseHostMemoryLease

    backing, release = _acquire_rank_backing(
        instance_id=instance_id,
        rank=dp_rank,
        size=size_bytes,
        policy_env=POLICY_ENV,
        owner="DP",
    )
    return HiSparseHostMemoryLease(buffer=backing, release=release)
