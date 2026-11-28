# SPDX-License-Identifier: Apache-2.0
"""Keep the native resident P prefix and COW only those MLA/Indexer rows."""

from dataclasses import dataclass
from time import monotonic_ns

from kitepond.models.glm5next.cold_restore import _indexer_rows
from kitepond.models.glm5next.import_recipe import ROW_WIDTHS, part_identity
from kitepond.models.glm5next.layout import CacheRole, Glm5NextPDLayout


@dataclass(frozen=True)
class GlmResidentTpPrefix:
    identity: Glm5NextPDLayout
    block_ids: tuple[tuple[int, ...], ...]
    prefix_sha256: str
    expires_ns: int


class NativeTpPrefixHold:
    """Hold native BlockPool references until all rank COW reads have fenced."""

    def __init__(self, manager, request_id, layout, prefix_sha256, expires_ns):
        config = manager.kv_cache_config
        groups = manager.get_blocks(request_id).blocks
        if (
            config.host_group_ids
            or layout.target_valid_tokens != 4096
            or layout.draft_valid_tokens != 4096
            or expires_ns <= monotonic_ns()
            or tuple(config.transfer_group_ids) != tuple(range(len(groups)))
        ):
            raise ValueError(
                "Mixed P retained prefix needs its exact native resident groups"
            )
        pool = manager.block_pool
        unique = {}
        for group in groups:
            if not group:
                raise ValueError("Mixed P prefix cannot retain an empty native group")
            for page in group:
                if page.is_null:
                    continue
                if page.ref_cnt <= 0 or pool.blocks[page.block_id] is not page:
                    raise ValueError(
                        "Mixed P prefix is no longer held by its original native owner"
                    )
                unique[page.block_id] = page
        if not unique:
            raise ValueError("Mixed P prefix has no live native pages")
        self.prefix = GlmResidentTpPrefix(
            layout,
            tuple(tuple(page.block_id for page in group) for group in groups),
            prefix_sha256,
            expires_ns,
        )
        self.pool = pool
        self.pages = tuple(unique.values())
        pool.touch(self.pages)

    def release(self):
        self.pool.free_blocks(reversed(self.pages))
        self.pages = ()


def copy_native_tp_prefix(old, destination) -> int:
    """Use the native owning CUDA stream and preserve every byte of the old table."""
    if (
        old.rank != destination.rank
        or old.layout.target_valid_tokens != 4096
        or destination.layout.target_valid_tokens < 4096
        or (old.layout.model_fingerprint, old.layout.config_fingerprint)
        != (destination.layout.model_fingerprint, destination.layout.config_fingerprint)
    ):
        raise ValueError("Mixed P prefix COW does not match the imported native layout")
    bytes_copied = 0
    for part in old.manifest():
        role = part_identity(part.role).cache_role
        if role not in ROW_WIDTHS:
            continue
        source, source_indices = old._select(part)
        target, target_indices = destination._select(part)
        if source.tensor is not target.tensor or set(source.block_ids) & set(
            target.block_ids
        ):
            raise ValueError("Mixed P prefix COW requires disjoint native block tables")
        if role is CacheRole.INDEXER:
            old_blocks, _, old_rows = source_indices
            new_blocks, _, new_rows = target_indices
            old_keys, old_scales, old_indices = _indexer_rows(
                source, old_blocks, old_rows
            )
            new_keys, new_scales, new_indices = _indexer_rows(
                target, new_blocks, new_rows
            )
            new_keys[new_indices] = old_keys[old_indices]
            new_scales[new_indices] = old_scales[old_indices]
        else:
            target.tensor[target_indices] = source.tensor[source_indices]
        bytes_copied += part.nbytes
    if bytes_copied == 0:
        raise ValueError("Mixed P prefix COW has no device rows")
    return bytes_copied
