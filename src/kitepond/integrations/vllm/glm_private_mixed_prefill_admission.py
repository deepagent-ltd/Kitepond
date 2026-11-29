# SPDX-License-Identifier: Apache-2.0
"""Track an authenticated mixed P continuation through the native allocator."""

from dataclasses import dataclass, replace
from threading import get_ident
from time import monotonic_ns

from kitepond.models.glm5next.frontier import digest as digest_tokens
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    KVCacheBlockCopy,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs
from vllm.v1.request import Request, RequestStatus
from vllm.v1.token_buffer import TokenBuffer

from .glm_cold_prefill_admission import ColdPrefillControl, ColdPrefillOffer, ColdPrefillPrompt
from .glm_cold_prefill_scheduler import _read_cold_prefill_key
from .glm_dp_prefill_views import native_kda_block_at_boundary
from .glm_k0_routes import LOCAL_KDA_ALIGNMENT, LOCAL_PREFIX_MIN_SUFFIX, GlmK0LocalPrefix
from .glm_mixed_prefill_lifetime import reserve_parked_mixed_prefill
from .glm_mixed_return_state import MixedPrefillReservation
from .glm_warm_control import GlmWarmControl
from .glm_warm_decode_scheduler import GlmPublishedTerminalSource


@dataclass
class _Admission:
    request: Request
    source: GlmPublishedTerminalSource | None
    offer: ColdPrefillOffer
    blocks: tuple | None = None
    reservation: MixedPrefillReservation | None = None
    arm_started: bool = False
    local_prefix: GlmK0LocalPrefix | None = None
    local_handles: tuple[KVCacheBlock, ...] = ()

    @property
    def deadline(self) -> int:
        deadline = self.offer.arm_deadline_ns
        if self.source is not None:
            deadline = min(deadline, self.source.lease.identity.deadline_monotonic_ns)
        return deadline

    @property
    def imported_tokens(self) -> int:
        return 0 if self.source is None else self.source.lease.requested_common_tokens


class EarlyMixedPrefillAdmission:
    def __init__(self, scheduler, role):
        if not role.is_owner:
            raise ValueError("Mixed P early allocation belongs to the actual P owner")
        self._scheduler = scheduler
        self._thread = get_ident()
        self._dp_owner = role.dp_rank
        self._producer = role.worker_engine_id, role.p_boot_id, role.dp_rank
        self._control = ColdPrefillControl(
            d_engine_id=role.d_engine_id, d_boot_id=role.d_boot_id,
            p_boot_id=role.p_boot_id, key=_read_cold_prefill_key(),
        )
        self._messages = GlmWarmControl(self._control, mixed_owner=(role.worker_engine_id, role.dp_rank))
        self._requests: dict[str, _Admission] = {}

    def _require_owner(self):
        if self._thread != get_ident():
            raise RuntimeError("Mixed P allocation belongs to its scheduler owner")

    def _require_fresh_request(self, request):
        self._require_owner()
        scheduler = self._scheduler
        if (
            type(request) is not Request
            or request.status is not RequestStatus.WAITING
            or request.request_id in scheduler.requests
            or request.request_id in self._requests
            or request.num_computed_tokens != 0
            or request.skip_reading_external_kv
            or request.resumable
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
            or type(request.prompt_token_ids) not in (list, TokenBuffer)
            or len(request.prompt_token_ids) != request.num_prompt_tokens
            or type(request.kv_transfer_params) is not dict
            or request.kv_transfer_params.keys() != {"transfer_id"}
        ):
            raise ValueError("Mixed P requires a fresh native raw-token request and private transfer")
        if len(self._requests) >= scheduler.scheduler_config.max_num_seqs:
            raise BufferError("Mixed P scheduler reached its signed admission limit")
    def _open_offer(self, request, envelope, epoch: int) -> ColdPrefillOffer:
        prompt = ColdPrefillPrompt.from_tokens(
            request.request_id, request.kv_transfer_params["transfer_id"],
            epoch, list(request.prompt_token_ids),
        )
        return self._control.open_offer(envelope, prompt)

    def authorize_cold(self, request, offer_wire):
        self._require_fresh_request(request)
        # The epoch is only a decoding hint until the entire offer verifies.
        body = offer_wire.get("body") if type(offer_wire) is dict else None
        raw_prompt = body.get("prompt") if type(body) is dict else None
        epoch = raw_prompt.get("epoch") if type(raw_prompt) is dict else None
        if type(epoch) is not int:
            raise ValueError("Cold first P requires a signed D offer and epoch")
        offer = self._open_offer(request, offer_wire, epoch)
        self._requests[request.request_id] = _Admission(request, None, offer)

    def authorize(self, request, source_wire, offer_wire):
        self._require_fresh_request(request)
        source = self._messages.open("source", source_wire)
        lease = source.lease
        identity = lease.identity
        tokens = list(request.prompt_token_ids)
        offer = self._open_offer(request, offer_wire, identity.epoch + 1)
        prompt = offer.prompt
        end = lease.requested_common_tokens
        if (
            (identity.source_engine_id, identity.source_boot_id) != self._control.d_identity
            or prompt.request_id == identity.request_id
            or prompt.transfer_id == identity.transfer_id
            or not 0 < end < offer.imported_tokens
            or digest_tokens(tokens[:end]) != lease.prefix_sha256
            or tokens[end] != lease.next_token_id
        ):
            raise ValueError("Mixed P signed source and forward grant changed the continuation frontier")
        # The verified D source owns this continuation. Keep its imported
        # prefix and later writes out of P's local APC namespace.
        request.cache_local_prefix = False
        self._requests[request.request_id] = _Admission(request, source, offer)

    def _find(self, request):
        self._require_owner()
        state = self._requests.get(request.request_id)
        if state is not None and state.request is not request:
            raise ValueError("Mixed P allocation changed the admitted Request instance")
        return state

    def waits_for_source(self, request):
        state = self._find(request)
        return state is not None and state.source is not None and state.reservation is None

    def local_prefix_lookup(self, request, result):
        state = self._find(request)
        if state is None:
            return result
        blocks, tokens, _, diverged = result
        state.local_prefix = None
        state.local_handles = ()
        if not tokens:
            return result
        manager = self._scheduler.kv_cache_manager
        if state.source is not None or not manager.prefix_cache_lookup_enabled(request):
            raise ValueError("Mixed P received an unexpected native local prefix hit")
        if (
            diverged
            or tokens % LOCAL_KDA_ALIGNMENT
            or tokens + LOCAL_PREFIX_MIN_SUFFIX > state.offer.imported_tokens
        ):
            return manager.empty_kv_cache_blocks, 0, 0, False

        if type(blocks) is not KVCacheBlocks:
            raise ValueError("Mixed P local prefix lacks native lookup pages")
        pages, handles = [], []
        has_kda = False
        for group_id, (group, selected) in enumerate(zip(
            manager.kv_cache_config.kv_cache_groups, blocks.blocks, strict=True,
        )):
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                specs = tuple(spec.kv_cache_specs.values())
                spec = specs[0] if specs and all(item == specs[0] for item in specs) else spec
            if not spec.prefix_cacheable:
                continue
            if isinstance(spec, MambaSpec):
                if spec.mamba_cache_mode != "align":
                    raise ValueError("Mixed P local prefix requires native aligned KDA")
                column = (tokens - 1) // spec.block_size
                native_kda_block_at_boundary(
                    spec, tuple(block.block_id for block in selected), tokens,
                )
                has_kda = True
            else:
                # The native manager has already selected the common prefix.
                # Its last covered physical page must still be retained.
                column = len(selected) - 1
            if not 0 <= column < len(selected):
                raise ValueError("Mixed P native local prefix omitted a cache group")
            handle = selected[column]
            if (
                handle.is_null or handle.block_hash is None
                or handle.pool is None or handle.pool() is not manager.block_pool
                or (isinstance(spec, MambaSpec) and handle.block_hash_num_tokens != tokens)
            ):
                raise ValueError("Mixed P local prefix page is not in the native cache pool")
            pages.append((group_id, column, handle.block_id))
            handles.append(handle)
        if not has_kda:
            raise ValueError("Mixed P local prefix lacks a native KDA checkpoint")
        state.local_prefix = GlmK0LocalPrefix(
            state.offer.attempt, self._producer, tokens, tuple(pages),
        )
        state.local_handles = tuple(handles)
        return result

    def fit_first_local_chunk(self, request, num_new_tokens: int) -> int:
        """Defer an undersized first local-prefix chunk before native allocation."""
        if 0 < num_new_tokens < LOCAL_PREFIX_MIN_SUFFIX:
            state = self._find(request)
            if state is not None and state.local_prefix is not None:
                return 0
        return num_new_tokens

    def first_local_prefix(self, request, native_request, copies=None):
        state = self._find(request)
        if state is None or state.local_prefix is None:
            return None
        prefix = state.local_prefix
        if (
            state.source is not None or state.deadline <= monotonic_ns()
            or self._scheduler.requests.get(request.request_id) is not request
        ):
            raise ValueError("Mixed P local prefix lost its signed native request")
        manager = self._scheduler.kv_cache_manager
        pool = manager.block_pool
        live = manager.get_blocks(request.request_id).blocks
        hash_index = prefix.tokens // pool.hash_block_size - 1
        if not 0 <= hash_index < len(request.block_hashes):
            raise ValueError("Mixed P local prefix lost its native request hash")
        request_hash = request.block_hashes[hash_index]
        pages, needed = [], []
        for (group, column, page), source in zip(
            prefix.held_pages, state.local_handles, strict=True,
        ):
            key = make_block_hash_with_group_id(request_hash, group)
            if (
                page != source.block_id or not 0 < page < len(pool.blocks)
                or pool.blocks[page] is not source or source.is_null or source.ref_cnt <= 0
                or source.pool is None or source.pool() is not pool
                or source.block_hash_num_tokens is None
                or source.block_hash_num_tokens < prefix.tokens
                or (isinstance(manager.kv_cache_config.kv_cache_groups[group].kv_cache_spec, MambaSpec)
                    and source.block_hash_num_tokens != prefix.tokens)
                or not pool.cached_block_hash_to_block.contain(key, page)
            ):
                raise ValueError("Mixed P local prefix lost its retained hashed native source")
            if not 0 <= group < len(live) or not 0 <= column < len(live[group]):
                raise ValueError("Mixed P local prefix lost its native retained allocation")
            dest = live[group][column]
            if (
                dest.is_null or dest.ref_cnt <= 0
                or dest.pool is None or dest.pool() is not pool
            ):
                raise ValueError("Mixed P local prefix lost its native retained allocation")
            if dest is not source:
                needed.append(KVCacheBlockCopy(source.block_id, dest.block_id))
            pages.append((group, column, dest.block_id))
        prefix = replace(prefix, held_pages=tuple(pages), copies=tuple(needed))
        prefix.verify_new_request(native_request, copies)
        state.local_prefix = None
        state.local_handles = ()
        return prefix

    def matched_tokens(self, request, local_tokens):
        state = self._find(request)
        if state is None:
            return None
        # The native scheduler presents only whole blocks to connectors.
        # Preserve the exact prefix in local_prefix for allocation and K0.
        expected_aligned = 0
        if state.local_prefix is not None:
            block_size = self._scheduler.block_size
            expected_aligned = state.local_prefix.tokens // block_size * block_size
        if state.reservation is not None or local_tokens != expected_aligned:
            raise ValueError("Mixed P cannot rematch this reserved or locally cached request")
        if state.deadline <= monotonic_ns():
            return None, False
        return state.imported_tokens, state.source is not None

    def record_allocation(self, request, blocks, external_tokens):
        state = self._find(request)
        if state is None or state.reservation is not None:
            return False
        if (
            type(blocks) is not KVCacheBlocks
            or external_tokens != state.imported_tokens
            or self._scheduler.requests.get(request.request_id) is not request
        ):
            raise ValueError("Mixed P allocator changed the imported frontier")
        if state.source is None:
            # Let native Mooncake enqueue the producer notification for local P.
            return False
        observed = tuple(tuple(group) for group in blocks.blocks)
        if state.blocks is not None and not _same_blocks(state.blocks, observed):
            raise ValueError("Mixed P allocator changed the live destination")
        state.blocks = observed
        return True

    def observe_waiting(self, output):
        self._require_owner()
        now = monotonic_ns()
        for state in self._requests.values():
            request = state.request
            if (
                state.source is None
                or state.reservation is not None
                or state.blocks is None
                or request.status is not RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                continue
            request_id = request.request_id
            if request_id in output.num_scheduled_tokens:
                raise ValueError("Mixed P request reached the model before its import")
            if state.deadline <= now:
                continue
            manager = self._scheduler.kv_cache_manager
            actual = manager.get_blocks(request_id)
            if not _same_blocks(state.blocks, actual.blocks):
                raise ValueError("Mixed P parked pages differ from the native allocation callback")
            state.reservation = reserve_parked_mixed_prefill(
                self._scheduler, request_id, state.source.lease, state.offer.attempt,
            )

    def producer_route(self, request):
        from secrets import token_hex

        from .glm_k0_routes import GlmK0Route
        from .ready_transport import ReadyTicket

        state = self._find(request)
        if state is None or state.deadline <= monotonic_ns():
            raise ValueError("Resident K0 P requires its fresh signed reservation")
        params = request.kv_transfer_params
        params["do_remote_decode"] = True
        try:
            return GlmK0Route.from_native_request(
                request, state.offer.grant, ReadyTicket(state.offer.attempt, token_hex(16)),
                imported_tokens=state.imported_tokens,
            )
        except BaseException:
            del params["do_remote_decode"]
            raise

    def original_producer_prompt(self, request, route):
        state = self._find(request)
        if (
            state is None
            or state.offer.attempt != route.ticket.attempt
            or state.deadline <= monotonic_ns()
        ):
            raise ValueError("Resident K0 P producer lost its signed prompt")
        route.verify_truncation(request)
        return state.offer.prompt

    def producer_ready(self, request, attempt, boundary, owner):
        state = self._find(request)
        if state is None or state.deadline <= monotonic_ns():
            return None
        if (
            (
                state.source is not None
                and (not state.arm_started or state.reservation is None)
            )
            or state.offer.attempt != attempt
            or type(boundary) is not int or boundary != state.offer.imported_tokens
            or type(owner) is not int or owner != self._dp_owner
        ):
            raise ValueError("Resident P READY lacks its exact producer boundary")
        from dataclasses import asdict

        return {
            "attempt": asdict(attempt), "owner": owner, "valid_tokens": boundary,
            "mac": self._control.resident_ready_mac(state.offer, owner, boundary),
        }

    def reservation(self, request_id):
        self._require_owner()
        state = self._requests.get(request_id)
        if state is None or state.deadline <= monotonic_ns():
            return None
        return state.reservation

    def require_arm(self, reservation, lease, manifest):
        self._require_owner()
        state = self._requests.get(reservation.request_id)
        if (
            state is None
            or state.source is None
            or state.arm_started
            or state.reservation != reservation
            or state.deadline <= monotonic_ns()
            or (state.source.lease, state.source.manifest) != (lease, manifest)
        ):
            raise ValueError("Mixed P worker arm changed its signed native allocation")

    def begin_arm(self, reservation):
        self._require_owner()
        self._requests[reservation.request_id].arm_started = True

    def expired_unarmed(self):
        self._require_owner()
        now = monotonic_ns()
        return tuple(
            state.request.request_id for state in self._requests.values()
            if not state.arm_started and not state.request.is_finished() and state.deadline <= now
        )

    def can_retire_unarmed(self, request):
        state = self._find(request)
        # Native Mooncake never saw an async load for the private request.
        # An attempted worker RPC, even one that timed out, kills this proof.
        return state is not None and state.source is not None and not state.arm_started

    def unarmed(self, request_ids):
        self._require_owner()
        return any(
            (state := self._requests.get(request_id)) is not None and not state.arm_started
            for request_id in request_ids
        )

    def retire(self, request):
        state = self._find(request)
        if state is not None:
            del self._requests[request.request_id]


def _same_blocks(expected, actual):
    return len(expected) == len(actual) and all(
        len(left) == len(right) and all(a is b for a, b in zip(left, right, strict=True))
        for left, right in zip(expected, actual, strict=True)
    )

