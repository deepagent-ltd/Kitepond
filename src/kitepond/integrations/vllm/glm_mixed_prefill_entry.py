# SPDX-License-Identifier: Apache-2.0
"""Validate the resident GLM P replica against native vLLM page ownership."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from ipaddress import IPv4Address
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
)
from vllm.v1.worker.gpu_worker import Worker

from kitepond.integrations.mooncake.named_control import GlmWindowControlScope

from .glm_dp_prefill_views import P_APC_KDA_PAGE_BYTES, P_APC_PHYSICAL_BLOCK_SIZE
from .glm_k0_routes import LOCAL_KDA_ALIGNMENT
from .glm_mixed_prefill_lifetime import MixedPrefillOwnerLifetime
from .glm_prefill_bootstrap import _Profile
from .glm_private_mixed_prefill_connector import MooncakeConnector as EarlyMooncakeConnector

PRIVATE_EARLY_ALLOCATION = "kitepond_glm_private_mixed_early_allocation"
PRIVATE_LOCAL_APC = "kitepond_glm_private_mixed_prefill_apc"
PRIVATE_RESIDENT_PRODUCER = "kitepond_glm_private_mixed_resident_producer"
_EARLY_CONNECTOR_MODULE = EarlyMooncakeConnector.__module__
from .hisparse_attachment import ATTACHMENT_MODE

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .glm_mixed_prefill_receive import _BoundPrefillRestore
    from .glm_mixed_prefill_runner import MixedPrefillRunnerBridge
    from .glm_mixed_prefill_transport import NativeMixedPrefillTransport
    from .glm_mixed_return_state import MixedPrefillReservation
    from .glm_terminal_manifest import GlmTerminalCheckpointVerifier, GlmTerminalManifest
    from .terminal_checkpoint import TerminalPinLease, TerminalReadPermit


_WINDOW = "kitepond_glm_window"
_FIELDS = {"p_engine_id", "p_boot_id", "d_engine_id", "d_boot_id", "decode_host",
           "prefill_dp_owner", "mixed_bidirectional"}


def matches_mixed_prefill_apc_profile(config: VllmConfig, *, scheduler: bool = False) -> bool:
    """Match the existing private forward P capacity and native APC layout."""
    cache = config.cache_config
    model = config.model_config
    scheduling = config.scheduler_config
    parallel = config.parallel_config
    speculative = config.speculative_config
    # EngineCore projects the participating attention block size from the
    # finalized worker groups. The core never runs the worker's Mamba alignment.
    geometry = (
        ((P_APC_PHYSICAL_BLOCK_SIZE, LOCAL_KDA_ALIGNMENT, None),)
        if scheduler
        else (
            (LOCAL_KDA_ALIGNMENT, LOCAL_KDA_ALIGNMENT, None),
            (P_APC_PHYSICAL_BLOCK_SIZE, P_APC_PHYSICAL_BLOCK_SIZE, P_APC_KDA_PAGE_BYTES),
        )
    )
    return (
        cache.enable_prefix_caching is True
        and cache.mamba_cache_mode == "align"
        and cache.prefix_match_unit == LOCAL_KDA_ALIGNMENT
        and (cache.block_size, cache.mamba_block_size, cache.mamba_page_size_padded) in geometry
        and not cache.enable_extensible_kv_cache
        and cache.cache_dtype == "fp8_ds_mla"
        and model.quantization == "modelopt_fp4"
        and model.max_model_len == 262144
        and Counter(getattr(model.hf_text_config, "layer_types", ())) == {
            "linear_attention": 34, "indexed_attention": 11,
        }
        and (scheduling.max_num_seqs, scheduling.max_num_batched_tokens) == (16, 2048)
        and scheduling.enable_chunked_prefill is True
        and scheduling.async_scheduling is False
        and (
            parallel.tensor_parallel_size, parallel.data_parallel_size,
            parallel.pipeline_parallel_size, parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        ) == (1, 4, 1, 1, 1)
        and parallel.enable_expert_parallel is True
        and speculative is not None
        and (speculative.method, speculative.num_speculative_tokens) == ("mtp", 3)
    )


def verify_mixed_prefill_apc_allocation(cache: KVCacheConfig, *, scheduler: bool = False) -> None:
    """Validate the completed native BLHNC geometry before binding this profile."""
    from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

    if (
        type(cache) is not KVCacheConfig
        or cache.kv_cache_layout != "BLHNC"
        or cache.host_group_ids
        or cache.hash_block_size != LOCAL_KDA_ALIGNMENT
        or cache.cache_hit_alignment_tokens != LOCAL_KDA_ALIGNMENT
        or sorted(group.kv_cache_spec.block_size for group in cache.kv_cache_groups)
        != [8] + [P_APC_PHYSICAL_BLOCK_SIZE] * 4
    ):
        raise ValueError("Mixed GLM P APC requires physical B8960 and native 256-token hits")
    if scheduler:
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
        from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

        groups = cache.kv_cache_groups
        mamba = [group for group in groups if type(group.kv_cache_spec) is MambaSpec]
        if (
            len(mamba) != 3 or sum(len(group.layer_names) for group in mamba) != 34
            or any(
                spec.mamba_type is not MambaAttentionBackendEnum.GDN_ATTN
                or spec.block_size != P_APC_PHYSICAL_BLOCK_SIZE
                or spec.page_size_padded != P_APC_KDA_PAGE_BYTES
                or spec.mamba_cache_mode != "align"
                or spec.num_speculative_blocks != 3
                for spec in (group.kv_cache_spec for group in mamba)
            )
            or sum(type(group.kv_cache_spec) is CircularBufferSpec
                   and not group.kv_cache_spec.prefix_cacheable for group in groups) != 1
            or sum(type(group.kv_cache_spec) is MLAAttentionSpec
                   and group.kv_cache_spec.block_size == P_APC_PHYSICAL_BLOCK_SIZE
                   and group.kv_cache_spec.prefix_cacheable for group in groups) != 1
        ):
            raise ValueError("Mixed GLM P scheduler needs the finalized native aligned KDA groups")


@dataclass(frozen=True)
class MixedPrefillRole:
    """The boot-scoped front-end identity and its designated native P replica."""

    p_engine_id: str
    p_boot_id: str
    d_engine_id: str
    d_boot_id: str
    decode_host: str
    prefill_dp_owner: int
    dp_rank: int

    @property
    def worker_engine_id(self) -> str:
        return f"{self.p_engine_id}_dp{self.dp_rank}"

    @property
    def is_owner(self) -> bool:
        return self.dp_rank == self.prefill_dp_owner

    @classmethod
    def from_config(
        cls, config: VllmConfig, *, scheduler_cache: KVCacheConfig | None = None,
    ) -> MixedPrefillRole:
        options = config.additional_config
        window = options.get(_WINDOW)
        attachment = options.get("kitepond")
        p = config.parallel_config
        transfer = config.kv_transfer_config
        early = options.get(PRIVATE_EARLY_ALLOCATION, False)
        local_apc = options.get(PRIVATE_LOCAL_APC, False)
        expected_module = _EARLY_CONNECTOR_MODULE if early is True else None
        model = config.model_config
        speculative = config.speculative_config
        topology = (p.tensor_parallel_size, p.data_parallel_size, p.pipeline_parallel_size,
                    p.prefill_context_parallel_size, p.decode_context_parallel_size)
        if (not isinstance(window, dict) or set(window) != _FIELDS
            or window["mixed_bidirectional"] is not True
            or any(type(window[name]) is not str or not 0 < len(window[name]) <= 128
                   for name in _FIELDS - {"prefill_dp_owner", "mixed_bidirectional"})
            or type(window["prefill_dp_owner"]) is not int or not 0 <= window["prefill_dp_owner"] < 4
            or type(p.data_parallel_index) is not int or not 0 <= p.data_parallel_index < 4
            or window["p_boot_id"] == window["d_boot_id"] or window["p_engine_id"] == window["d_engine_id"]
            or not isinstance(attachment, dict)
            or (attachment.get("mode"), attachment.get("stage"), attachment.get("authority_engine_id"),
                attachment.get("boot_id"))
                != (ATTACHMENT_MODE, "prefill", window["d_engine_id"], window["d_boot_id"])
            or topology != (1, 4, 1, 1, 1) or not p.enable_expert_parallel
            or (p.local_engines_only and p.data_parallel_rank_local != p.data_parallel_index)
            or config.scheduler_config.async_scheduling is not False or config.max_concurrent_batches != 1
            or type(early) is not bool
            or transfer is None or transfer.kv_connector != "MooncakeConnector"
            or transfer.kv_connector_module_path != expected_module or transfer.kv_role != "kv_both"
            or type(local_apc) is not bool
            or (early and config.cache_config.enable_prefix_caching is not local_apc)
            or (local_apc and (
                not early or options.get(PRIVATE_RESIDENT_PRODUCER) is not True
                or not matches_mixed_prefill_apc_profile(config, scheduler=scheduler_cache is not None)
            ))
            or config.cache_config.enable_extensible_kv_cache
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or model.quantization != "modelopt_fp4"
            or Counter(getattr(model.hf_text_config, "layer_types", ())) != {
                "linear_attention": 34, "indexed_attention": 11}
            or speculative is None or speculative.method != "mtp"
            or speculative.num_speculative_tokens != 3):
            raise ValueError("Mixed GLM P requires the qualified DP4 resident role")
        IPv4Address(window["decode_host"])
        role = cls(**{name: value for name, value in window.items() if name != "mixed_bidirectional"},
                   dp_rank=p.data_parallel_index)
        if transfer.engine_id != role.worker_engine_id:
            raise ValueError("Mixed GLM P engine is outside its assigned native replica")
        if local_apc and scheduler_cache is not None:
            verify_mixed_prefill_apc_allocation(scheduler_cache, scheduler=True)
        return role

    def owner_control_scopes(self) -> tuple[GlmWindowControlScope, ...]:
        if not self.is_owner:
            return ()
        profile = _Profile("prefill", self.p_engine_id, self.p_boot_id,
                           self.d_engine_id, self.d_boot_id, self.decode_host)
        return tuple(
            replace(profile.scope_for_rank(rank), prefill_dp_owner=self.prefill_dp_owner)
            for rank in range(4)
        )


def verify_manager_views(role: MixedPrefillRole, runner, connector) -> None:
    """Consume only the same manager mapping registered by native Mooncake."""
    early = runner.vllm_config.additional_config.get(PRIVATE_EARLY_ALLOCATION, False)
    connector_type = EarlyMooncakeConnector if early is True else MooncakeConnector
    if type(connector) is not connector_type or connector.connector_worker is None:
        raise ValueError("Mixed GLM P requires its initialized native Mooncake worker")
    native = connector.connector_worker
    active = getattr(runner, "kv_connector", None)
    cache = getattr(runner, "kv_cache_config", None)
    views = getattr(runner, "kv_caches_by_layer", None)
    registered_cache = native.kv_cache_config
    if (getattr(active, "kv_connector", None) is not connector
        or native.dp_rank != role.dp_rank or native.engine_id != role.worker_engine_id
        or native.is_kv_producer or native.is_kv_consumer
        or cache is None or cache.host_group_ids or registered_cache.host_group_ids
        or cache.num_blocks != registered_cache.num_blocks
        or cache.transfer_group_index_by_layer != registered_cache.transfer_group_index_by_layer
        or not isinstance(views, dict) or views is not native.device_kv_caches
        or not cache.transfer_group_index_by_layer
        or not cache.transfer_group_index_by_layer.keys() <= views.keys()):
        raise ValueError("Mixed GLM P did not bind its own resident native manager pages")


class GlmResidentPrefillWorker(Worker):
    """Stage the explicit P worker entry for the mixed owner bridge."""

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            raise ValueError("Mixed GLM P requires a text model runner")
        role = MixedPrefillRole.from_config(self.vllm_config)
        self._resident_control_scopes = role.owner_control_scopes()
        self._resident_prefill_role = role
        self._resident_pages_bound = False
        self._resident_runner_bridge = None
        return self._make_resident_model_runner()

    def _make_resident_model_runner(self):
        return super()._make_model_runner()

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        if self._resident_pages_bound:
            raise ValueError("Mixed GLM P native pages are already initialized")
        self._check_role()
        if self.vllm_config.additional_config.get(PRIVATE_LOCAL_APC) is True:
            verify_mixed_prefill_apc_allocation(kv_cache_config)
        super().initialize_from_config(kv_cache_config)
        verify_manager_views(self._resident_prefill_role, self.model_runner, get_kv_transfer_group())
        role = self._resident_prefill_role
        self._resident_lifetime = (
            MixedPrefillOwnerLifetime(
                role, self.vllm_config.scheduler_config.max_num_seqs, self.model_runner.kv_cache_config,
            )
            if role.is_owner else None
        )
        self._resident_pages_bound = True

    def _check_role(self) -> None:
        role = MixedPrefillRole.from_config(self.vllm_config)
        if role != self._resident_prefill_role or role.owner_control_scopes() != self._resident_control_scopes:
            raise ValueError("Mixed GLM P cannot use a stale native replica or boot")

    def kitepond_mixed_prefill_owner_identity(self) -> MixedPrefillRole | None:
        if not self._resident_pages_bound:
            raise ValueError("Mixed GLM P owner has not bound native manager pages")
        self._check_role()
        role = self._resident_prefill_role
        verify_manager_views(role, self.model_runner, get_kv_transfer_group())
        return role if role.is_owner else None

    def observe_resident_lifetime(self, output: SchedulerOutput) -> None:
        """Validate ownership before staging any resident lifecycle metadata."""
        if self.kitepond_mixed_prefill_owner_identity() is None:
            raise ValueError("Mixed P lifecycle belongs to another native replica")
        self._resident_lifetime.observe(output)

    def prepare_mixed_prefill_restore(
        self,
        reservation: MixedPrefillReservation,
        lease: TerminalPinLease,
        permit: TerminalReadPermit,
        manifest: GlmTerminalManifest,
        verifier: GlmTerminalCheckpointVerifier,
    ) -> _BoundPrefillRestore:
        """Bind the real worker's destination pages without starting native writes."""
        from .glm_mixed_prefill_receive import bind_native_mixed_prefill_restore

        role = self.kitepond_mixed_prefill_owner_identity()
        if role is None:
            raise ValueError("Mixed P restore belongs to another native replica")
        return bind_native_mixed_prefill_restore(
            role, self.model_runner, get_kv_transfer_group(),
            reservation, lease, permit, manifest, verifier,
        )

    def bind_mixed_prefill_transport(self) -> NativeMixedPrefillTransport:
        """Bind the actual native worker resources for the private connector callback."""
        from .glm_mixed_prefill_transport import NativeMixedPrefillTransport
        from .glm_return_bootstrap import _ReturnRoute

        role = self.kitepond_mixed_prefill_owner_identity()
        if role is None or getattr(self, "_resident_transport", None) is not None:
            raise ValueError("Mixed P transport needs its unique resident owner")
        native = get_kv_transfer_group().connector_worker
        route = _ReturnRoute.from_config(self.vllm_config)
        if native.hostname != route.prefill_host:
            raise ValueError("Mixed P transport requires its configured native endpoint")
        self._resident_transport = NativeMixedPrefillTransport(
            native, self._resident_lifetime, self.model_runner.main_stream,
            self._resident_control_scopes, route.decode_bootstrap,
        )
        return self._resident_transport

    def bind_mixed_prefill_runner_bridge(self) -> MixedPrefillRunnerBridge:
        """Opt in privately after native runner initialization and page binding."""
        from .glm_mixed_prefill_runner import MixedPrefillRunnerBridge

        if self._resident_runner_bridge is not None:
            raise ValueError("Mixed P already installed its native runner bridge")
        transport = getattr(self, "_resident_transport", None)
        if transport is None:
            transport = self.bind_mixed_prefill_transport()
        bridge = MixedPrefillRunnerBridge(self.model_runner.kv_connector, transport)
        self.model_runner.kv_connector = self._resident_runner_bridge = bridge
        return bridge

    def execute_model(self, *args, **kwargs):
        raise RuntimeError("Mixed GLM P request ownership transfer is unavailable")
