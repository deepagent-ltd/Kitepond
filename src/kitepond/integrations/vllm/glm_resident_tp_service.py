# SPDX-License-Identifier: Apache-2.0
"""Explicit launch configuration for the private stock v0.34 reverse roles."""

from copy import deepcopy
from importlib.metadata import version
from ipaddress import IPv4Address

from kitepond.core.readiness import _digest
from vllm.v1.core.sched.scheduler import Scheduler

from .glm_dp_decode_ingress import (
    INGRESS_PARAM,
    GlmDpDecodeIngressMooncakeConnector,
    GlmDpDecodeIngressScheduler,
)
from .glm_dp_decode_ingress_worker import GlmDpDecodeIngressWorker
from .glm_k0_routes import K0_CONFIG
from .glm_mixed_forward_control import TP_PREFILL_PARAM, GlmMixedForwardControl
from .glm_resident_dp_terminal_frames import PROFILE as FRAME_PROFILE
from .glm_resident_tp_http import resident_tp_control
from .glm_resident_tp_launch import (
    GlmResidentTpPrefillMooncakeConnector,
    GlmResidentTpPrefillScheduler,
    GlmResidentTpPrefillWorker,
    _Profile,
)

MIDDLEWARE = f"{resident_tp_control.__module__}.{resident_tp_control.__name__}"


def _path(cls):
    return f"{cls.__module__}.{cls.__name__}"


def configure_resident_tp_service(
    config,
    *,
    role,
    relay_file,
    model_sha256=None,
    decode_host=None,
    decode_bootstrap=None,
):
    """Set explicit classes before constructing the native vLLM role."""
    transfer = config.kv_transfer_config
    parallel = config.parallel_config
    spec = config.speculative_config
    if (
        version("vllm") != "0.34.0"
        or role not in ("prefill", "decode")
        or not callable(
            getattr(Scheduler, "get_owner_worker_control_registration", None)
        )
        or config.scheduler_config.scheduler_cls is not None
        or parallel.worker_cls not in ("auto", "vllm.v1.worker.gpu_worker.Worker")
        or config.scheduler_config.async_scheduling is not False
        or config.max_concurrent_batches != 1
        or config.cache_config.enable_prefix_caching
        or config.cache_config.enable_extensible_kv_cache
        or not parallel.enable_expert_parallel
        or spec is None
        or spec.method != "mtp"
        or spec.num_speculative_tokens != 3
        or transfer is None
        or transfer.kv_connector != "MooncakeConnector"
        or transfer.kv_connector_module_path is not None
        or transfer.kv_load_failure_policy != "fail"
        or any(
            key in config.additional_config
            for key in (TP_PREFILL_PARAM, INGRESS_PARAM, FRAME_PROFILE)
        )
    ):
        raise ValueError(
            "Private reverse startup requires the stock idle vLLM MTP3 factory"
        )
    relay = GlmMixedForwardControl.from_file(relay_file)
    p_engine, _, d_engine, d_boot, owner = relay.identity
    actual = (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    )
    result = deepcopy(config)
    if role == "prefill":
        if (
            actual != (4, 1, 1, 1, 4)
            or parallel.cp_kv_cache_interleave_size != 4
            or transfer.engine_id != p_engine
            or transfer.kv_role
            != ("kv_both" if decode_bootstrap is not None else "kv_producer")
            or not _digest(model_sha256)
            or K0_CONFIG in config.additional_config
        ):
            raise ValueError(
                "Private reverse P requires its enrolled resident TP4 DCP4 producer"
            )
        result.additional_config[TP_PREFILL_PARAM] = {
            "relay_file": relay_file,
            "decode_host": str(IPv4Address(decode_host)),
        }
        if decode_bootstrap is not None:
            result.additional_config[TP_PREFILL_PARAM]["decode_bootstrap"] = (
                decode_bootstrap
            )
        result.additional_config[K0_CONFIG] = {"model_sha256": model_sha256}
        _Profile.from_config(result)
        worker, scheduler, connector = (
            GlmResidentTpPrefillWorker,
            GlmResidentTpPrefillScheduler,
            GlmResidentTpPrefillMooncakeConnector,
        )
    else:
        if (
            actual != (1, 1, 4, 1, 1)
            or f"{transfer.engine_id}_dp{owner}" != d_engine
            or transfer.kv_role != "kv_both"
            or model_sha256 is not None
            or decode_host is not None
            or decode_bootstrap is not None
        ):
            raise ValueError(
                "Private reverse D requires its enrolled native DP4 selected owner"
            )
        result.additional_config[INGRESS_PARAM] = {
            "decode_engine_id": transfer.engine_id,
            "decode_boot_id": d_boot,
            "decode_dp_owner": owner,
            "relay_file": relay_file,
            "terminal_return": True,
        }
        result.additional_config[FRAME_PROFILE] = {"owner": owner, "boot_id": d_boot}
        worker, scheduler, connector = (
            GlmDpDecodeIngressWorker,
            GlmDpDecodeIngressScheduler,
            GlmDpDecodeIngressMooncakeConnector,
        )
    result.parallel_config.worker_cls = _path(worker)
    result.scheduler_config.scheduler_cls = _path(scheduler)
    result.kv_transfer_config.kv_connector = connector.__name__
    result.kv_transfer_config.kv_connector_module_path = connector.__module__
    return result
