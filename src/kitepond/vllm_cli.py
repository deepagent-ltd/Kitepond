"""Use vLLM's native parser and activate Kitepond on explicit opt-in."""

import argparse
import json
import math
import mmap
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from kitepond.checkpoints import CheckpointKind, inspect_checkpoint
from kitepond.integrations.vllm.compat import inspect_engine
from kitepond.models.qwen38flash.capability import (
    QwenParallelLayout,
    require_qwen_engine,
)
from kitepond.runtime import _without_enable, verify_qwen_native


def _require(args: argparse.Namespace, **settings) -> None:
    for name, required in settings.items():
        value = getattr(args, name)
        if value is None or (name == "kv_cache_dtype" and value == "auto"):
            setattr(args, name, required)
        elif value != required:
            option = "--" + name.replace("_", "-")
            raise ValueError(f"{option}={value!r} conflicts with Kitepond; expected {required!r}")


def _check_gpus(args: argparse.Namespace, *, count: int = 8) -> None:
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    if not current_platform.is_cuda():
        raise ValueError(f"Kitepond needs {count} CUDA GPU(s) for this topology")
    sm120 = DeviceCapability(12, 0)
    if getattr(args, "device_ids", None):
        from vllm.engine.arg_utils import EngineArgs
        from vllm.utils.import_utils import import_pynvml

        selected = EngineArgs.from_cli_args(args)._resolve_device_ids()
        if selected is None or len(selected) != count:
            raise ValueError(f"--device-ids must select {count} GPU(s) for this topology")
        nvml = import_pynvml()
        nvml.nvmlInit()
        try:
            capabilities = [
                DeviceCapability(*nvml.nvmlDeviceGetCudaComputeCapability(
                    nvml.nvmlDeviceGetHandleByIndex(device)
                ))
                for device in selected
            ]
        except nvml.NVMLError as error:
            raise ValueError(f"Cannot check the selected --device-ids: {error}") from error
        finally:
            nvml.nvmlShutdown()
    else:
        if current_platform.device_count() < count:
            raise ValueError(f"Kitepond needs {count} visible CUDA GPU(s) for this topology")
        capabilities = [current_platform.get_device_capability(rank) for rank in range(count)]
    if any(capability != sm120 for capability in capabilities):
        raise ValueError(f"Kitepond needs {count} SM120 GPU(s) for this topology")


def _validate_qwen_native_offload(args: argparse.Namespace, transfer) -> None:
    options = transfer.kv_connector_extra_config
    children = options.get("connectors") if isinstance(options, dict) else None
    expected = ("HiSparseConnector", "OffloadingConnector")
    if (
        transfer.kv_role != "kv_both"
        or transfer.kv_connector_module_path is not None
        or not isinstance(children, list)
        or len(children) != 2
        or not all(isinstance(child, dict) for child in children)
        or tuple(child.get("kv_connector") for child in children) != expected
        or any(
            child.get("kv_role") != "kv_both"
            or child.get("kv_connector_module_path") is not None
            for child in children
        )
    ):
        raise ValueError(
            "Qwen DCP4 MultiConnector requires exactly ordered built-in "
            "HiSparseConnector and OffloadingConnector children with kv_both"
        )

    host_options = children[0].get("kv_connector_extra_config")
    pool = host_options.get("host_pool_gib") if isinstance(host_options, dict) else None
    if type(pool) not in (int, float) or not math.isfinite(pool) or pool <= 0:
        raise ValueError("Qwen native HiSparse host_pool_gib must be a positive finite number")
    cpu_options = children[1].get("kv_connector_extra_config")
    cpu_bytes = (
        cpu_options.get("cpu_bytes_to_use") if isinstance(cpu_options, dict) else None
    )
    if type(cpu_bytes) is not int or cpu_bytes <= 0:
        raise ValueError("OffloadingConnector cpu_bytes_to_use must be a positive integer")
    if type(cpu_options.get("blocks_per_chunk")) is not int or cpu_options[
        "blocks_per_chunk"
    ] != 1:
        raise ValueError("OffloadingConnector blocks_per_chunk must be 1")
    if cpu_options.get("offload_prompt_only") is not True:
        raise ValueError("OffloadingConnector offload_prompt_only must be true")
    if (
        host_options.get("host_pool_allocator") is not None
        or (args.additional_config or {}).get("hisparse_host_buffer_provider") is not None
    ):
        raise ValueError("Qwen native MultiConnector requires stock rank-local host backing")


def _configure_host_pool(
    args: argparse.Namespace, dp: bool, dcp: int, runtime: Path, *, qwen: bool = False
) -> None:
    from vllm.config.kv_transfer import KVTransferConfig

    from kitepond.hisparse_host import POLICY_ENV, read_policy
    from kitepond.hisparse_host_dcp8 import POLICY_ENV as DCP_POLICY_ENV
    from kitepond.hisparse_host_qwen import POLICY_ENV as QWEN_POLICY_ENV

    transfer = args.kv_transfer_config
    if transfer is None:
        transfer = KVTransferConfig(kv_connector="HiSparseConnector", kv_role="kv_both")
    if qwen and transfer.kv_connector == "MultiConnector":
        if dcp != 4:
            raise ValueError("Qwen native MultiConnector offload requires DCP4")
        _validate_qwen_native_offload(args, transfer)
        return
    if (
        transfer.kv_connector != "HiSparseConnector"
        or transfer.kv_role != "kv_both"
        or transfer.kv_connector_module_path is not None
    ):
        raise ValueError("--kv-transfer-config must use the built-in HiSparseConnector with kv_both")

    options = dict(transfer.kv_connector_extra_config)
    if qwen and "host_pool_gib" not in options:
        raise ValueError("Qwen HiSparse requires an explicit per-rank host_pool_gib")
    pool = options.setdefault("host_pool_gib", 48 if dp else 384)
    if type(pool) not in (int, float) or not math.isfinite(pool) or pool <= 0:
        raise ValueError("HiSparse host_pool_gib must be a positive finite number")

    if qwen:
        if options.get("host_pool_allocator") is not None:
            raise ValueError("Qwen HiSparse does not support the DP8 host_pool_allocator")
        provider = "kitepond.hisparse_host_qwen.acquire"
        extra = dict(args.additional_config)
        if extra.setdefault("hisparse_host_buffer_provider", provider) != provider:
            raise ValueError("Qwen HiSparse requires its validated host buffer provider")
        args.additional_config = extra
    else:
        if dp:
            allocator = "kitepond.hisparse_host.acquire"
            if options.setdefault("host_pool_allocator", allocator) != allocator:
                raise ValueError("DP8 requires the Kitepond HiSparse host allocator")
        elif options.get("host_pool_allocator") is not None:
            raise ValueError("host_pool_allocator is supported only for DP8")

        if dcp == 8:
            provider = "kitepond.hisparse_host_dcp8.acquire"
            extra = dict(args.additional_config)
            if extra.setdefault("hisparse_host_buffer_provider", provider) != provider:
                raise ValueError("DCP8 requires the Kitepond HiSparse host buffer provider")
            args.additional_config = extra

    if qwen or dp or dcp == 8:
        env = QWEN_POLICY_ENV if qwen else POLICY_ENV if dp else DCP_POLICY_ENV
        per_rank = pool if qwen or dp else pool / 8
        rank_bytes = math.ceil(per_rank * (1 << 30) / mmap.PAGESIZE) * mmap.PAGESIZE
        if os.environ.get(env):
            policy = Path(os.environ[env])
            if not policy.is_absolute():
                raise ValueError(f"{env} must name an absolute policy file")
            _, budget, _ = read_policy(policy)
            if budget < rank_bytes:
                raise ValueError(f"HiSparse host_pool_gib exceeds {env}'s per-rank budget")
        else:
            filename = "qwen-host-pool-policy.json" if qwen else "host-pool-policy.json"
            policy = runtime / filename
            policy.write_text(
                json.dumps({"rank_bytes": rank_bytes, "total_bytes": 8 * rank_bytes}),
                encoding="utf-8",
            )
            os.environ[env] = str(policy)

    args.kv_transfer_config = replace(transfer, kv_connector_extra_config=options)


def _configure_native_mtp3(
    args: argparse.Namespace, *, draft_dcp: int, full_glm: bool
) -> bool:
    if any(
        option is not None
        for option in (args.spec_method, args.spec_model, args.spec_tokens)
    ):
        raise ValueError(f"DCP{draft_dcp} MTP3 requires --speculative-config")
    requested = args.speculative_config
    if requested is None:
        if full_glm:
            raise ValueError(
                'GLM-5.3-NVFP4 requires --speculative-config '
                '{"method":"mtp","num_speculative_tokens":3}'
            )
        return False

    mtp3 = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": 8,
        "draft_decode_context_parallel_size": draft_dcp,
    }
    if (
        not isinstance(requested, dict)
        or requested.get("method") != "mtp"
        or requested.get("num_speculative_tokens") != 3
        or any(
            name not in mtp3
            or type(value) is not type(mtp3[name])
            or value != mtp3[name]
            for name, value in requested.items()
        )
    ):
        raise ValueError(
            f'DCP{draft_dcp} supports native MTP3 via --speculative-config '
            f'{{"method":"mtp","num_speculative_tokens":3}} with draft TP8/DCP{draft_dcp}'
        )
    args.speculative_config = mtp3
    return True


def _configure_dcp8_speculation(args: argparse.Namespace, *, full_glm: bool = False) -> None:
    enabled = _configure_native_mtp3(args, draft_dcp=8, full_glm=full_glm)
    if enabled and not full_glm:
        args.attention_config = replace(
            args.attention_config, enable_glm_flash_dcp8_mtp3=True
        )


def _configure_dcp8_cache(args: argparse.Namespace, kind: CheckpointKind) -> None:
    full_glm = kind == CheckpointKind.MODEL_OPT_MIXED
    enable_apc = args.enable_prefix_caching is True
    if enable_apc and (
        kind not in (
            CheckpointKind.FLASH_FP8,
            CheckpointKind.FLASH_NVFP4,
            CheckpointKind.MODEL_OPT_MIXED,
        )
        or args.speculative_config is None
        or (args.max_num_seqs or 0) > (32 if full_glm else 16)
    ):
        raise ValueError(
            "DCP8 APC requires native MTP3 and either GLM-5.3-Flash (FP8 or NVFP4) "
            "with up to 16 sequences or GLM-5.3-NVFP4 with up to 32 sequences."
        )
    _configure_dcp8_speculation(args, full_glm=full_glm)
    _require(
        args,
        block_size=64 if full_glm else 256,
        cp_kv_cache_interleave_size=4,
        dcp_comm_backend="ag_rs",
        distributed_executor_backend="mp",
        enable_prefix_caching=enable_apc,
        enable_extensible_kv_cache=False,
    )
    if enable_apc and not full_glm:
        if args.mamba_cache_mode in (None, "none"):
            args.mamba_cache_mode = "align"
        _require(args, mamba_cache_mode="align", mamba_block_size=256)
    else:
        _require(args, mamba_cache_mode="none")


def _configure_full_dcp1_cache(args: argparse.Namespace) -> None:
    _configure_native_mtp3(args, draft_dcp=1, full_glm=True)
    _require(
        args,
        block_size=64,
        distributed_executor_backend="mp",
        enable_prefix_caching=args.enable_prefix_caching is True,
        enable_extensible_kv_cache=False,
    )


def _configure_qwen_mtp3(args: argparse.Namespace, layout: QwenParallelLayout) -> None:
    if any(
        option is not None
        for option in (args.spec_method, args.spec_model, args.spec_tokens)
    ):
        raise ValueError("Qwen MTP3 requires --speculative-config, not split spec flags")
    requested = args.speculative_config
    expected = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": layout.tp_size,
        "draft_decode_context_parallel_size": layout.dcp_size,
    }
    if (
        not isinstance(requested, dict)
        or requested.get("method") != "mtp"
        or type(requested.get("num_speculative_tokens")) is not int
        or requested["num_speculative_tokens"] != 3
        or any(
            name not in expected
            or type(value) is not type(expected[name])
            or value != expected[name]
            for name, value in requested.items()
        )
    ):
        raise ValueError(
            "Qwen supports only native MTP3 with draft "
            f"TP{layout.tp_size}/DCP{layout.dcp_size}"
        )
    args.speculative_config = expected


def _prepare_qwen_serve(args: argparse.Namespace, model) -> None:
    from vllm.config.attention import HiSparseConfig
    from vllm.config.kv_transfer import KVTransferConfig

    from kitepond.models.qwen38flash.cache import QSA_RING_ROWS_MTP3

    layout = QwenParallelLayout(
        args.tensor_parallel_size,
        args.data_parallel_size,
        args.decode_context_parallel_size,
    )
    _configure_qwen_mtp3(args, layout)
    if args.dtype in (None, "auto"):
        args.dtype = "bfloat16"
    if args.quantization in (None, "auto"):
        args.quantization = "fp8"
    _require(
        args,
        dtype="bfloat16",
        quantization="fp8",
        language_model_only=True,
        enable_expert_parallel=True,
        data_parallel_size_local=layout.dp_size,
        kv_cache_dtype="fp8",
        cp_kv_cache_interleave_size=1,
        dcp_comm_backend="ag_rs",
        distributed_executor_backend="mp",
        enable_prefix_caching=True,
        enable_extensible_kv_cache=False,
        gpu_memory_utilization=0.90,
    )
    if args.hf_overrides or args.kv_cache_dtype_skip_layers:
        raise ValueError("Qwen HiSparse does not support HF or per-layer KV dtype overrides")
    if args.max_model_len is None:
        args.max_model_len = model.context_limit
    if (
        type(args.max_model_len) is not int
        or not 1 <= args.max_model_len <= model.context_limit
    ):
        raise ValueError(f"Qwen max_model_len must be in 1..{model.context_limit}")
    if args.block_size is not None and (
        type(args.block_size) is not int
        or args.block_size <= 0
        or args.block_size % QSA_RING_ROWS_MTP3
        or args.block_size % layout.dcp_size
    ):
        raise ValueError("Qwen block_size must be divisible by the MTP3 ring and DCP size")
    if args.max_num_seqs is None:
        args.max_num_seqs = 32
    if type(args.max_num_seqs) is not int or not 1 <= args.max_num_seqs <= 32:
        raise ValueError("Qwen HiSparse supports 1..32 sequences in the declared launch")
    if args.max_num_batched_tokens is None:
        args.max_num_batched_tokens = 8192
    if type(args.max_num_batched_tokens) is not int or args.max_num_batched_tokens < 8192:
        raise ValueError("Qwen HiSparse requires at least 8192 batched tokens")
    if args.mamba_block_size is not None and (
        type(args.mamba_block_size) is not int or args.mamba_block_size <= 0
    ):
        raise ValueError("Qwen mamba_block_size must be positive")

    graph = args.compilation_config
    if graph is not None:
        if not isinstance(graph, dict):
            graph = vars(graph)
        graph_mode = graph.get("cudagraph_mode")
        graph_mode = getattr(graph_mode, "name", graph_mode)
        if graph_mode is not None and str(graph_mode).lower() != "full_and_piecewise":
            raise ValueError("Qwen HiSparse requires FULL_AND_PIECEWISE CUDA graphs")
    engram = args.engram_config
    if engram is None:
        args.engram_config = {"cpu_offload": True}
    elif (
        engram.get("cpu_offload") if isinstance(engram, dict)
        else getattr(engram, "cpu_offload", None)
    ) is not True:
        raise ValueError("Qwen HiSparse requires native PLE CPU offload")

    attention = args.attention_config
    if (
        args.attention_backend not in (None, "auto")
        or attention.backend is not None
        or attention.backend_per_kind
    ):
        raise ValueError("Qwen requires native QSA/indexer backend selection without overrides")
    if attention.indexer_kv_dtype not in (None, "auto", "fp8"):
        raise ValueError("Qwen HiSparse requires FP8 indexer KV")
    transfer = args.kv_transfer_config
    if transfer is None and layout.dcp_size == 4:
        transfer = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"host_pool_gib": 8},
                    },
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "cpu_bytes_to_use": 32 << 30,
                            "blocks_per_chunk": 1,
                            "offload_prompt_only": True,
                        },
                    },
                ],
            },
        )
        args.kv_transfer_config = transfer
    native_host = transfer is not None and transfer.kv_connector == "MultiConnector"
    engine = inspect_engine()
    if (
        layout.dcp_size == 4
        and not native_host
        and engine.get("hisparse_dcp_provider_gate") is not True
    ):
        raise ValueError(
            "This Qwen DCP4 runtime requires MultiConnector. Omit --kv-transfer-config "
            "to use the default HiSparse and CPU offload connectors."
        )
    require_qwen_engine(engine, dcp_size=layout.dcp_size, native_host=native_host)
    verify_qwen_native()
    sparse = attention.hisparse_config or HiSparseConfig()
    args.attention_config = replace(
        attention, indexer_kv_dtype="fp8", hisparse_config=sparse
    )
    _configure_host_pool(
        args,
        False,
        layout.dcp_size,
        Path(os.environ["KITEPOND_RUNTIME_DIR"]),
        qwen=True,
    )
    _check_gpus(args)


def _prepare_qwen4_serve(args: argparse.Namespace, model) -> None:
    from vllm.config.attention import HiSparseConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.config.kv_transfer import KVTransferConfig

    from kitepond.models.qwen435b import DCP4_HOT_ROWS, DCP4_PAGE_ROWS
    from kitepond.models.qwen435b.runtime import verify_qwen4_runtime

    tp = args.tensor_parallel_size
    if tp not in (1, 4):
        raise ValueError("Qwen4 --tensor-parallel-size must be 1 or 4")
    _require(
        args,
        data_parallel_size=1,
        data_parallel_size_local=1,
        decode_context_parallel_size=tp,
        cp_kv_cache_interleave_size=1,
        kv_cache_dtype="nvfp4",
        enable_prefix_caching=True,
        enable_expert_parallel=False,
    )
    if tp == 4:
        _require(args, dcp_comm_backend="ag_rs", dcp_q_replicate=False)
    if args.dtype in (None, "auto"):
        args.dtype = "bfloat16"
    if args.quantization in (None, "auto"):
        args.quantization = "modelopt_mixed"
    _require(args, dtype="bfloat16", quantization="modelopt_mixed")
    if args.hf_overrides or args.kv_cache_dtype_skip_layers:
        raise ValueError("Qwen4 requires the checkpoint geometry and NVFP4 main KV")
    if args.max_model_len is None:
        args.max_model_len = model.context_limit
    if (
        type(args.max_model_len) is not int
        or not 1 <= args.max_model_len <= model.context_limit
    ):
        raise ValueError(f"Qwen4 max_model_len must be in 1..{model.context_limit}")
    if args.max_num_batched_tokens is None:
        args.max_num_batched_tokens = 8192

    if args.max_num_seqs is None:
        args.max_num_seqs = 64
    if not getattr(args, "enforce_eager", False):
        graph = args.compilation_config
        if graph is None:
            graph = args.compilation_config = {}
        options = graph if isinstance(graph, dict) else vars(graph)
        mode = options.get("cudagraph_mode")
        if mode is not None and getattr(mode, "name", mode) != "FULL_AND_PIECEWISE":
            raise ValueError("Qwen4 uses FULL_AND_PIECEWISE CUDA graphs")
        options["cudagraph_mode"] = CUDAGraphMode.FULL_AND_PIECEWISE
        if options.get("prefill_cudagraph_capture_token_sizes") is None and (
            options.get("max_prefill_cudagraph_capture_tokens") is None
        ):
            options["max_prefill_cudagraph_capture_tokens"] = args.max_num_batched_tokens
        if options.get("decode_cudagraph_capture_request_sizes") is None and (
            options.get("max_decode_cudagraph_capture_requests") is None
        ):
            options["max_decode_cudagraph_capture_requests"] = args.max_num_seqs

    mtp = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "index_share_for_mtp_iteration": True,
        "draft_lm_head_quantization": "nvfp4",
    }
    requested = args.speculative_config
    if requested is not None and (
        not isinstance(requested, dict)
        or any(
            key not in mtp or type(value) is not type(mtp[key]) or value != mtp[key]
            for key, value in requested.items()
        )
    ):
        raise ValueError("Qwen4 uses MTP3 with NVFP4 draft LM head and index sharing")
    args.speculative_config = mtp

    attention = args.attention_config
    if (
        args.attention_backend not in (None, "auto")
        or attention.backend is not None
        or attention.backend_per_kind
        or attention.indexer_kv_dtype not in (None, "auto", "fp8")
    ):
        raise ValueError("Qwen4 requires native QSA and FP8 indexer KV")
    # vLLM bypasses packed hybrid sizing for an explicit block size. Asking
    # for the default page would then round 320 rows up to 640.
    if (
        tp == 4
        and args.block_size == DCP4_PAGE_ROWS
        and args.mamba_block_size in (None, DCP4_PAGE_ROWS * tp)
        and args.prefix_match_unit is None
    ):
        args.block_size = None
    sparse = attention.hisparse_config or HiSparseConfig()
    if (
        tp == 4
        and args.block_size in (None, DCP4_PAGE_ROWS)
        and sparse.device_buffer_size is None
    ):
        sparse = replace(sparse, device_buffer_size=DCP4_HOT_ROWS)
    args.attention_config = replace(
        attention, indexer_kv_dtype="fp8", hisparse_config=sparse,
    )
    transfer = args.kv_transfer_config or KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": 16},
    )
    local_transfer = transfer
    if transfer.kv_connector == "MultiConnector":
        children = transfer.kv_connector_extra_config.get("connectors")
        if (
            tp != 4
            or transfer.kv_role != "kv_both"
            or transfer.kv_connector_module_path is not None
            or not isinstance(children, list)
            or len(children) != 2
            or not all(isinstance(child, dict) for child in children)
            or [child.get("kv_connector") for child in children]
            != ["MooncakeConnector", "HiSparseConnector"]
        ):
            raise ValueError(
                "Qwen4 P/D requires TP4 with native MooncakeConnector followed by HiSparseConnector"
            )
        mooncake, local_transfer = (KVTransferConfig(**child) for child in children)
        if (
            mooncake.kv_role not in ("kv_producer", "kv_consumer")
            or mooncake.kv_connector_module_path is not None
        ):
            raise ValueError("Qwen4 P/D requires a native Mooncake producer or consumer")
    pool = local_transfer.kv_connector_extra_config.get("host_pool_gib")
    if (
        local_transfer.kv_connector != "HiSparseConnector"
        or local_transfer.kv_role != "kv_both"
        or local_transfer.kv_connector_module_path is not None
        or type(pool) not in (int, float)
        or not math.isfinite(pool)
        or pool <= 0
    ):
        raise ValueError("Qwen4 requires the native HiSparseConnector and positive host_pool_gib")
    args.kv_transfer_config = transfer
    verify_qwen4_runtime()
    _check_gpus(args, count=tp)


def _prepare_serve(args: argparse.Namespace) -> None:
    from vllm.config.attention import AttentionConfig, HiSparseConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    mode = (args.tensor_parallel_size, args.data_parallel_size, args.decode_context_parallel_size)
    glm_modes = ((1, 8, 1), (8, 1, 1), (8, 1, 8))
    qwen_modes = ((8, 1, 1), (8, 1, 4), (4, 2, 1), (4, 2, 2))
    if mode not in glm_modes + qwen_modes + ((1, 1, 1), (4, 1, 4)):
        raise ValueError(
            "supported GLM topologies are DP8/DCP1, TP8/DCP1 and TP8/DCP8; "
            "Qwen3.8 also declares TP8/DCP4 and TP4/DP2/DCP1 or DCP2; "
            "Qwen4-35B declares TP1/DCP1 and TP4/DCP4 with DP1"
        )
    if (
        args.pipeline_parallel_size != 1
        or args.prefill_context_parallel_size != 1
        or args.nnodes != 1
        or args.data_parallel_backend != "mp"
        or args.distributed_executor_backend == "ray"
        or args.data_parallel_rank is not None
        or args.data_parallel_start_rank is not None
        or args.data_parallel_external_lb
        or args.data_parallel_hybrid_lb
        or args.data_parallel_multi_port_external_lb
    ):
        raise ValueError("Kitepond requires a single-node topology, PP1 and PCP1")

    # Match ServeSubcommand.cmd before EngineArgs is built for device selection.
    args.model = args.model_tag or args.model
    model = inspect_checkpoint(Path(args.model))
    if model.kind == CheckpointKind.QWEN4_35B_NVFP4:
        _prepare_qwen4_serve(args, model)
        return
    if model.kind == CheckpointKind.QWEN38_FLASH_FP8:
        _prepare_qwen_serve(args, model)
        return
    if mode not in glm_modes:
        raise ValueError("supported GLM topologies are DP8/DCP1, TP8/DCP1 and TP8/DCP8")
    full_glm = model.kind == CheckpointKind.MODEL_OPT_MIXED
    if full_glm and mode not in ((8, 1, 1), (8, 1, 8)):
        raise ValueError("GLM-5.3-NVFP4 requires TP8 with DP1 and DCP1 or DCP8")
    if model.kind == CheckpointKind.FLASH_FP8:
        if mode == (1, 8, 1):
            if args.speculative_config != {"method": "mtp", "num_speculative_tokens": 3}:
                raise ValueError(
                    'GLM-5.3-Flash DP8 requires --speculative-config '
                    '{"method":"mtp","num_speculative_tokens":3}'
                )
            _require(args, enable_prefix_caching=args.enable_prefix_caching is True)
        elif mode == (8, 1, 8) and args.speculative_config is None:
            raise ValueError(
                'GLM-5.3-Flash FP8 DCP8 requires --speculative-config '
                '{"method":"mtp","num_speculative_tokens":3}'
            )

    if model.kind in (CheckpointKind.FLASH_FP8, CheckpointKind.FLASH_NVFP4):
        if mode == (8, 1, 8) and (args.max_num_seqs or 0) > 16:
            graph = args.compilation_config
            if not isinstance(graph, dict):
                graph = vars(graph)
            decode_sizes = graph.get("decode_cudagraph_capture_request_sizes")
            legacy_sizes = (
                args.cudagraph_capture_sizes or graph.get("cudagraph_capture_sizes")
            )
            explicit_c32 = (
                32 in decode_sizes if decode_sizes is not None else 128 in (legacy_sizes or ())
            )
            if args.max_num_seqs != 32 or not explicit_c32:
                raise ValueError(
                    "Flash DCP8 admits either up to 16 sequences or explicit "
                    "C32 with a 32-request decode graph (128 legacy graph tokens)."
                )

    _, dp, dcp = mode
    _require(args, enable_expert_parallel=True, data_parallel_size_local=dp)
    _require(args, kv_cache_dtype="fp8_ds_mla" if full_glm or dcp == 8 else "fp8")
    if dcp == 8:
        _configure_dcp8_cache(args, model.kind)
    elif full_glm:
        _configure_full_dcp1_cache(args)

    attention = args.attention_config
    if full_glm:
        _require(args, dcp_q_replicate=False)
        if attention.enable_glm_flash_dcp8_mtp3:
            raise ValueError("Full GLM-5.3 uses the DeepseekV32 MTP layer")
        if dcp == 8:
            attention = replace(attention, enable_glm53_full_dcp8=True)
        elif attention.enable_glm53_full_dcp8:
            raise ValueError("The GLM-5.3-NVFP4 DCP8 layout requires DCP8")
    elif attention.enable_glm53_full_dcp8:
        raise ValueError("The full GLM-5.3 layout requires the full checkpoint")

    backend = attention.backend_per_kind.get("mla_attention")
    if backend is None:
        backend = args.attention_backend or attention.backend
    required_backend = AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120
    if backend is None:
        args.attention_backend = required_backend
    elif AttentionConfig.validate_backend_before(backend) != required_backend:
        raise ValueError("Kitepond requires FLASHINFER_MLA_SPARSE_SM120 for MLA")

    sparse = attention.hisparse_config or HiSparseConfig()
    changes = {}
    if full_glm:
        if (
            sparse.indexer_block_size is not None
            or sparse.pack_hot_groups
            or sparse.full_glm_b64_row_alias
        ):
            raise ValueError(
                "Full GLM-5.3 MTP3 requires native B64 indexer and resident groups"
            )
    elif sparse.indexer_block_size is None:
        changes["indexer_block_size"] = 8192 if dp == 8 else 2048
    if dcp == 8:
        changes["enable_dcp8"] = True
        if not full_glm and sparse.pack_hot_groups is None:
            changes["pack_hot_groups"] = True
    args.attention_config = replace(attention, hisparse_config=replace(sparse, **changes))
    _configure_host_pool(args, dp == 8, dcp, Path(os.environ["KITEPOND_RUNTIME_DIR"]))
    _check_gpus(args)


def run_enabled_serve() -> None:
    from vllm.entrypoints.cli import serve
    from vllm.entrypoints.cli.main import main

    option_end = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    native = sys.argv[:option_end]
    if "--omni" in native:
        raise SystemExit("Kitepond preflight: --enable cannot be combined with --omni")
    # Keep the model and options in their original order for vLLM's parser.
    sys.argv[:] = _without_enable(sys.argv)

    class KitepondServe(serve.ServeSubcommand):
        def subparser_init(self, subparsers):
            parser = super().subparser_init(subparsers)
            parser.add_argument("--enable", action="store_true", help="Enable Kitepond KV management")
            parser.set_defaults(enable_expert_parallel=None)
            self.parser = parser
            return parser

        def validate(self, args):
            try:
                _prepare_serve(args)
            except (OSError, ValueError) as error:
                self.parser.error(f"Kitepond preflight: {error}")
            return super().validate(args)

    # Only the isolated, opt-in vLLM subprocess uses this serve registration.
    serve.cmd_init = lambda: [KitepondServe()]
    main()


def parse_serve_model(argv: list[str]) -> str | None:
    """Resolve the vLLM model selector before loading its compatibility sources."""
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    class ModelRoutingParser(FlexibleArgumentParser):
        def _get_value(self, action, arg_string):
            if action.dest == "attention_config":
                # The GLM bundle adds fields that the stock attention schema rejects.
                return arg_string
            return super()._get_value(action, arg_string)

        def error(self, message):
            raise ValueError(message)

    parser = ModelRoutingParser(prog="vllm")
    subparsers = parser.add_subparsers(required=True)
    serve_parser = make_arg_parser(subparsers.add_parser("serve"))
    serve_parser.add_argument("--enable", action="store_true")
    args = parser.parse_args(["serve", *argv])
    return args.model_tag or args.model


def validate_serve_argv(argv: Sequence[str]) -> argparse.Namespace:
    from vllm.entrypoints.common.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = make_arg_parser(FlexibleArgumentParser(prog="vllm serve"))
    args = parser.parse_args(argv[2:])
    validate_parsed_serve_args(args)
    return args
