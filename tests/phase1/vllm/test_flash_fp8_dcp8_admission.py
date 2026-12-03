# SPDX-License-Identifier: Apache-2.0
"""Exercise public and native compact Flash FP8 admission with no GPUs."""

from types import SimpleNamespace

import pytest

from kitepond import vllm_cli
from kitepond.checkpoints import CheckpointKind


@pytest.fixture
def flash_fp8_cli(monkeypatch, tmp_path):
    pytest.importorskip("vllm")
    from vllm.config.attention import AttentionConfig
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if not hasattr(AttentionConfig, "enable_glm_flash_dcp8_mtp3"):
        pytest.skip("The test requires the Kitepond vLLM compatibility runtime")
    monkeypatch.setenv("KITEPOND_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(
        vllm_cli, "inspect_checkpoint",
        lambda _path: SimpleNamespace(kind=CheckpointKind.FLASH_FP8),
    )
    monkeypatch.setattr(vllm_cli, "_check_gpus", lambda _args: None)
    monkeypatch.setattr(vllm_cli, "_configure_host_pool", lambda *_args: None)
    parser = make_arg_parser(FlexibleArgumentParser(prog="vllm serve"))
    # Kitepond's ServeSubcommand uses None to distinguish an omitted EP flag.
    parser.set_defaults(enable_expert_parallel=None)
    return parser


DCP8 = ["--tensor-parallel-size", "8", "--decode-context-parallel-size", "8"]
DP8 = ["--data-parallel-size", "8", "--data-parallel-size-local", "8"]
MTP3 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']


def test_public_flash_fp8_dcp8_resolves_only_the_native_mtp3_layout(flash_fp8_cli):
    args = flash_fp8_cli.parse_args(["/models/flash-fp8", *DCP8, *MTP3])
    vllm_cli._prepare_serve(args)

    assert args.speculative_config == {
        "method": "mtp", "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": 8, "draft_decode_context_parallel_size": 8,
    }
    assert args.enable_expert_parallel
    assert args.block_size == 256
    assert args.cp_kv_cache_interleave_size == 4
    assert args.kv_cache_dtype == "fp8_ds_mla"
    assert args.enable_prefix_caching is False
    assert args.attention_config.enable_glm_flash_dcp8_mtp3
    sparse = args.attention_config.hisparse_config
    assert sparse.enable_dcp8 and sparse.pack_hot_groups and sparse.indexer_block_size == 2048


def test_public_flash_fp8_dcp8_apc_aligns_native_kda_state(flash_fp8_cli):
    args = flash_fp8_cli.parse_args(
        ["/models/flash-fp8", *DCP8, *MTP3, "--enable-prefix-caching", "--max-num-seqs", "16"]
    )
    vllm_cli._prepare_serve(args)

    assert args.enable_prefix_caching
    assert args.mamba_cache_mode == "align"
    assert args.block_size == args.mamba_block_size == 256
    assert args.speculative_config["draft_decode_context_parallel_size"] == 8


@pytest.mark.parametrize(
    ("apc_flags", "apc_enabled"),
    [
        pytest.param(["--enable-prefix-caching"], True, id="on"),
        pytest.param(["--no-enable-prefix-caching"], False, id="off"),
        pytest.param([], False, id="omitted"),
    ],
)
def test_public_flash_fp8_dp8_admits_native_mtp3(flash_fp8_cli, apc_flags, apc_enabled):
    args = flash_fp8_cli.parse_args(["/models/flash-fp8", *DP8, *MTP3, *apc_flags])
    vllm_cli._prepare_serve(args)

    assert args.speculative_config == {"method": "mtp", "num_speculative_tokens": 3}
    assert args.tensor_parallel_size == args.decode_context_parallel_size == 1
    assert args.data_parallel_size == args.data_parallel_size_local == 8
    assert args.enable_expert_parallel
    assert args.kv_cache_dtype == "fp8"
    assert args.enable_prefix_caching is apc_enabled
    assert not args.attention_config.enable_glm_flash_dcp8_mtp3
    sparse = args.attention_config.hisparse_config
    assert not sparse.enable_dcp8 and sparse.indexer_block_size == 8192


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (DP8, "GLM-5.3-Flash DP8 requires --speculative-config"),
        ([*DP8, "--speculative-config", '{"method":"mtp","num_speculative_tokens":5}',
          "--enable-prefix-caching"], "GLM-5.3-Flash DP8 requires --speculative-config"),
        (DCP8, "Flash FP8 DCP8 requires --speculative-config"),
        ([*DCP8, "--speculative-config", '{"method":"mtp","num_speculative_tokens":5}'],
         "DCP8 supports native MTP3"),
        ([*DCP8, *MTP3, "--enable-prefix-caching", "--max-num-seqs", "17"],
         "Flash DCP8 admits|DCP8 APC requires"),
    ],
)
def test_public_flash_fp8_dcp8_rejects_unqualified_options(flash_fp8_cli, flags, message):
    args = flash_fp8_cli.parse_args(["/models/flash-fp8", *flags])
    with pytest.raises(ValueError, match=message):
        vllm_cli._prepare_serve(args)


def test_public_flash_fp8_dcp1_can_still_omit_mtp(flash_fp8_cli):
    args = flash_fp8_cli.parse_args(["/models/flash-fp8", "--tensor-parallel-size", "8"])
    vllm_cli._prepare_serve(args)
    assert args.speculative_config is None
    assert args.kv_cache_dtype == "fp8"
    assert not args.attention_config.enable_glm_flash_dcp8_mtp3


@pytest.fixture
def native_flash_fp8():
    pytest.importorskip("vllm")
    import torch

    from vllm.config.attention import AttentionConfig
    from vllm.config.compilation import CUDAGraphMode

    if not hasattr(AttentionConfig, "enable_glm_flash_dcp8_mtp3"):
        pytest.skip("The test requires the Kitepond vLLM compatibility runtime")
    from vllm.v1.hisparse.dcp_layout import _validate_glm_flash_dcp8_mtp3

    checkpoint = "/models/flash-fp8"
    model = SimpleNamespace(
        model=checkpoint, model_weights=None, max_model_len=131072,
        quantization="fp8", enforce_eager=False,
        architecture="Glm5NextForConditionalGeneration", dtype=torch.bfloat16,
        hf_config=SimpleNamespace(quantization_config={
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }),
        hf_text_config=SimpleNamespace(
            model_type="glm5_next_text", num_attention_heads=64, kv_lora_rank=512,
            qk_nope_head_dim=256, qk_rope_head_dim=0, index_topk=2048,
            index_kpool=4, index_kpool_compress=True,
        ),
    )
    draft = SimpleNamespace(
        architecture="Glm5NextMTPModel", max_model_len=131072, quantization="fp8",
        hf_config=SimpleNamespace(index_share_for_mtp_iteration=True),
    )
    spec = SimpleNamespace(
        model=checkpoint, method="mtp", custom_method=None, num_speculative_tokens=3,
        uses_dynamic_speculative_decoding=lambda: False, enable_adaptive_verification=False,
        rejection_sample_method="standard", draft_sample_method="greedy",
        draft_tensor_parallel_size=8, draft_decode_context_parallel_size=8,
        enforce_eager=False, kv_cache_dtype=None, draft_model_config=draft,
        num_mtp_modules=lambda: 1,
    )
    config = SimpleNamespace(
        model_config=model, speculative_config=spec,
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, mamba_cache_mode="align", mamba_block_size=256,
        ),
        attention_config=SimpleNamespace(
            enable_glm_flash_dcp8_mtp3=True, enable_glm53_full_dcp8=False,
            hisparse_config=SimpleNamespace(
                enable_dcp8=True, pack_hot_groups=True, indexer_block_size=2048,
                device_buffer_size=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            use_ubatching=False, tensor_parallel_size=8, decode_context_parallel_size=8,
            prefill_context_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            cp_kv_cache_interleave_size=4, dcp_kv_cache_interleave_size=4,
            dcp_comm_backend="ag_rs", dcp_q_replicate=False,
            distributed_executor_backend="mp", nnodes_within_dp=1,
            enable_expert_parallel=True, enable_eplb=False, enable_elastic_ep=False,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=True, max_num_seqs=16, max_num_batched_tokens=2048,
        ),
        kv_transfer_config=SimpleNamespace(kv_connector="HiSparseConnector", kv_role="kv_both"),
    )
    return config, _validate_glm_flash_dcp8_mtp3


def test_native_flash_fp8_requires_compact_rows_and_a_same_quantization_draft(native_flash_fp8):
    config, validate = native_flash_fp8
    validate(config, 256, 528)
    for geometry in ((64, 528), (256, 656)):
        with pytest.raises(ValueError, match="requires compact"):
            validate(config, *geometry)
    config.speculative_config.draft_model_config.quantization = "modelopt_fp4"
    with pytest.raises(ValueError, match="requires compact"):
        validate(config, 256, 528)


def test_native_flash_fp8_public_guard_still_rejects_c17(native_flash_fp8):
    config, validate = native_flash_fp8
    config.scheduler_config.max_num_seqs = 17
    with pytest.raises(ValueError, match="16 sequences"):
        validate(config, 256, 528)


def test_native_flash_apc_requires_qualified_compact_weights(native_flash_fp8):
    from vllm.v1.hisparse.dcp_layout import (
        _matches_compact_glm_flash,
        flash_dcp8_apc_enabled,
    )

    config, _ = native_flash_fp8
    model = config.model_config
    assert flash_dcp8_apc_enabled(config)
    assert not _matches_compact_glm_flash(config, allow_fp8=False)

    quantization = model.hf_config.quantization_config
    for key, invalid in (
        ("weight_block_size", [128.0, 128]),
        ("fmt", "e5m2"),
        ("activation_scheme", "static"),
    ):
        model.hf_config.quantization_config = quantization | {key: invalid}
        assert not flash_dcp8_apc_enabled(config)

    model.quantization = "modelopt_fp4"
    model.hf_config.quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    assert _matches_compact_glm_flash(config, allow_fp8=False)
    assert flash_dcp8_apc_enabled(config)
    model.hf_text_config.qk_rope_head_dim = 64
    assert not flash_dcp8_apc_enabled(config)
