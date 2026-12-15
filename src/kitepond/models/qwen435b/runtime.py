# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B HiSparse and QSA on Kitepond's vLLM 0.35 runtime."""

from pathlib import Path

from kitepond.integrations.vllm.v035 import (
    COMPAT_DIR,
    SourcePatch,
    assemble_runtime,
    verify_runtime,
)

HISPARSE_NVFP4 = SourcePatch(
    COMPAT_DIR / "models/qwen435b/hisparse-nvfp4.patch",
    {
        "vllm/config/model.py": (
            "9ce0e2f1a1ba6f2a2276f066540363906d58952329be58ee50a16b1e6f519211",
            "f1ced427078bcd3f22fd808ee8745ef659418be1855ee4cf35e6809413fcb693",
        ),
        "vllm/config/vllm.py": (
            "d1adb4361898be4cca81308879a9ba2b971cce19b04f7a6ae12193df64792a03",
            "ea4ed4f2a26877dcd34807479f572610161decb40f5b3b1611b84ee19564a8b9",
        ),
        "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py": (
            "e8049aadda071235d7623e550feb7f600caed264d1121e389f0718ba23f70773",
            "a7d963d243921dd47f66e97685e347308c3c6ec25962813af61923f808857b21",
        ),
        "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py": (
            "7685719620910675e1fbacc565c01ff50a5030bb9b217022e86bdc5d23c5c983",
            "517b827238516c45c1b523e2a9cc6991937a426cd4826fbd5c7b85099a4b5e28",
        ),
        "vllm/models/qwen4_exp/common/qsa_indexer.py": (
            "24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
            "6c1e9eff2910d2b9ac2b538284d49900620a659993a5b1d12edcc652b3f1f75b",
        ),
        "vllm/models/qwen4_exp/nvidia/model.py": (
            "e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
            "53b26878f86a56a072cd55393303a48b3db37bb81ec1dc50335c05bc83d321b7",
        ),
        "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py": (
            "797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
            "9940ff71808130f337bf62c13e3bf27322eb3c6beb1a0b93ecf97979e53b69b7",
        ),
        "vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py": (
            "6c05aaafb23107c62b4ba10bc5599d6737d19691fd9a4f42474177da6a84ad5e",
            "9ebabaedd568cf0b6403a8d601368d90596a9c686f8273e6f00e7e6baf562679",
        ),
        "vllm/models/qwen4_exp/nvidia/qsa.py": (
            "bba8ebb4f038ef6f2db7b2e88475587c898135726c242265b9f2bde86d195d69",
            "6b6827c953bd54fbabbd4661a38b043f06dfea2e23f2303a4e1502275ffa1f9d",
        ),
        "vllm/models/qwen4_exp/nvidia/qsa_hisparse.py": (
            "ee06f50b7b044d08b0fac2ab36c65e9e4fde1f1b125683f9c63fe88be361517b",
            "8de79f61945ba96d5e73d3d23789f3c67f48146e228e1a70e1587d2fe9c6ca96",
        ),
        "vllm/models/qwen4_exp/nvidia/qsa_indexer.py": (
            "36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
            "6515f66eb81c408f1787b91cedbc65fb079acc0661de4e7315db56fcb975b52e",
        ),
        "vllm/v1/core/sched/scheduler.py": (
            "42d650a5fabbade7d9792209ab705201fbdb3a782ec10f891c63a2fbcdeefaed",
            "dca6e8ad7ba548f108cf95a513b33bcf4db75cf8061d720e044e274b54f8e9c2",
        ),
        "vllm/v1/hisparse/binding.py": (
            "8ea5ae4fa1390d8c3f0b7a656feb7b475fa76beb6a3301654fdd63c68997fe90",
            "28fff83aa6e9d652e0f827c77328ed70a351d6539c63053663c702bded21c3d3",
        ),
        "vllm/v1/hisparse/layout.py": (
            "fae09342d94fbb3f8390e8b925314d6275e0f10c7921d2f6a5f1940699b5fdf0",
            "2e41d8f8b227d6ad8b6d5e97ec2767d2387756e8f5157e4ed8b4185edfe31805",
        ),
    },
)


def verify_qwen4_runtime() -> None:
    verify_runtime(HISPARSE_NVFP4)


def assemble_qwen4_runtime(overlay: Path) -> None:
    assemble_runtime(overlay, HISPARSE_NVFP4)
