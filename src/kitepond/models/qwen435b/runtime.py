# SPDX-License-Identifier: Apache-2.0
"""Install the NVFP4 HiSparse change into an isolated vLLM 0.35 source view."""

from hashlib import sha256
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil
import subprocess

VLLM_VERSION = "0.35.0rc1.dev335+g4f086f584"
PATCH_FILE = Path(__file__).with_name("vllm-v035-hisparse-nvfp4.patch")
SOURCES = {
    "vllm/config/model.py": (
        "9ce0e2f1a1ba6f2a2276f066540363906d58952329be58ee50a16b1e6f519211",
        "f1ced427078bcd3f22fd808ee8745ef659418be1855ee4cf35e6809413fcb693",
    ),
    "vllm/config/vllm.py": (
        "d1adb4361898be4cca81308879a9ba2b971cce19b04f7a6ae12193df64792a03",
        "ea4ed4f2a26877dcd34807479f572610161decb40f5b3b1611b84ee19564a8b9",
    ),
    "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py": (
        "c2dde762cc540570258f8504a33c7c75426d6e74e3f772263b2a6b2b4aaae5e5",
        "de96984c77648ff6ed47f8cf0502c578b162978b4ad6b02d51338c081073bc52",
    ),
    "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py": (
        "7685719620910675e1fbacc565c01ff50a5030bb9b217022e86bdc5d23c5c983",
        "517b827238516c45c1b523e2a9cc6991937a426cd4826fbd5c7b85099a4b5e28",
    ),
    "vllm/model_executor/layers/linear.py": (
        "086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
        "14d1f58b98d350528fd4b679a78bdb11be7a17fc958dcf070a6a6be4e15dd8a5",
    ),
    "vllm/models/qwen4_exp/common/qsa_indexer.py": (
        "24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
        "c7fd946f63a1766de15fa9b4269cd98ed8e900d2ee23d14dced64e9d7ff47aa2",
    ),
    "vllm/models/qwen4_exp/nvidia/model.py": (
        "e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
        "53b26878f86a56a072cd55393303a48b3db37bb81ec1dc50335c05bc83d321b7",
    ),
    "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py": (
        "797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
        "83697053c1c4c03229e56acc5edb1a1e3b36f313ec76b2ac3bc91385e2193391",
    ),
    "vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py": (
        "6c05aaafb23107c62b4ba10bc5599d6737d19691fd9a4f42474177da6a84ad5e",
        "2141792681de51c1c04900206d4860fed4d376c03408310bc5aea6172bde2ef1",
    ),
    "vllm/models/qwen4_exp/nvidia/qsa.py": (
        "bba8ebb4f038ef6f2db7b2e88475587c898135726c242265b9f2bde86d195d69",
        "6b6827c953bd54fbabbd4661a38b043f06dfea2e23f2303a4e1502275ffa1f9d",
    ),
    "vllm/models/qwen4_exp/nvidia/qsa_hisparse.py": (
        "ee06f50b7b044d08b0fac2ab36c65e9e4fde1f1b125683f9c63fe88be361517b",
        "030283b656c17b42349b8754ec5ba477e14bec92675077918aec7e9eba2ca063",
    ),
    "vllm/models/qwen4_exp/nvidia/qsa_indexer.py": (
        "36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
        "6515f66eb81c408f1787b91cedbc65fb079acc0661de4e7315db56fcb975b52e",
    ),
    "vllm/v1/core/kv_cache_coordinator.py": (
        "6e82b81fda262db8ecb6dad86cd7beec2410349ffaaec296020e211145c902f1",
        "dfde46a4660dfe3e5ea1bd658f05ebd9937042aa8fc3e2399926af30117adcb9",
    ),
    "vllm/v1/core/sched/scheduler.py": (
        "42d650a5fabbade7d9792209ab705201fbdb3a782ec10f891c63a2fbcdeefaed",
        "dd4d62eb683b26d940caa6eb1bc7f2131e080e120bfb567c511f15f2cbe33c72",
    ),
    "vllm/v1/hisparse/binding.py": (
        "8ea5ae4fa1390d8c3f0b7a656feb7b475fa76beb6a3301654fdd63c68997fe90",
        "28fff83aa6e9d652e0f827c77328ed70a351d6539c63053663c702bded21c3d3",
    ),
    "vllm/v1/hisparse/coordinator.py": (
        "042a6087337fbe960a4ff2fd4cde199608505d4461a20e27c027a35d062d3575",
        "cb98d33576c9e9c6b7d9df713f00c3eb199ccd3fb41e9b4955cc2039f00a1b27",
    ),
    "vllm/v1/hisparse/layout.py": (
        "a3cf287fc58b13ccfd53121d690785dac174ecd5b1d2cdc77ccb4dc7fa2a60a7",
        "88af267f21009e81f0ae19e7333cd5a195c7eecf9b193ec8b5802ec86dbb1ffb",
    ),
    "vllm/v1/hisparse/runtime.py": (
        "f76faf95413f49894d255e7aad7168c59fca1967818b3e7e218486d25ae70239",
        "0c0d424f3058555f9e568ffea9b47dd7a825185114e3e5515c8026d7b738a097",
    ),
}


def _vllm_root() -> Path:
    installed = distribution("vllm")
    if installed.version != VLLM_VERSION:
        raise ValueError(f"Qwen4 requires vLLM {VLLM_VERSION}; found {installed.version}")
    return Path(installed.locate_file("vllm")).parent


def _verify_sources(root: Path, *, patched: bool) -> None:
    for name, (base_hash, patched_hash) in SOURCES.items():
        expected = patched_hash if patched else base_hash
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            mode = "patched" if patched else "base"
            raise ValueError(f"Qwen4 {mode} source mismatch: {name}")


def verify_qwen4_runtime() -> None:
    _verify_sources(_vllm_root(), patched=True)


def assemble_qwen4_runtime(overlay: Path) -> None:
    root = _vllm_root()
    _verify_sources(root, patched=False)
    metadata = root / f"vllm-{VLLM_VERSION}.dist-info"
    if not metadata.is_dir():
        raise ValueError("Qwen4 requires vLLM distribution metadata beside the sources")
    # Patch regular copies first so the source view cannot modify the base tree.
    staged = overlay / "patch-input"
    for name in SOURCES:
        destination = staged / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
    result = subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        cwd=staged, input=PATCH_FILE.read_bytes(), capture_output=True, check=False,
    )
    if result.returncode:
        detail = (result.stdout + result.stderr).decode(errors="replace").strip()
        raise ValueError(f"Cannot apply Qwen4 NVFP4 HiSparse patch: {detail}")
    _verify_sources(staged, patched=True)
    shutil.copytree(
        root / "vllm", overlay / "vllm", copy_function=os.symlink,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (overlay / metadata.name).symlink_to(metadata, target_is_directory=True)
    for name in SOURCES:
        (staged / name).replace(overlay / name)
