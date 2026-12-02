"""Closed Qwen3.8-Flash-Next launch and rank-layout declarations."""

from __future__ import annotations

from dataclasses import dataclass

QWEN_VLLM_VERSION = "0.34.0"
QWEN_QSA_BACKEND = "QWEN4_EXP_QSA_TRITON"
QWEN_INDEXER_BACKEND = "QWEN4_EXP_QSA_INDEXER"
SUPPORTED_TOPOLOGIES = frozenset({(8, 1, 1), (8, 1, 4), (4, 2, 1), (4, 2, 2)})


@dataclass(frozen=True)
class QwenRankOwner:
    worker_rank: int
    dp_rank: int
    tp_rank: int
    dcp_rank: int
    replica_rank: int
    kv_head: int
    source_q_head_start: int
    source_q_head_count: int
    reduction_q_head_start: int
    reduction_q_head_count: int


@dataclass(frozen=True)
class QwenParallelLayout:
    tensor_parallel_size: int
    data_parallel_size: int
    decode_context_parallel_size: int

    def __post_init__(self) -> None:
        mode = (
            self.tensor_parallel_size,
            self.data_parallel_size,
            self.decode_context_parallel_size,
        )
        if any(type(value) is not int for value in mode):
            raise ValueError("Qwen parallel sizes must be integers")
        if mode not in SUPPORTED_TOPOLOGIES:
            raise ValueError(
                "Qwen supports only TP8/DP1/DCP1, TP8/DP1/DCP4, "
                "TP4/DP2/DCP1 and TP4/DP2/DCP2"
            )
        if self.tensor_parallel_size * self.data_parallel_size != 8:
            raise ValueError("Qwen requires eight workers")

    @property
    def tp_size(self) -> int:
        return self.tensor_parallel_size

    @property
    def dp_size(self) -> int:
        return self.data_parallel_size

    @property
    def dcp_size(self) -> int:
        return self.decode_context_parallel_size

    @property
    def ranks_per_kv_head(self) -> int:
        return self.tp_size // 2

    @property
    def replicas_per_kv_head(self) -> int:
        return self.ranks_per_kv_head // self.dcp_size

    def owner(self, *, tp_rank: int, dp_rank: int = 0) -> QwenRankOwner:
        if (
            type(tp_rank) is not int
            or not 0 <= tp_rank < self.tp_size
            or type(dp_rank) is not int
            or not 0 <= dp_rank < self.dp_size
        ):
            raise ValueError("Qwen rank is outside the declared TP/DP layout")
        kv_head = tp_rank // self.ranks_per_kv_head
        rank_within_head = tp_rank % self.ranks_per_kv_head
        source_q_head_count = 24 // self.tp_size
        return QwenRankOwner(
            worker_rank=dp_rank * self.tp_size + tp_rank,
            dp_rank=dp_rank,
            tp_rank=tp_rank,
            dcp_rank=rank_within_head % self.dcp_size,
            replica_rank=rank_within_head // self.dcp_size,
            kv_head=kv_head,
            source_q_head_start=tp_rank * source_q_head_count,
            source_q_head_count=source_q_head_count,
            reduction_q_head_start=kv_head * 12,
            reduction_q_head_count=12,
        )


def require_qwen_engine(
    engine: dict, *, dcp_size: int, native_host: bool = False
) -> None:
    """Reject an unqualified wheel or a missing rebased DCP/host interface."""
    missing = []
    if engine.get("distribution_version") != QWEN_VLLM_VERSION:
        missing.append(f"vLLM {QWEN_VLLM_VERSION}")
    for capability in (
        "qwen_qsa_hisparse",
        "qwen_qsa_fp8",
        "native_qwen_hisparse_planner",
    ):
        if engine.get(capability) is not True:
            missing.append(capability)
    if not native_host and engine.get("worker_host_buffer_provider") is not True:
        missing.append("worker_host_buffer_provider")
    if dcp_size > 1:
        dcp_gate = (
            "qwen_native_dcp_gate" if native_host else "hisparse_dcp_provider_gate"
        )
        for capability in ("qwen_qsa_dcp_api", dcp_gate):
            if engine.get(capability) is not True:
                missing.append(capability)
    if missing:
        raise ValueError(
            "Qwen3.8-Flash-Next ABI preflight failed; missing or unqualified: "
            + ", ".join(missing)
        )
