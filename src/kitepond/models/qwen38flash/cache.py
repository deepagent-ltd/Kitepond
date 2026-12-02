"""QSA main-KV cache geometry for the declared Qwen checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

QSA_TARGET_LAYERS = 12
QSA_DRAFT_LAYERS = 1
QSA_LAYERS = QSA_TARGET_LAYERS + QSA_DRAFT_LAYERS
QSA_LOCAL_KV_HEADS = 1
QSA_HEAD_DIM = 256
QSA_ROW_BYTES = QSA_LOCAL_KV_HEADS * 2 * QSA_HEAD_DIM
QSA_TOPK_WIDTH = 2048 + 4 - 1
QSA_SELECTOR_WIDTH = QSA_TOPK_WIDTH + 1
QSA_RING_ROWS_MTP3 = 8


@dataclass(frozen=True)
class QwenQSACacheLayout:
    """Byte strides for one rank's uint8 `[L,B,H,N,C]` host tensor."""

    block_size: int
    num_blocks: int
    dcp_size: int = 1
    interleave_size: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.block_size) is not int
            or self.block_size <= 0
            or self.block_size % QSA_RING_ROWS_MTP3
            or type(self.num_blocks) is not int
            or self.num_blocks <= 0
            or type(self.dcp_size) is not int
            or self.dcp_size not in (1, 2, 4)
            or type(self.interleave_size) is not int
            or self.interleave_size <= 0
            or self.block_size % (self.dcp_size * self.interleave_size)
        ):
            raise ValueError("Invalid Qwen QSA page, DCP or interleave geometry")

    @property
    def page_payload_bytes(self) -> int:
        return self.block_size * QSA_ROW_BYTES

    @property
    def host_block_stride(self) -> int:
        return QSA_LAYERS * self.page_payload_bytes

    @property
    def size_bytes(self) -> int:
        return self.num_blocks * self.host_block_stride

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        return (
            QSA_LAYERS,
            self.num_blocks,
            QSA_LOCAL_KV_HEADS,
            self.block_size,
            QSA_ROW_BYTES,
        )

    @property
    def tensor_byte_strides(self) -> tuple[int, ...]:
        return (
            self.num_blocks * self.page_payload_bytes,
            self.page_payload_bytes,
            QSA_ROW_BYTES,
            QSA_ROW_BYTES,
            1,
        )

    @property
    def layer_shape(self) -> tuple[int, ...]:
        return self.num_blocks, self.block_size, QSA_ROW_BYTES

    @property
    def layer_byte_strides(self) -> tuple[int, ...]:
        return self.page_payload_bytes, QSA_ROW_BYTES, 1

    @property
    def key_byte_slice(self) -> slice:
        return slice(0, QSA_HEAD_DIM)

    @property
    def value_byte_slice(self) -> slice:
        return slice(QSA_HEAD_DIM, QSA_ROW_BYTES)

    def local_position(self, position: int, *, dcp_rank: int) -> int | None:
        if (
            type(position) is not int
            or position < 0
            or type(dcp_rank) is not int
            or not 0 <= dcp_rank < self.dcp_size
        ):
            raise ValueError("Qwen QSA position and DCP rank must be non-negative")
        interleave = self.interleave_size
        owner = (position // interleave) % self.dcp_size
        if owner != dcp_rank:
            return None
        return (position // (self.dcp_size * interleave)) * interleave + position % interleave

    def local_slot(self, position: int, *, dcp_rank: int) -> tuple[int, int] | None:
        local = self.local_position(position, dcp_rank=dcp_rank)
        if local is None:
            return None
        return local // self.block_size, local % self.block_size
