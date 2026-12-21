"""TensorRT-LLM's default NVFP4 MLA KV row as one interleaved row per token.

Mirrors sglang/kernels/jit/csrc/dsa/nvfp4_mla_row360_layout.cuh (pure Python, no torch):
TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION=1 quantizes the 512 nope values to E2M1 with one
E4M3 scale per 16 values, and each 16-value RoPE group twice (a main E2M1 term and an E2M1
residual of what the main term missed, each with its own E4M3 scale). A fixed global scale
(TRTLLM_NVFP4_MLA_KV_CACHE_AMAX, default 100) is the same on every layer, rank and role.
360 content bytes per row; the row stride is 360 or 368 (16-byte aligned, zero padded).
"""

import os

HEAD_DIM = 576
RESIDUAL_DIM = 64
MAIN_GROUPS = (HEAD_DIM - RESIDUAL_DIM) // 16  # 32 nope groups
RESIDUAL_GROUPS = RESIDUAL_DIM // 16  # 4 RoPE groups
RESIDUAL_DATA_OFFSET = MAIN_GROUPS * 8  # 256
DATA_BYTES = (HEAD_DIM + RESIDUAL_DIM) // 2  # 320
SCALE_OFFSET = DATA_BYTES  # 320
ROW_BYTES = DATA_BYTES + (HEAD_DIM + RESIDUAL_DIM) // 16  # 360 content bytes
COMPACT_ROW_STRIDE = (ROW_BYTES + 15) // 16 * 16  # 368
SUPPORTED_ROW_STRIDES = (ROW_BYTES, COMPACT_ROW_STRIDE)
DEFAULT_ROW_STRIDE = (
    COMPACT_ROW_STRIDE  # lead ruling 11-23: device rows at the 368 B stride
)

# Host tiers (HiCache L2 / L3): the device row minus the RoPE residual, 324 bytes (28,500 B per token).
HOST_ROW_BYTES = 324
HOST_ROPE_MAIN_OFFSET = MAIN_GROUPS * 8  # 256
HOST_SCALE_OFFSET = HOST_ROPE_MAIN_OFFSET + RESIDUAL_GROUPS * 8  # 288
HOST_ROPE_SCALE_OFFSET = HOST_SCALE_OFFSET + MAIN_GROUPS  # 320

KV_CACHE_AMAX = 100.0
# Python doubles rounded once to FP32 by the scale tensors, as TensorRT-LLM fills them.
GLOBAL_DEQUANT_SCALE = KV_CACHE_AMAX / (448.0 * 6.0)
GLOBAL_QUANT_SCALE = 1.0 / GLOBAL_DEQUANT_SCALE


def row_stride() -> int:
    """Pool row stride in bytes: SGLANG_NVFP4_MLA_ROW_STRIDE (360 or 368), default 368."""
    stride = int(os.environ.get("SGLANG_NVFP4_MLA_ROW_STRIDE", DEFAULT_ROW_STRIDE))
    if stride not in SUPPORTED_ROW_STRIDES:
        raise ValueError(
            f"SGLANG_NVFP4_MLA_ROW_STRIDE must be one of {SUPPORTED_ROW_STRIDES}, got {stride}"
        )
    return stride


def main_data_offset(g: int) -> int:
    return 8 * g


def main_scale_offset(g: int) -> int:
    return SCALE_OFFSET + g


def residual_main_data_offset(r: int) -> int:
    return RESIDUAL_DATA_OFFSET + 16 * r


def residual_res_data_offset(r: int) -> int:
    return RESIDUAL_DATA_OFFSET + 16 * r + 8


def residual_main_scale_offset(r: int) -> int:
    return SCALE_OFFSET + MAIN_GROUPS + 2 * r


def residual_res_scale_offset(r: int) -> int:
    return SCALE_OFFSET + MAIN_GROUPS + 2 * r + 1


def slot_offset_bytes(
    slot: int, page_size: int, page_stride_bytes: int, row_stride_bytes: int
) -> int:
    return (slot // page_size) * page_stride_bytes + (
        slot % page_size
    ) * row_stride_bytes


def host_main_data_offset(g: int) -> int:
    return 8 * g


def host_main_scale_offset(g: int) -> int:
    return HOST_SCALE_OFFSET + g


def host_rope_main_data_offset(r: int) -> int:
    return HOST_ROPE_MAIN_OFFSET + 8 * r


def host_rope_main_scale_offset(r: int) -> int:
    return HOST_ROPE_SCALE_OFFSET + r
