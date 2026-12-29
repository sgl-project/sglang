"""Gather packed E2M1 rows with E4M3 block scales and an FP32 global scale."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import e4m3_from_byte


@triton.jit
def _gather_nvfp4_rows(
    weight_address,
    scale_address,
    global_scale,
    ids,
    output,
    vocab_start,
    vocab_end,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= vocab_start) & (index < vocab_end)
    local = tl.where(owned, index - vocab_start, 0)
    col = tl.arange(0, BLOCK)
    mask = owned & (col < DIM)
    packed = tl.load(
        weight_address.to(tl.pointer_type(tl.uint8)) + local * (DIM // 2) + col // 2,
        mask=mask,
        other=0,
    )
    # The even column is the low nibble; each E4M3 scale covers 16 columns.
    nibble = (packed >> ((col % 2) * 4)) & 15
    magnitude = nibble & 7
    fp8_bits = tl.where(magnitude >= 2, magnitude * 4 + 48, magnitude * 48)
    values = e4m3_from_byte(fp8_bits | ((nibble & 8) << 4))
    scale_bits = tl.load(
        scale_address.to(tl.pointer_type(tl.uint8)) + local * (DIM // 16) + col // 16,
        mask=mask,
        other=0,
    )
    result = values * e4m3_from_byte(scale_bits) * tl.load(global_scale)
    tl.store(output + row * DIM + col, result, mask=col < DIM)


def nvfp4_embedding(
    *,
    weight: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    ids: torch.Tensor,
    output: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """Write BF16 rows, zeroing IDs outside this rank's vocabulary shard.

    CUDA IDs/output and FP32 global_scale are device-resident. Contiguous uint8
    weights [rows, dim/2] and scale bytes [rows, dim/16] are on CUDA or pinned
    host memory. Raw addresses allow the same kernel to access either through UVA.
    """
    if ids.numel():
        _gather_nvfp4_rows[(ids.numel(),)](
            weight.data_ptr(),
            block_scales.data_ptr(),
            global_scale,
            ids,
            output,
            vocab_start,
            vocab_end,
            DIM=output.shape[-1],
            BLOCK=triton.next_power_of_2(output.shape[-1]),
        )
    return output
