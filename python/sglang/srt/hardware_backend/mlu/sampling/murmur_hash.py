"""MLU-compatible MurmurHash32 Triton implementation.

On the MLU Triton backend, 64-bit integer shifts such as ``seed >> 32`` can
lose the upper 32 bits of a 64-bit seed and 64-bit rotates in ``rotl32`` are
unreliable. This module isolates the 32-bit-arithmetic workaround and dual
``uint32`` seed-word load so the shared upstream ``murmur_hash.py`` kernel
remains untouched.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling.murmur_hash import fmix32


@triton.jit
def rotl32(x, r: tl.constexpr) -> tl.uint32:
    """Rotate 32-bit unsigned integer x left by r bits using uint32 ops."""
    x = x.to(tl.uint32)
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


@triton.jit
def murmur3_mix(h: tl.uint32, k: tl.uint32) -> tl.uint32:
    """Mix a 32-bit key into the MurmurHash32 state using uint32 rotates."""
    c1: tl.uint32 = 0xCC9E2D51
    c2: tl.uint32 = 0x1B873593
    r1: tl.constexpr = 15
    r2: tl.constexpr = 13
    mm: tl.uint32 = 5
    nn: tl.uint32 = 0xE6546B64

    k = (k * c1) & 0xFFFFFFFF
    k = rotl32(k, r1)
    k = (k * c2) & 0xFFFFFFFF
    h ^= k
    h = rotl32(h, r2)
    h = (h * mm + nn) & 0xFFFFFFFF
    return h


def normalize_seed(seed: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 64-bit integer seed tensor for MLU dual-uint32 loads.

    Preserves int64/uint64 bit patterns without copying when already contiguous,
    and widens narrower integer dtypes via int64 to match non-MLU `.to(tl.uint64)`
    sign/zero-extension semantics.
    """
    if seed.dtype in (torch.int64, torch.uint64):
        return seed.contiguous()
    if seed.is_floating_point() or seed.is_complex() or seed.dtype == torch.bool:
        raise TypeError(f"seed must be an integer tensor, got {seed.dtype}")
    return seed.to(torch.int64).contiguous()


@triton.jit
def murmur_hash32_row(seed_ptr, positions_ptr, row_idx, col) -> tl.uint32:
    """Hash a row's 64-bit seed, position, and column indices on MLU."""
    seed_dtype: tl.constexpr = seed_ptr.dtype.element_ty
    tl.static_assert(
        (seed_dtype == tl.int64) or (seed_dtype == tl.uint64),
        "MLU murmur_hash32_row requires int64 or uint64 seed pointers.",
    )
    # Load the two uint32 words directly to preserve all 64 seed bits on MLU.
    words = (seed_ptr + row_idx).to(tl.pointer_type(tl.uint32))
    h = tl.full((), 0, tl.uint32)
    h = murmur3_mix(h, tl.load(words))
    h = murmur3_mix(h, tl.load(words + 1))
    h = murmur3_mix(h, tl.load(positions_ptr + row_idx).to(tl.uint32))
    h = murmur3_mix(h, col.to(tl.uint32))
    return fmix32(h ^ 16)


@triton.jit
def murmur_hash32_kernel(
    seed_ptr,
    positions_ptr,
    col_indices_ptr,
    output_ptr,
    num_rows,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """MurmurHash 32-bit Triton kernel for MLU."""
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < num_cols

    col = tl.load(col_indices_ptr + col_offsets, mask=mask, other=0)
    h = murmur_hash32_row(seed_ptr, positions_ptr, row_idx, col)
    tl.store(output_ptr + row_idx * num_cols + col_offsets, h, mask=mask)


def murmur_hash32(
    seed: torch.Tensor, positions: torch.Tensor, col_indices: torch.Tensor
) -> torch.Tensor:
    """Compute MurmurHash32 on MLU with 64-bit seed normalization."""
    seed = normalize_seed(seed)
    positions = positions.contiguous()
    col_indices = col_indices.contiguous()

    n = seed.shape[0]
    m = col_indices.shape[0]
    hashed = torch.empty((n, m), dtype=torch.uint32, device=seed.device)

    block_size = 64 if m <= 64 else 8192
    grid = (n, triton.cdiv(m, block_size))
    murmur_hash32_kernel[grid](
        seed,
        positions,
        col_indices,
        hashed,
        n,
        m,
        BLOCK_SIZE=block_size,
        num_warps=1,
        num_stages=2,
    )
    return hashed
