"""512-byte DSA row: 384-byte packed latent followed by 64 BF16 RoPE values.

The 256 E2M1 nibble bytes are followed by the block-16 UE8M0 exponents
and refinement bits. Byte 383 encodes the exponent width (1, 2, 3 or 8 bits)
and, for delta coding, the minimum exponent minus 95. All fields are little-endian.
"""

import logging

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import resolve_compile_arch
from sglang.kernels.ops._cuda_arch_guard import SM100_SM103_CAPABILITIES, is_cuda_sm_in
from sglang.kernels.ops.quantization.fp4_indexer_quant import _ceil_ue8m0_exp

DSA_FP4_ROW_BYTES = 512
DSA_FP4_ROPE_OFFSET = tl.constexpr(DSA_FP4_ROW_BYTES - 64 * 2)


@triton.jit
def _interval(mag):
    # Intervals of the original round-half-up E2M1 encoder, clipped at amax/scale <= 6.
    left = tl.where(mag >= 1, 0.25, 0.0)
    left = tl.where(mag >= 2, 0.5 * mag - 0.25, left)
    left = tl.where(mag >= 5, mag - 2.5, left)
    left = tl.where(mag == 7, 5.0, left)
    width = tl.where(mag == 0, 0.25, tl.where(mag < 4, 0.5, 1.0))
    width = tl.where(mag == 4, 0.75, tl.where(mag == 6, 1.5, width))
    return left, width


@triton.jit
def _subdivision(mag, exp, budget):
    # Each 64-channel tile gets 127 - 4*exp_bits bits. A bit bisects the
    # widest remaining interval. Rank encodes the ordering of bin widths,
    # and a subdivision drops the rank by two. Break ties by channel index.
    width_rank = tl.where(mag == 0, -4, tl.where(mag < 4, -2, 0))
    width_rank = tl.where(mag == 4, -1, tl.where(mag == 6, 1, width_rank))
    rank = 2 * exp + width_rank
    # The 16 channels sharing the maximum exponent span at most five ranks.
    # At max_rank - 32 they alone exceed even the largest tile budget (123).
    cutoff = tl.max(rank, 1) - 32
    for step in tl.static_range(5):
        trial = cutoff + (16 >> step)
        count = tl.minimum(12, tl.maximum(0, (rank - trial[:, None] + 2) >> 1))
        cutoff = tl.where(tl.sum(count, 1) >= budget, trial, cutoff)
    depth = tl.minimum(12, tl.maximum(0, (rank - cutoff[:, None] + 1) >> 1))
    ties = (depth < 12) & ((rank - 2 * depth) == cutoff[:, None])
    remaining = budget - tl.sum(depth, 1)
    depth += (ties & (tl.cumsum(ties.to(tl.int32), 1) <= remaining[:, None])).to(
        tl.int32
    )
    return depth, tl.cumsum(depth, 1)


@triton.jit
def _store_refinements(row, block_exp, codes, scaled):
    lo = tl.min(block_exp, 0)
    span = tl.max(block_exp, 0) - lo
    compact = (lo >= 95) & (lo <= 158) & (span <= 7)
    mode = tl.where(compact, tl.where(span <= 1, 0, tl.where(span <= 3, 1, 2)), 3)
    exp_bits = tl.where(compact, mode + 1, 8)
    base = tl.where(compact, lo, 0)
    tl.store(row + DSA_FP4_ROPE_OFFSET - 1, (mode << 6) | tl.where(compact, lo - 95, 0))

    bit = tl.arange(0, 256)
    delta = tl.gather(block_exp - base, tl.minimum(bit // exp_bits, 31), 0)
    bits = ((delta >> (bit % exp_bits)) & 1).reshape((32, 8))
    field = tl.sum(bits << tl.arange(0, 8)[None, :], 1)
    byte = tl.arange(0, 32)
    tl.store(row + 256 + byte, field, mask=byte < 4 * exp_bits)

    mag = codes.reshape((512,)).to(tl.int32) & 7
    exp = tl.broadcast_to(block_exp[:, None], (32, 16)).reshape((512,))
    budget = 127 - 4 * exp_bits
    depth, end = _subdivision(mag.reshape((8, 64)), exp.reshape((8, 64)), budget)
    depth = depth.reshape((512,))
    end = (end + tl.arange(0, 8)[:, None] * budget).reshape((512,))
    left, width = _interval(mag)
    cells = 1 << depth
    unit = (scaled.reshape((512,)) - left) / width
    index = tl.minimum((unit * cells).to(tl.int32), cells - 1)
    # Find the owning channel of each output bit by its exclusive end offset.
    # Each tile has its own equal budget, so the search spans just 64 lanes.
    suffix_bit = tl.arange(0, 1024)
    pos = tl.minimum(suffix_bit, 8 * budget - 1)
    lane = (pos // budget) * 64
    for step in tl.static_range(6):
        hop = 32 >> step
        lane += tl.where(tl.gather(end, lane + hop - 1, 0) <= pos, hop, 0)
    start = tl.gather(end - depth, lane, 0)
    payload = (tl.gather(index, lane, 0) >> (pos - start)) & 1
    packed = tl.sum(payload.reshape((128, 8)) << tl.arange(0, 8)[None, :], 1)
    byte = tl.arange(0, 128)
    tl.store(row + 256 + 4 * exp_bits + byte, packed, mask=byte < budget)


@triton.jit
def _store_kernel(
    Cache,
    Loc,
    Nope,
    Rope,
    cache_stride: tl.constexpr,
    loc_stride: tl.constexpr,
    nope_stride: tl.constexpr,
    nope_col_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    rope_col_stride: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Loc + token * loc_stride).to(tl.int64)
    if slot <= 0:
        return
    row = Cache + slot * cache_stride
    cols = tl.arange(0, 512)
    vals = tl.load(Nope + token * nope_stride + cols * nope_col_stride).to(tl.float32)
    blocks = vals.reshape((32, 16))
    amax = tl.max(tl.abs(blocks), axis=1)
    exp = _ceil_ue8m0_exp(tl.maximum(amax / 6.0, 1e-10))
    scale = (exp << 23).to(tl.float32, bitcast=True)
    scaled = tl.abs(blocks) / scale[:, None]
    # fp4_mx_block16 rounds midpoint magnitudes up and retains the sign of
    # negative values that quantize to zero.
    codes = (blocks < 0).to(tl.uint8) << 3
    bounds: tl.constexpr = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    for bound in tl.static_range(7):
        codes += (scaled >= bounds[bound]).to(tl.uint8)
    lo, hi = tl.split(codes.reshape((256, 2)))
    tl.store(row + tl.arange(0, 256), lo | (hi << 4))
    _store_refinements(row, exp, codes, scaled)
    r = tl.arange(0, 64)
    rope = tl.load(Rope + token * rope_stride + r * rope_col_stride)
    tl.store((row + DSA_FP4_ROPE_OFFSET).to(tl.pointer_type(tl.bfloat16)) + r, rope)


@triton.jit
def load_dsa_fp4_tiles(rows, tiles, valid):
    """Decode one 64-channel tile per (row pointer, tile index) into BF16."""
    n: tl.constexpr = tiles.shape[0]
    tag = tl.load(rows + DSA_FP4_ROPE_OFFSET - 1, mask=valid, other=0).to(tl.int32)
    mode = tag >> 6
    exp_bits = tl.where(mode == 3, 8, mode + 1)
    base = tl.where(mode == 3, 0, 95 + (tag & 63))
    groups = 4 * tiles[:, None] + tl.arange(0, 4)[None, :]
    bit = groups * exp_bits[:, None]
    ptr = rows[:, None] + 256 + bit // 8
    pair = tl.load(ptr, mask=valid[:, None], other=0).to(tl.int32)
    pair |= tl.load(ptr + 1, mask=valid[:, None], other=0).to(tl.int32) << 8
    group_exp = base[:, None] + ((pair >> (bit % 8)) & ((1 << exp_bits[:, None]) - 1))

    cols = 64 * tiles[:, None] + tl.arange(0, 64)[None, :]
    packed = tl.load(rows[:, None] + cols // 2, mask=valid[:, None], other=0)
    code = (packed.to(tl.int32) >> (4 * (cols % 2))) & 15
    mag = code & 7
    exp = tl.broadcast_to(group_exp[:, :, None], (n, 4, 16)).reshape((n, 64))
    budget = 127 - 4 * exp_bits
    depth, end = _subdivision(mag, exp, budget)
    start = end - depth + (tiles * budget)[:, None]
    byte = start // 8
    # A 12-bit index can straddle three bytes. Mask reads past the payload.
    payload = tl.full((n, 64), 0, tl.int32)
    for j in tl.static_range(3):
        part = tl.load(
            rows[:, None] + 256 + 4 * exp_bits[:, None] + byte + j,
            mask=valid[:, None] & (byte + j < budget[:, None]),
            other=0,
        )
        payload |= part.to(tl.int32) << (8 * j)
    index = (payload >> (start % 8)) & ((1 << depth) - 1)
    left, width = _interval(mag)
    value = left + (index + 0.5) * width / (1 << depth)
    # An all-zero group must reconstruct zero rather than its lowest bin midpoint.
    nonempty = tl.max(mag.reshape((n, 4, 16)), 2) != 0
    scale = tl.where(nonempty, group_exp << 23, 0).to(tl.float32, bitcast=True)
    value = (value.reshape((n, 4, 16)) * scale[:, :, None]).reshape((n, 64))
    return tl.where((code & 8) != 0, -value, value).to(tl.bfloat16)


@triton.jit
def _gather_kernel(
    Cache, Slots, Out, n, cache_stride: tl.constexpr, slots_stride: tl.constexpr
):
    # Each warp group decodes one 64-channel tile across eight physical rows.
    token = tl.program_id(0) * 8 + tl.arange(0, 8)
    tile = tl.program_id(1)
    slot = tl.load(Slots + token.to(tl.int64) * slots_stride, token < n, other=0)
    row = Cache + slot.to(tl.int64) * cache_stride
    dest = Out + token.to(tl.int64) * 576
    col = tl.arange(0, 64)
    values = load_dsa_fp4_tiles(row, tl.full((8,), tile, tl.int32), slot > 0)
    tl.store(dest[:, None] + tile * 64 + col[None, :], values, (token < n)[:, None])
    if tile == 0:
        rope = (row + DSA_FP4_ROPE_OFFSET).to(tl.pointer_type(tl.bfloat16))
        value = tl.load(rope[:, None] + col[None, :], (slot > 0)[:, None], other=0)
        tl.store(dest[:, None] + 512 + col[None, :], value, (token < n)[:, None])


@triton.jit
def _elect_fp4_rows(
    Slots, Owner, n, capacity, width: tl.constexpr, stride: tl.constexpr
):
    pos = tl.program_id(0) * 256 + tl.arange(0, 256)
    slot = tl.load(Slots + (pos // width) * stride + pos % width, pos < n, other=-1)
    # Every owner read by the next launch is written here, including on graph replay.
    tl.atomic_xchg(Owner + slot, pos + 1, (slot > 0) & (slot < capacity), sem="relaxed")


@cache_once
def _cuda_gather_module():
    try:
        return load_jit(
            "glm_loop_fp4_gather",
            cuda_files=["attention/glm_loop_fp4_gather.cuh"],
            cuda_wrappers=[
                ("run", "gather_glm_fp4_rows"),
                ("gather_slots", "gather_glm_fp4_slots"),
            ],
            cuda_arch_policy="family",
        )
    except (RuntimeError, OSError) as exc:
        logging.getLogger(__name__).warning(
            "Using Triton FP4 gather after CUDA JIT failure: %s", exc
        )
        return None


def _can_use_cuda_gather(device: torch.device) -> bool:
    if not is_cuda_sm_in(SM100_SM103_CAPABILITIES, device):
        return False
    compile_arch = resolve_compile_arch("family", "glm_loop_fp4_gather")
    dev_major, dev_minor = torch.cuda.get_device_capability(device)
    if (compile_arch.major, compile_arch.minor) == (dev_major, dev_minor):
        return True
    return (
        compile_arch.suffix == "f"
        and compile_arch.major == dev_major
        and dev_minor >= compile_arch.minor
    )


def gather_unique_dsa_fp4(cache: torch.Tensor, slots: torch.Tensor):
    """Expand each selected physical slot once, preserving Top-K order and multiplicity."""
    assert slots.ndim == 2 and slots.dtype == torch.int32 and slots.stride(1) == 1
    n = slots.numel()
    aligned = (
        cache.is_contiguous()
        and cache.data_ptr() % 16 == 0
        and _can_use_cuda_gather(cache.device)
    )
    module = _cuda_gather_module() if aligned else None
    if module is None:
        # Match the packed FlashMLA TMA read: only -1 is masked, and an
        # out-of-bounds coordinate contributes a zero key/value.
        valid = (slots > 0) & (slots < cache.shape[0])
        rows = gather_dsa_fp4(cache, torch.where(valid, slots, 0).reshape(-1))
        local = torch.arange(n, dtype=torch.int32, device=slots.device).view_as(slots)
        return rows, torch.where(slots == -1, -1, local)
    owners = torch.empty(cache.shape[0], dtype=torch.int32, device=cache.device)
    indices = torch.empty(slots.shape, dtype=torch.int32, device=cache.device)
    rows = torch.empty((n + 1, 1, 576), dtype=torch.bfloat16, device=cache.device)
    grid = (triton.cdiv(n, 256),)
    _elect_fp4_rows[grid](
        slots, owners, n, cache.shape[0], slots.shape[1], slots.stride(0)
    )
    module.run(cache, slots, owners, indices, rows)
    return rows, indices


def _check_cache(cache: torch.Tensor, slots: torch.Tensor) -> None:
    assert cache.dtype == torch.uint8 and cache.shape[1:] == (1, DSA_FP4_ROW_BYTES)
    assert cache.stride(-1) == 1 and cache.stride(0) % 2 == 0
    assert cache.storage_offset() % 2 == 0
    assert slots.ndim == 1 and slots.dtype in (torch.int32, torch.int64)
    assert slots.device == cache.device


def store_dsa_fp4(
    cache: torch.Tensor, loc: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor
) -> None:
    """Scatter 512 BF16 latent and 64 BF16 RoPE values per token, skipping padding."""
    _check_cache(cache, loc)
    n = loc.numel()
    assert k_nope.device == k_rope.device == cache.device
    assert k_nope.dtype == k_rope.dtype == torch.bfloat16
    assert k_nope.shape[0] >= n and k_nope.shape[1:] in ((512,), (1, 512))
    assert k_rope.shape[0] >= n and k_rope.shape[1:] in ((64,), (1, 64))
    if n:
        _store_kernel[(n,)](
            cache,
            loc,
            k_nope,
            k_rope,
            cache.stride(0),
            loc.stride(0),
            k_nope.stride(0),
            k_nope.stride(-1),
            k_rope.stride(0),
            k_rope.stride(-1),
        )


def gather_dsa_fp4(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather physical slots into BF16 [n, 1, 576]. Reserved or negative slots yield zeros."""
    _check_cache(cache, slots)
    n = slots.numel()
    out = torch.empty((n, 1, 576), dtype=torch.bfloat16, device=cache.device)
    if (
        8192 <= n < 2**31 - 1
        and cache.shape[0] < 2**31
        and not torch.compiler.is_compiling()
        and cache.is_contiguous()
        and cache.data_ptr() % 16 == 0
        and _can_use_cuda_gather(cache.device)
    ):
        module = _cuda_gather_module()
        if module is not None:
            module.gather_slots(cache, slots, out)
            return out
    if n:
        _gather_kernel[(triton.cdiv(n, 8), 8)](
            cache, slots, out, n, cache.stride(0), slots.stride(0)
        )
    return out
