from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.paged_rows import paged_layout, paged_row_offset


def _infer_dsa_dims(dim_quant: int, tile_size: int = 128) -> tuple[int, int]:
    """Recover the NoPE and RoPE widths from a packed DSA cache row."""
    for dim_rope in (0, 64):
        scaled_width = (dim_quant - 2 * dim_rope) * tile_size
        if scaled_width % (tile_size + 4):
            continue
        dim_nope = scaled_width // (tile_size + 4)
        if dim_nope > 0 and dim_nope % tile_size == 0:
            return dim_nope, dim_rope
    raise ValueError(f"Unsupported packed DSA KV row width: {dim_quant}")


def _split_packed_rows(quant_k_cache: torch.Tensor, dim_nope: int, num_tiles: int):
    """NoPE bytes, FP32 scales and BF16 RoPE of each packed row, with
    ``(PAGE_SIZE, [(page_stride, row_stride)] * 3)``; PAGE_SIZE is 1 for a flat
    run of rows."""
    dim_quant = quant_k_cache.shape[-1]
    paged = paged_layout(quant_k_cache)
    rows = quant_k_cache if paged is not None else quant_k_cache.view((-1, dim_quant))
    parts = (
        rows[..., :dim_nope],
        rows[..., dim_nope : dim_nope + num_tiles * 4].view(torch.float32),
        rows[..., dim_nope + num_tiles * 4 :].view(torch.bfloat16),
    )
    if paged is None:
        return parts, 1, [(0, part.stride(0)) for part in parts]
    return parts, paged[0], [(part.stride(0), part.stride(1)) for part in parts]


def dequantize_k_cache(quant_k_cache, dv: int | None = None):
    return _dequantize_k_cache_fast_wrapped(quant_k_cache, dv=dv)


def _dequantize_k_cache_fast_wrapped(
    quant_k_cache: torch.Tensor,
    dv: int | None = None,
    tile_size: int = 128,
) -> torch.Tensor:
    original_ndim = quant_k_cache.ndim
    if original_ndim == 3:
        # set block_size = 1
        quant_k_cache = quant_k_cache.unsqueeze(1)
    num_blocks, block_size, _, dim_quant = quant_k_cache.shape
    assert tile_size == 128
    inferred_dv, dim_rope = _infer_dsa_dims(dim_quant)
    if dv is None:
        dv = inferred_dv
    if dv != inferred_dv:
        raise ValueError(f"dv={dv} does not match packed row width {dim_quant}")
    quant_k_cache = quant_k_cache.view((-1, dim_quant))

    output = _dequantize_k_cache_fast(quant_k_cache, dim_nope=dv, dim_rope=dim_rope)

    if original_ndim == 3:
        return output.view(num_blocks, 1, -1)
    else:
        return output.view(num_blocks, block_size, 1, -1)


def _dequantize_k_cache_fast(
    quant_k_cache,
    dim_nope: int,
    dim_rope: int,
    group_size: int = 128,
):
    num_tokens, dim_quant = quant_k_cache.shape

    assert quant_k_cache.dtype == torch.float8_e4m3fn
    num_tiles = dim_nope // group_size
    assert dim_quant == dim_nope + num_tiles * 4 + dim_rope * 2

    output = torch.empty(
        (num_tokens, dim_nope + dim_rope),
        dtype=torch.bfloat16,
        device=quant_k_cache.device,
    )

    num_blocks_per_token = num_tiles + triton.cdiv(dim_rope, group_size)

    assert dim_nope % group_size == 0

    input_nope_q = quant_k_cache[:, :dim_nope]
    input_nope_s = quant_k_cache[:, dim_nope : dim_nope + num_tiles * 4].view(
        torch.float32
    )
    input_rope = quant_k_cache[:, dim_nope + num_tiles * 4 :].view(torch.bfloat16)

    _dequantize_k_cache_fast_kernel[(num_tokens, num_blocks_per_token)](
        output,
        input_nope_q,
        input_nope_s,
        input_rope,
        output.stride(0),
        input_nope_q.stride(0),
        input_nope_s.stride(0),
        input_rope.stride(0),
        NUM_NOPE_BLOCKS=num_tiles,
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
    )

    return output


@triton.jit
def _dequantize_k_cache_fast_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    raw_block_id = tl.program_id(1)

    if raw_block_id < NUM_NOPE_BLOCKS:
        # a. dequant nope
        effective_block_id = raw_block_id

        offs_q = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs_q < DIM_NOPE
        ptr_q = input_nope_q_ptr + token_id * input_nope_q_stride_0 + offs_q
        ptr_s = input_nope_s_ptr + token_id * input_nope_s_stride_0 + effective_block_id

        y_q = tl.load(ptr_q, mask=mask, other=0.0).to(tl.float32)
        y_s = tl.load(ptr_s)

        y = (y_q * y_s).to(output_ptr.dtype.element_ty)

        dst_ptr = output_ptr + token_id * output_stride_0 + offs_q
        tl.store(dst_ptr, y, mask=mask)
    else:
        # b. copy rope
        effective_block_id = raw_block_id - NUM_NOPE_BLOCKS

        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_ROPE

        src_ptr = input_rope_ptr + token_id * input_rope_stride_0 + offs
        dst_ptr = output_ptr + token_id * output_stride_0 + DIM_NOPE + offs

        data = tl.load(src_ptr, mask=mask).to(tl.bfloat16)
        tl.store(dst_ptr, data, mask=mask)


def dequantize_k_cache_paged_dsa(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """
    De-quantize the k-cache with paged layout
    Args:
        quant_k_cache: [total_num_tokens, 1, dim_quant] or [num_blocks, block_size, 1, dim_quant], the quantized k-cache in paged layout; the blocks may lie further apart than block_size rows (`paged_layout`)
        page_table_1_flattened: [num_tokens], the flattened page_table_1 with the page indices in each requests concatenated together
    Returns:
        output: [num_tokens, 1, dim_nope + dim_rope], the de-quantized k-cache
    """
    dim_quant = quant_k_cache.shape[-1]
    dim_nope, dim_rope = _infer_dsa_dims(dim_quant)

    # num_tokens can exceed kv_cache_size due to prefix sharing (multiple seqs share same KV slots)
    # Index bounds validated in dsa_backend.init_forward_metadata
    num_tokens = page_table_1_flattened.shape[0]
    assert quant_k_cache.dtype == torch.float8_e4m3fn
    num_tiles = dim_nope // group_size

    output = torch.empty(
        (num_tokens, 1, dim_nope + dim_rope),
        dtype=torch.bfloat16,
        device=quant_k_cache.device,
    )

    num_blocks_per_token = num_tiles + triton.cdiv(dim_rope, group_size)

    assert dim_nope % group_size == 0

    # NoPE [:, :512], scales [:, 512:528], RoPE [:, 528:].
    (input_nope_q, input_nope_s, input_rope), page_size, strides = _split_packed_rows(
        quant_k_cache, dim_nope, num_tiles
    )
    (q_page, q_row), (s_page, s_row), (r_page, r_row) = strides

    _dequantize_k_cache_paged_kernel[(num_tokens, num_blocks_per_token)](
        output,
        input_nope_q,
        input_nope_s,
        input_rope,
        page_table_1_flattened,
        output.stride(0),
        q_row,
        s_row,
        r_row,
        q_page,
        s_page,
        r_page,
        NUM_NOPE_BLOCKS=num_tiles,
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        PAGE_SIZE=page_size,
    )

    return output


@triton.jit
def _dequantize_k_cache_paged_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    page_table_1_ptr,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    input_nope_q_page_stride: int,
    input_nope_s_page_stride: int,
    input_rope_page_stride: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    token_id_paged = tl.load(page_table_1_ptr + token_id).to(tl.int64)
    raw_block_id = tl.program_id(1)

    if raw_block_id < NUM_NOPE_BLOCKS:
        # a. dequant nope
        effective_block_id = raw_block_id

        offs_q = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs_q < DIM_NOPE
        ptr_q = (
            input_nope_q_ptr
            + paged_row_offset(
                token_id_paged,
                input_nope_q_page_stride,
                input_nope_q_stride_0,
                PAGE_SIZE,
            )
            + offs_q
        )
        ptr_s = (
            input_nope_s_ptr
            + paged_row_offset(
                token_id_paged,
                input_nope_s_page_stride,
                input_nope_s_stride_0,
                PAGE_SIZE,
            )
            + effective_block_id
        )

        y_q = tl.load(ptr_q, mask=mask, other=0.0).to(tl.float32)
        y_s = tl.load(ptr_s)

        y = (y_q * y_s).to(output_ptr.dtype.element_ty)

        dst_ptr = output_ptr + token_id * output_stride_0 + offs_q
        tl.store(dst_ptr, y, mask=mask)
    else:
        # b. copy rope
        effective_block_id = raw_block_id - NUM_NOPE_BLOCKS

        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_ROPE

        src_ptr = (
            input_rope_ptr
            + paged_row_offset(
                token_id_paged, input_rope_page_stride, input_rope_stride_0, PAGE_SIZE
            )
            + offs
        )
        dst_ptr = output_ptr + token_id * output_stride_0 + DIM_NOPE + offs

        data = tl.load(src_ptr, mask=mask).to(tl.bfloat16)
        tl.store(dst_ptr, data, mask=mask)


# Tokens handled by one program of the vectorized gather kernel.  4 tokens
# x 512 fp8 nope elements = 2048 elements per program: with num_warps=4
# (128 threads) that is 16 fp8 elements per thread, which Triton emits as
# a single 16-byte vectorized load/store per thread.
_GATHER_TOKENS_PER_PROG = 4


def gather_dequant_requant_fp8_paged_dsa(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
    extra_rows: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather paged FP8 KV tokens and re-pack into a flat raw FP8 layout.

    Each packed cache row stores:
        [dim_nope FP8 bytes | 4 scale bytes per group | 2 bytes per RoPE element]
    For example, 256+0 uses 264 bytes and 512+64 uses 656 bytes.
    This kernel gathers the requested tokens, de-quantises nope with the
    per-group scales, and re-quantises to per-tensor fp8 (scale=1.0).
    Rope is cast bf16->fp8.  The whole operation is fused into a single
    Triton kernel to avoid allocating an intermediate bf16 buffer.

    The kernel writes EVERY byte of rows [0, num_tokens) and zero-fills
    rows [num_tokens, num_tokens + extra_rows) (the -1-sentinel landing
    pad required by the SM90 sparse MLA Q8KV8 kernel, which clamps each
    -1 topk slot ``offs`` to distinct row ``num_tokens + offs``).  The
    destination therefore needs no pre-zeroing, which allows passing a
    persistent (dirty) buffer via ``out``.

    Args:
        quant_k_cache: [total_num_tokens, 1, dim_quant] fp8_e4m3fn
        page_table_1_flattened: [num_tokens] int32
        group_size: per-group dequant tile size (default 128)
        extra_rows: number of zero-filled landing-pad rows to append at
            the end of the output (used by the SM90 sparse MLA Q8KV8
            kernel which over-reads past end-of-buffer for masked
            indices)
        out: optional pre-allocated destination of shape
            [num_tokens + extra_rows, 1, dim_nope + dim_rope] (or the
            equivalent 2D shape) fp8_e4m3fn, contiguous. Contents may be
            arbitrary (fully overwritten).
    Returns:
        output: [num_tokens + extra_rows, 1, dim_nope + dim_rope] fp8_e4m3fn
    """
    dim_quant = quant_k_cache.shape[-1]
    dim_nope, dim_rope = _infer_dsa_dims(dim_quant)

    num_tokens = page_table_1_flattened.shape[0]
    assert quant_k_cache.dtype == torch.float8_e4m3fn
    num_tiles = dim_nope // group_size
    out_dim = dim_nope + dim_rope
    assert num_tiles * group_size == dim_nope

    total_rows = num_tokens + extra_rows
    if out is None:
        # No zero-fill needed: the kernel overwrites every byte of the
        # data rows and zero-fills the pad rows itself.
        output = torch.empty(
            (total_rows, 1, out_dim),
            dtype=torch.float8_e4m3fn,
            device=quant_k_cache.device,
        )
    else:
        assert out.dtype == torch.float8_e4m3fn
        assert out.device == quant_k_cache.device
        assert out.is_contiguous()
        assert out.numel() == total_rows * out_dim, (
            f"out buffer has {out.numel()} elements, expected "
            f"{total_rows} x {out_dim} = {total_rows * out_dim}"
        )
        output = out.view(total_rows, 1, out_dim)

    if total_rows == 0:
        return output

    (input_nope_q, input_nope_s, input_rope), page_size, strides = _split_packed_rows(
        quant_k_cache, dim_nope, num_tiles
    )
    (q_page, q_row), (s_page, s_row), (r_page, r_row) = strides

    grid = (triton.cdiv(total_rows, _GATHER_TOKENS_PER_PROG),)
    _gather_dequant_requant_fp8_paged_vec_kernel[grid](
        output,
        input_nope_q,
        input_nope_s,
        input_rope,
        page_table_1_flattened,
        num_tokens,
        total_rows,
        output.stride(0),
        q_row,
        s_row,
        r_row,
        q_page,
        s_page,
        r_page,
        NUM_NOPE_BLOCKS=num_tiles,
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        TOKENS_PER_PROG=_GATHER_TOKENS_PER_PROG,
        PAGE_SIZE=page_size,
        num_warps=4,
    )

    return output


@triton.jit
def _gather_dequant_requant_fp8_paged_vec_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    page_table_1_ptr,
    num_tokens: int,
    total_rows: int,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    input_nope_q_page_stride: int,
    input_nope_s_page_stride: int,
    input_rope_page_stride: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Vectorized fused gather + dequant(per-group) + requant(per-tensor).

    One program handles TOKENS_PER_PROG consecutive output rows (full
    576-byte rows each), instead of the legacy one-program-per-(token,
    128-elem-slice) layout, so each thread moves 16 contiguous fp8 bytes
    per load/store.  Rows >= num_tokens (the -1-sentinel landing pad) are
    zero-filled without touching the KV cache.  Per-element math is
    bit-identical to the legacy kernel: fp8 -> f32, * f32 group scale,
    -> fp8 (nope); bf16 -> fp8 (rope).
    """
    pid = tl.program_id(0)
    offs_t = pid * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)  # [T]
    row_in_range = offs_t < total_rows
    is_real = offs_t < num_tokens
    # Masked lanes (pad rows) never touch memory; `other=0` keeps the
    # address arithmetic in-bounds-irrelevant.
    paged = tl.load(page_table_1_ptr + offs_t, mask=is_real, other=0).to(tl.int64)
    # 64-bit output row offsets: total_rows * 576 can exceed int32 for
    # very large gathered buffers.
    offs_t64 = offs_t.to(tl.int64)

    offs_g = tl.arange(0, NUM_NOPE_BLOCKS)  # [G] dequant groups
    offs_i = tl.arange(0, GROUP_SIZE)  # [I] elems within a group

    # a. nope: [T, G, I] fp8 block; the (G, I) plane spans the contiguous
    #    DIM_NOPE bytes of one cache row.
    row_q = paged_row_offset(
        paged, input_nope_q_page_stride, input_nope_q_stride_0, PAGE_SIZE
    )
    ptr_q = (
        input_nope_q_ptr
        + row_q[:, None, None]
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    y_q = tl.load(ptr_q, mask=is_real[:, None, None], other=0.0).to(tl.float32)
    row_s = paged_row_offset(
        paged, input_nope_s_page_stride, input_nope_s_stride_0, PAGE_SIZE
    )
    ptr_s = input_nope_s_ptr + row_s[:, None] + offs_g[None, :]
    y_s = tl.load(ptr_s, mask=is_real[:, None], other=0.0)
    # dequant -> f32 -> requant to fp8; pad rows: (0 * 0) -> +0 -> byte 0x00
    y = (y_q * y_s[:, :, None]).to(tl.float8e4nv)
    dst_q = (
        output_ptr
        + offs_t64[:, None, None] * output_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    tl.store(dst_q, y, mask=row_in_range[:, None, None])

    # b. rope: [T, R] bf16 -> fp8; pad rows: 0.0 -> byte 0x00
    if DIM_ROPE > 0:
        offs_r = tl.arange(0, DIM_ROPE)
        row_r = paged_row_offset(
            paged, input_rope_page_stride, input_rope_stride_0, PAGE_SIZE
        )
        src_r = input_rope_ptr + row_r[:, None] + offs_r[None, :]
        data = tl.load(src_r, mask=is_real[:, None], other=0.0).to(tl.float8e4nv)
        dst_r = (
            output_ptr
            + offs_t64[:, None] * output_stride_0
            + DIM_NOPE
            + offs_r[None, :]
        )
        tl.store(dst_r, data, mask=row_in_range[:, None])


@triton.jit
def _concat_cast_kv_fp8_pad_kernel(
    out_ptr,
    k_ptr,
    kr_ptr,
    num_tokens,
    k_stride,
    kr_stride,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
):
    """Row program: real rows write cast(k)||cast(k_rope); pad-band rows
    write zeros (the -1-sentinel landing pad the kernel's clamp maps to)."""
    row = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, NOPE)
    head = NOPE + ROPE
    if row < num_tokens:
        v_n = tl.load(k_ptr + row * k_stride + offs_n)
        tl.store(out_ptr + row * head + offs_n, v_n.to(tl.float8e4nv))
        # NoPE models pass ROPE=0; tl.arange rejects empty ranges, so skip statically.
        if ROPE > 0:
            offs_r = tl.arange(0, ROPE)
            v_r = tl.load(kr_ptr + row * kr_stride + offs_r)
            tl.store(out_ptr + row * head + NOPE + offs_r, v_r.to(tl.float8e4nv))
    else:
        zero_n = tl.zeros([NOPE], dtype=tl.float32).to(tl.float8e4nv)
        tl.store(out_ptr + row * head + offs_n, zero_n)
        if ROPE > 0:
            offs_r = tl.arange(0, ROPE)
            zero_r = tl.zeros([ROPE], dtype=tl.float32).to(tl.float8e4nv)
            tl.store(out_ptr + row * head + NOPE + offs_r, zero_r)


def concat_cast_kv_fp8_pad(
    out: torch.Tensor,
    k: torch.Tensor,
    k_rope: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Fused non-prefix Q8KV8 KV prep: cast-concat k (nope latent) and k_rope
    directly into the persistent fp8 kv_buf and zero the trailing pad band —
    replaces the bf16 `_cat` materialization + `.copy_` cast + `.zero_()`
    tail (3 kernels + one [tokens, 576] bf16 alloc).  Same bf16->fp8
    store-cast the gather kernel uses (bit-identical bytes).

    ``out``: [total_rows, NOPE+ROPE] fp8 slice (total_rows = num_tokens + pad band);
    ``k``: [num_tokens, NOPE] bf16 view; ``k_rope``: [num_tokens, ROPE] bf16.
    """
    total_rows, head = out.shape
    nope = k.shape[-1]
    rope = k_rope.shape[-1]
    assert head == nope + rope and out.dtype == torch.float8_e4m3fn
    k2 = k.view(num_tokens, nope)
    kr2 = k_rope.view(num_tokens, rope)
    assert k2.stride(-1) == 1 and (rope == 0 or kr2.stride(-1) == 1)
    _concat_cast_kv_fp8_pad_kernel[(total_rows,)](
        out,
        k2,
        kr2,
        num_tokens,
        k2.stride(0),
        kr2.stride(0),
        NOPE=nope,
        ROPE=rope,
    )
    return out


@triton.jit
def _gather_cast_kv_bf16_paged_vec_kernel(
    kv_buffer_ptr,
    out_ptr,
    loc_ptr,
    num_tokens,
    total_rows,
    buffer_stride: tl.constexpr,
    out_stride: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)
    gathered = rows < num_tokens
    loc = tl.load(loc_ptr + rows, mask=gathered, other=0).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    src = tl.load(
        kv_buffer_ptr + loc[:, None] * buffer_stride + cols[None, :],
        mask=gathered[:, None],
        other=0.0,
    )
    # Rows past num_tokens load nothing and store that zero: they are the
    # -1-sentinel landing pad, so the trailing zero_ fuses into this kernel.
    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * out_stride + cols[None, :],
        src,
        mask=(rows < total_rows)[:, None],
    )


def gather_cast_kv_fp8_pad_paged(
    out: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    nope_dim: int,
) -> torch.Tensor:
    """Q8KV8 prefix KV prep for a bf16 MLA pool: gather rows [latent | rope] by
    token slot, store-cast them into the fp8 buffer, and zero the trailing
    -1-sentinel landing-pad rows.

    ``out``: [num_tokens + pad_rows, head_dim] fp8, contents arbitrary;
    ``kv_cache``: [slots, 1, head_dim] bf16;
    ``page_table_1_flattened``: [num_tokens] int32 slot ids.
    """
    head_dim = out.shape[-1]
    num_tokens = page_table_1_flattened.shape[0]
    assert out.dtype == torch.float8_e4m3fn and out.is_contiguous()
    assert kv_cache.dtype == torch.bfloat16 and kv_cache.shape[-1] == head_dim
    # The gather addresses the source as loc * stride(0) + arange(0, nope_dim),
    # so only stride(0) is passed; a non-unit last-dim stride would silently read
    # the wrong elements. concat_cast_kv_fp8_pad asserts the same invariant.
    assert kv_cache.stride(-1) == 1
    assert paged_layout(kv_cache) is None, (
        "gather_cast_kv_fp8_pad_paged reads a flat run of bf16 rows"
    )
    if head_dim == nope_dim and head_dim & (head_dim - 1) == 0:
        # NoPE: source and destination rows are both one contiguous HEAD_DIM run,
        # so gather, cast and pad-zeroing fit in one kernel.  The shared get
        # kernel below runs one program per token -- 131072 CTAs at a 128k
        # context -- and CTA count, not access width, is what binds there.
        total_rows = out.shape[0]
        _gather_cast_kv_bf16_paged_vec_kernel[
            (triton.cdiv(total_rows, _GATHER_TOKENS_PER_PROG),)
        ](
            kv_cache,
            out,
            page_table_1_flattened,
            num_tokens,
            total_rows,
            kv_cache.stride(0),
            out.stride(0),
            HEAD_DIM=head_dim,
            TOKENS_PER_PROG=_GATHER_TOKENS_PER_PROG,
            num_warps=4,
        )
        return out

    # Local import: mla_buffer reaches into sglang.srt.runtime_context, and this
    # module lives under sglang.kernels; importing it at module scope would make
    # every kernels-side consumer pull in srt at import time.
    from sglang.kernels.ops.kvcache.mla_buffer import get_mla_kv_buffer_triton

    if num_tokens > 0:
        rows = out[:num_tokens]
        get_mla_kv_buffer_triton(
            kv_cache,
            page_table_1_flattened,
            rows[:, :nope_dim],
            rows[:, nope_dim:] if head_dim > nope_dim else None,
        )
    out[num_tokens:].zero_()
    return out


_DEQUANT_FAST_TOKENS_PER_PROG = 4


def dequantize_k_cache_paged_dsa_dispatch(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
):
    """Serving entry: opt-in vectorized variant via SGLANG_DSA_DEQUANT_PAGED_FAST."""
    from sglang.srt.environ import envs

    # The fast entry needs packed, contiguous rows; paged buffers with gaps
    # between pages (non-contiguous) stay on the legacy route even when the
    # opt-in switch is on, so enabling it can never regress such callers.
    if envs.SGLANG_DSA_DEQUANT_PAGED_FAST.get() and quant_k_cache.is_contiguous():
        return dequantize_k_cache_paged_fast_dsa(
            quant_k_cache, page_table_1_flattened, group_size
        )
    return dequantize_k_cache_paged_dsa(
        quant_k_cache, page_table_1_flattened, group_size
    )


def dequantize_k_cache_paged_fast_dsa(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16-output variant of ``dequantize_k_cache_paged_dsa`` (vectorized).

    Same math as the legacy kernel (fp8 -> f32 * group scale -> bf16; rope is a
    bf16 copy), but one program handles TOKENS_PER_PROG whole rows so each
    thread moves 16 contiguous bytes per access instead of 1.
    Opt-in: the serving dispatcher (dequantize_k_cache_paged_dsa_dispatch)
    selects this entry when SGLANG_DSA_DEQUANT_PAGED_FAST is set, otherwise the
    legacy kernel. Requires a packed fp8_e4m3 cache with contiguous rows;
    callers must not route non-packed paged buffers (gaps between pages)
    through this entry.
    """
    dim_quant = quant_k_cache.shape[-1]
    assert quant_k_cache.dtype == torch.float8_e4m3fn
    assert group_size == 128, "fast dequant assumes 128-wide NoPE groups"
    dim_nope, dim_rope = _infer_dsa_dims(dim_quant)
    quant_k_cache = quant_k_cache.view((-1, dim_quant))
    num_tokens = page_table_1_flattened.shape[0]
    num_tiles = dim_nope // group_size
    out_dim = dim_nope + dim_rope
    if out is None:
        output = torch.empty(
            (num_tokens, 1, out_dim), dtype=torch.bfloat16, device=quant_k_cache.device
        )
    else:
        assert out.dtype == torch.bfloat16 and out.is_contiguous()
        assert out.device == quant_k_cache.device
        output = out.view(num_tokens, 1, out_dim)

    input_nope_q = quant_k_cache[:, :dim_nope]
    input_nope_s = quant_k_cache[:, dim_nope : dim_nope + num_tiles * 4].view(
        torch.float32
    )
    input_rope = quant_k_cache[:, dim_nope + num_tiles * 4 :].view(torch.bfloat16)

    grid = (triton.cdiv(num_tokens, _DEQUANT_FAST_TOKENS_PER_PROG),)
    _dequantize_k_cache_paged_fast_kernel[grid](
        output.view(-1, out_dim),
        input_nope_q,
        input_nope_s,
        input_rope,
        page_table_1_flattened,
        num_tokens,
        output.view(-1, out_dim).stride(0),
        input_nope_q.stride(0),
        input_nope_s.stride(0),
        input_rope.stride(0),
        NUM_NOPE_BLOCKS=num_tiles,
        NUM_NOPE_BLOCKS_P2=triton.next_power_of_2(num_tiles),
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        TOKENS_PER_PROG=_DEQUANT_FAST_TOKENS_PER_PROG,
        num_warps=4,
    )
    return output


@triton.jit
def _dequantize_k_cache_paged_fast_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    page_table_1_ptr,
    num_tokens: int,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    NUM_NOPE_BLOCKS_P2: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)
    in_range = offs_t < num_tokens
    paged = tl.load(page_table_1_ptr + offs_t, mask=in_range, other=0).to(tl.int64)
    offs_t64 = offs_t.to(tl.int64)

    # tl.arange needs a power-of-two extent: iterate the padded group axis and
    # mask off the lanes beyond the real tile count.
    offs_g = tl.arange(0, NUM_NOPE_BLOCKS_P2)
    g_mask = offs_g < NUM_NOPE_BLOCKS
    offs_i = tl.arange(0, GROUP_SIZE)

    ptr_q = (
        input_nope_q_ptr
        + paged[:, None, None] * input_nope_q_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    q_mask = in_range[:, None, None] & g_mask[None, :, None]
    y_q = tl.load(ptr_q, mask=q_mask, other=0.0).to(tl.float32)
    ptr_s = input_nope_s_ptr + paged[:, None] * input_nope_s_stride_0 + offs_g[None, :]
    y_s = tl.load(ptr_s, mask=in_range[:, None] & g_mask[None, :], other=0.0)
    y = (y_q * y_s[:, :, None]).to(tl.bfloat16)
    dst_q = (
        output_ptr
        + offs_t64[:, None, None] * output_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    tl.store(dst_q, y, mask=q_mask)

    if DIM_ROPE > 0:
        offs_r = tl.arange(0, DIM_ROPE)
        src_r = input_rope_ptr + paged[:, None] * input_rope_stride_0 + offs_r[None, :]
        data = tl.load(src_r, mask=in_range[:, None], other=0.0)
        dst_r = (
            output_ptr
            + offs_t64[:, None] * output_stride_0
            + DIM_NOPE
            + offs_r[None, :]
        )
        tl.store(dst_r, data, mask=in_range[:, None])
