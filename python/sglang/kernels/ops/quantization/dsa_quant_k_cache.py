import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.kvcache.paged_rows import paged_layout, paged_row_offset


def fp8_ds_mla_row_width(d_nope: int, d_rope: int) -> int:
    """Bytes per fp8_ds_mla KV row: FP8 NoPE, FP32 scale per 128 NoPE, BF16 RoPE."""
    return d_nope + 4 * (d_nope // 128) + 2 * d_rope


def quantize_k_cache(cache_k, dv: int | None = None, scale_ue8m0: bool = False):
    return _quantize_k_cache_fast_wrapped(cache_k, dv=dv, scale_ue8m0=scale_ue8m0)


def quantize_k_cache_separate(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    tile_size: int = 128,
    scale_ue8m0: bool = False,
):
    """
    Quantize k_nope and k_rope separately without concat, returns two tensors.

    This avoids the concat operation and enables direct reuse of set_mla_kv_buffer_triton
    by returning two separate byte tensors for the nope and rope parts.

    Args:
        k_nope: (num_tokens, dim_nope) or (num_tokens, 1, dim_nope)
                dim_nope must be divisible by 128
        k_rope: (num_tokens, dim_rope) or (num_tokens, 1, dim_rope)
                Must have dim_rope=64 for FP8 MLA quantization, or dim_rope=0
                for no-PE MLA (empty rope); None is treated
                the same as an empty rope.
        tile_size: quantization tile size (default 128)
        scale_ue8m0: round each tile scale up to a power of two (1e-4 floor), as
            the reference fp8_ds_mla cache writer does

    Returns:
        Tuple of (nope_part, rope_part) where:
        - nope_part: uint8 view containing [nope_fp8 | one FP32 scale per tile]
        - rope_part: uint8 view containing the raw BF16 RoPE bytes
                     (empty, (num_tokens, 1, 0), when dim_rope=0)

        These two tensors can be directly passed to set_mla_kv_buffer_triton(kv_buffer, loc, nope_part, rope_part)
    """
    # Squeeze middle dimension if present
    k_nope_2d = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    if k_rope is None or k_rope.numel() == 0:
        k_rope_2d = torch.empty(
            (k_nope_2d.shape[0], 0), dtype=k_nope_2d.dtype, device=k_nope_2d.device
        )
    else:
        k_rope_2d = k_rope.squeeze(1) if k_rope.ndim == 3 else k_rope

    num_tokens = k_nope_2d.shape[0]
    dim_nope = k_nope_2d.shape[1]
    dim_rope = k_rope_2d.shape[1]

    # Validate dimensions for FP8 MLA
    if dim_nope % tile_size != 0:
        raise ValueError(
            f"Expected dim_nope divisible by {tile_size} for FP8 MLA, got {dim_nope}"
        )
    if dim_rope not in (0, 64):
        raise ValueError(f"Expected dim_rope=64 (or 0 for no-PE MLA), got {dim_rope}")
    if k_rope_2d.shape[0] != num_tokens:
        raise ValueError(
            f"k_nope and k_rope must have same num_tokens, got {num_tokens} vs {k_rope_2d.shape[0]}"
        )

    return _quantize_k_cache_fast_separate(
        k_nope=k_nope_2d,
        k_rope=k_rope_2d,
        group_size=tile_size,
        scale_ue8m0=scale_ue8m0,
    )


def _quantize_k_cache_fast_wrapped(
    input_k_cache: torch.Tensor,
    dv: int | None = None,
    tile_size: int = 128,
    scale_ue8m0: bool = False,
) -> torch.Tensor:
    # TODO the final API may be 2D instead of 4D, thus we convert them here
    num_blocks, block_size, _, dim_nope_and_rope = input_k_cache.shape
    assert tile_size == 128
    if dv is None:
        if dim_nope_and_rope == 256:
            dv = 256
        elif dim_nope_and_rope == 512 + 64:
            dv = 512
        else:
            raise ValueError(
                "Cannot infer FP8 MLA NoPE width from total width "
                f"{dim_nope_and_rope}; pass dv explicitly"
            )
    if dv % tile_size != 0 or dv > dim_nope_and_rope:
        raise ValueError(f"Invalid dv={dv} for input width {dim_nope_and_rope}")
    input_k_cache = input_k_cache.view((-1, dim_nope_and_rope))

    # TODO deliberately split into two tensors, then upstream can provide the two tensors instead of concat into one
    k_nope = input_k_cache[:, :dv]
    k_rope = input_k_cache[:, dv:]

    output = _quantize_k_cache_fast(
        k_nope=k_nope, k_rope=k_rope, scale_ue8m0=scale_ue8m0
    )

    return output.view(num_blocks, block_size, 1, -1)


def _quantize_k_cache_fast(
    k_nope, k_rope, group_size: int = 128, scale_ue8m0: bool = False
):
    """
    :param k_nope: (num_tokens, dim_nope 512)
    :param k_rope: (num_tokens, dim_rope 64)
    """

    assert k_nope.dtype == torch.bfloat16
    assert k_rope.dtype == torch.bfloat16

    num_tokens, dim_nope = k_nope.shape
    num_tokens_, dim_rope = k_rope.shape
    assert num_tokens == num_tokens_
    assert dim_nope % group_size == 0
    assert dim_rope in (0, 64)
    assert k_nope.dtype == k_rope.dtype
    num_tiles = dim_nope // group_size

    assert k_nope.stride(1) == 1
    assert k_rope.stride(1) == 1

    output = torch.empty(
        (num_tokens, dim_nope + num_tiles * 4 + k_rope.element_size() * dim_rope),
        dtype=torch.float8_e4m3fn,
        device=k_nope.device,
    )
    output_nope_q = output[..., :dim_nope]
    output_nope_s = output[..., dim_nope : dim_nope + num_tiles * 4].view(torch.float32)
    output_rope = output[..., dim_nope + num_tiles * 4 :].view(torch.bfloat16)

    num_blocks_per_token = num_tiles + triton.cdiv(dim_rope, group_size)

    assert dim_nope % group_size == 0
    NUM_NOPE_BLOCKS = dim_nope // group_size

    _quantize_k_cache_fast_kernel[(num_tokens, num_blocks_per_token)](
        output_nope_q,
        output_nope_s,
        output_rope,
        k_nope,
        k_rope,
        output_nope_q.stride(0),
        output_nope_s.stride(0),
        output_rope.stride(0),
        k_nope.stride(0),
        k_rope.stride(0),
        NUM_NOPE_BLOCKS=NUM_NOPE_BLOCKS,
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        SCALE_UE8M0=scale_ue8m0,
    )

    return output


def _quantize_k_cache_fast_separate(
    k_nope, k_rope, group_size: int = 128, scale_ue8m0: bool = False
):
    """
    Quantize k_nope and k_rope in a single Triton kernel, directly outputting two separate tensors.

    This avoids packing/unpacking and enables direct use with set_mla_kv_buffer_triton.

    :param k_nope: (num_tokens, dim_nope) bfloat16; width divisible by 128
    :param k_rope: (num_tokens, dim_rope) bfloat16; width 0 or 64
    :param group_size: quantization tile size (default 128, kernel is tuned for this value)
    :return: Tuple of (nope_part_u8, rope_part_u8)
        - nope_part_u8: (num_tokens, 1, nope_part_bytes) uint8, layout [nope_fp8(dim_nope) | scales(num_tiles*4)]
        - rope_part_u8: (num_tokens, 1, rope_part_bytes) uint8, layout [rope_bf16_bytes(dim_rope*2)]
    """
    num_tokens, dim_nope = k_nope.shape
    num_tokens_, dim_rope = k_rope.shape

    assert num_tokens == num_tokens_, f"k_nope and k_rope must have same num_tokens"

    # gfx950: the kernel addresses rows by stride, so column slices of the kv_a
    # output (k_rope) need no copy, only a packed inner dim.
    if k_nope.stride(-1) != 1:
        k_nope = k_nope.contiguous()
    if dim_rope > 0 and k_rope.stride(-1) != 1:
        k_rope = k_rope.contiguous()

    num_tiles = dim_nope // group_size

    # Calculate byte sizes based on validated dimensions
    # nope_part: [FP8 quantized data (dim_nope bytes)] + [FP32 scales (num_tiles * 4 bytes)]
    # rope_part: [BF16 raw data (dim_rope * 2 bytes)]
    nope_part_bytes = (
        dim_nope + num_tiles * 4
    )  # e.g., 512 + 4*4 = 528 for dim_nope=512, group_size=128
    rope_part_bytes = (
        dim_rope * k_rope.element_size()
    )  # e.g., 64 * 2 = 128 for dim_rope=64, BF16

    # Allocate two separate output buffers (as uint8 for direct byte-level access)
    nope_part_u8 = torch.empty(
        (num_tokens, nope_part_bytes), dtype=torch.uint8, device=k_nope.device
    )
    rope_part_u8 = torch.empty(
        (num_tokens, rope_part_bytes), dtype=torch.uint8, device=k_rope.device
    )

    # Create typed views for the kernel to write into
    # Fixed byte layout for nope_part: [nope_fp8 (dim_nope bytes) | scales_fp32 (num_tiles*4 bytes)]
    # Fixed byte layout for rope_part: [rope_bf16 (dim_rope*2 bytes)]
    nope_q_view = nope_part_u8[:, :dim_nope].view(torch.float8_e4m3fn)
    nope_s_view = nope_part_u8[:, dim_nope:].view(torch.float32)
    if dim_rope > 0:
        rope_view = rope_part_u8.view(torch.bfloat16)
    else:
        rope_view = torch.empty(
            (num_tokens, 0), dtype=torch.bfloat16, device=k_rope.device
        )

    # Kernel launch parameters
    num_blocks_per_token = triton.cdiv(dim_nope + dim_rope, group_size)
    NUM_NOPE_BLOCKS = dim_nope // group_size

    # Use the same kernel as _quantize_k_cache_fast (reuse existing implementation)
    _quantize_k_cache_fast_kernel[(num_tokens, num_blocks_per_token)](
        nope_q_view,
        nope_s_view,
        rope_view,
        k_nope,
        k_rope,
        nope_q_view.stride(0),
        nope_s_view.stride(0),
        rope_view.stride(0),
        k_nope.stride(0),
        k_rope.stride(0),
        NUM_NOPE_BLOCKS=NUM_NOPE_BLOCKS,
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        SCALE_UE8M0=scale_ue8m0,
    )

    # Add middle dimension for compatibility with set_mla_kv_buffer_triton
    return nope_part_u8.unsqueeze(1), rope_part_u8.unsqueeze(1)


@triton.jit
def _quantize_k_cache_fast_kernel(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    raw_block_id = tl.program_id(1)

    if raw_block_id < NUM_NOPE_BLOCKS:
        # a. quant nope
        effective_block_id = raw_block_id

        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_NOPE
        ptr = k_nope_ptr + token_id * k_nope_stride_0 + offs

        y = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

        # the ref impl do not have a `tl.maximum(... eps)`, so we remove it here
        y_s = tl.max(tl.abs(y)) / FP8_MAX
        if SCALE_UE8M0:
            # exp2(ceil(log2(max(s, 1e-4)))) on the exponent bits, so exact
            # powers of two stay put
            y_s_bits = tl.maximum(y_s, 1e-4).to(tl.int32, bitcast=True)
            y_s_exp = (y_s_bits >> 23) + ((y_s_bits & 0x7FFFFF) != 0).to(tl.int32)
            y_s = (y_s_exp << 23).to(tl.float32, bitcast=True)
        y_s_inv = 1.0 / y_s
        y_q = tl.clamp(y * y_s_inv, FP8_MIN, FP8_MAX).to(
            output_nope_q_ptr.dtype.element_ty
        )

        dst_q_ptr = output_nope_q_ptr + token_id * output_nope_q_stride_0 + offs
        dst_s_ptr = (
            output_nope_s_ptr + token_id * output_nope_s_stride_0 + effective_block_id
        )

        tl.store(dst_q_ptr, y_q, mask=mask)
        tl.store(dst_s_ptr, y_s)
    else:
        # b. copy rope
        effective_block_id = raw_block_id - NUM_NOPE_BLOCKS

        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_ROPE

        src_ptr = k_rope_ptr + token_id * k_rope_stride_0 + offs
        dst_ptr = output_rope_ptr + token_id * output_rope_stride_0 + offs

        data = tl.load(src_ptr, mask=mask)
        tl.store(dst_ptr, data, mask=mask)


def quantize_and_set_mla_kv_buffer(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor | None,
    *,
    tile_size: int = 128,
    scale_ue8m0: bool = False,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
    reserved_skip_index: int = 0,
) -> None:
    """Fuse FP8 quantization of k_nope/k_rope with scatter into kv_buffer."""
    k_nope_2d = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    if k_rope is None or k_rope.numel() == 0:
        dim_rope = 0
        k_rope_2d = torch.empty(
            (k_nope_2d.shape[0], 0),
            dtype=k_nope_2d.dtype,
            device=k_nope_2d.device,
        )
    else:
        k_rope_2d = k_rope.squeeze(1) if k_rope.ndim == 3 else k_rope
        dim_rope = k_rope_2d.shape[1]

    num_tokens = k_nope_2d.shape[0]
    dim_nope = k_nope_2d.shape[1]
    if dim_nope % tile_size != 0:
        raise ValueError(
            f"Expected dim_nope divisible by {tile_size} for FP8 MLA, got {dim_nope}"
        )
    if dim_rope not in (0, 64):
        raise ValueError(f"Expected dim_rope=64 (or 0 for no-PE MLA), got {dim_rope}")
    if dim_rope > 0 and k_rope_2d.shape[0] != num_tokens:
        raise ValueError(
            f"k_nope and k_rope must have same num_tokens, "
            f"got {num_tokens} vs {k_rope_2d.shape[0]}"
        )
    if loc.numel() != num_tokens:
        raise ValueError(
            f"Expected loc.numel() == num_tokens, got {loc.numel()} vs {num_tokens}"
        )
    assert k_nope_2d.dtype == torch.bfloat16
    assert dim_rope == 0 or k_rope_2d.dtype == torch.bfloat16
    if num_tokens == 0:
        return

    from sglang.srt.platforms import current_platform

    if not current_platform.capabilities.supports_triton:
        from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_naive

        nope_u8, rope_u8 = quantize_k_cache_separate(
            k_nope, k_rope, tile_size=tile_size, scale_ue8m0=scale_ue8m0
        )
        set_mla_kv_buffer_naive(
            kv_buffer,
            loc,
            nope_u8,
            rope_u8,
            reserved_skip_index=reserved_skip_index,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
        )
        return

    if k_nope_2d.stride(-1) != 1:
        k_nope_2d = k_nope_2d.contiguous()
    if dim_rope > 0 and k_rope_2d.stride(-1) != 1:
        k_rope_2d = k_rope_2d.contiguous()

    kv_u8 = kv_buffer.view(torch.uint8)
    paged = paged_layout(kv_u8)
    if paged is None:
        row_stride = (
            kv_u8.stride(1)
            if kv_u8.ndim == 4 and kv_u8.shape[1] > 1
            else kv_u8.stride(0)
        )
        page_size, page_stride = 1, 0
    else:
        assert dcp_world_size == 1, "a paged buffer holds rank-local rows"
        page_size, page_stride, row_stride = paged
    assert kv_u8.shape[-1] == fp8_ds_mla_row_width(dim_nope, dim_rope)

    num_nope_blocks = dim_nope // tile_size
    num_blocks_per_token = num_nope_blocks + triton.cdiv(dim_rope, tile_size)
    k_rope_ptr = k_rope_2d if dim_rope > 0 else k_nope_2d
    k_rope_stride_0 = k_rope_2d.stride(0) if dim_rope > 0 else 0
    _quantize_and_set_mla_kv_buffer_kernel[(num_tokens, num_blocks_per_token)](
        kv_u8,
        loc,
        k_nope_2d,
        k_rope_ptr,
        reserved_skip_index,
        row_stride,
        page_stride,
        k_nope_2d.stride(0),
        k_rope_stride_0,
        PAGE_SIZE=page_size,
        DCP_RANK=dcp_rank,
        DCP_WORLD_SIZE=dcp_world_size,
        NUM_NOPE_BLOCKS=num_nope_blocks,
        GROUP_SIZE=tile_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        SCALE_UE8M0=scale_ue8m0,
        **({"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
    )


@triton.jit
def _quantize_and_set_mla_kv_buffer_kernel(
    kv_u8_ptr,
    loc_ptr,
    k_nope_ptr,
    k_rope_ptr,
    reserved_skip_index: int,
    row_stride: int,
    page_stride: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    PAGE_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    DCP_WORLD_SIZE: tl.constexpr,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    USE_GDC: tl.constexpr = False,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    raw_block_id = tl.program_id(1)

    dst_loc = tl.load(loc_ptr + token_id).to(tl.int64)
    is_valid = (dst_loc != reserved_skip_index) & (dst_loc % DCP_WORLD_SIZE == DCP_RANK)
    if is_valid:
        safe_loc = dst_loc // DCP_WORLD_SIZE
        row_off = paged_row_offset(
            safe_loc,
            page_stride.to(tl.int64),
            row_stride.to(tl.int64),
            PAGE_SIZE,
        )
        if raw_block_id < NUM_NOPE_BLOCKS:
            effective_block_id = raw_block_id
            offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
            mask = offs < DIM_NOPE
            ptr = k_nope_ptr + token_id * k_nope_stride_0.to(tl.int64) + offs
            y = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
            y_s = tl.max(tl.abs(y)) / FP8_MAX
            if SCALE_UE8M0:
                y_s_bits = tl.maximum(y_s, 1e-4).to(tl.int32, bitcast=True)
                y_s_exp = (y_s_bits >> 23) + ((y_s_bits & 0x7FFFFF) != 0).to(tl.int32)
                y_s = (y_s_exp << 23).to(tl.float32, bitcast=True)
            y_s_inv = 1.0 / y_s
            y_q = tl.clamp(y * y_s_inv, FP8_MIN, FP8_MAX).to(tl.float8e4nv)
            y_q_u8 = y_q.to(tl.uint8, bitcast=True)
            tl.store(kv_u8_ptr + row_off + offs, y_q_u8, mask=mask)
            dst_s_ptr = (kv_u8_ptr + row_off + DIM_NOPE).to(
                tl.pointer_type(tl.float32)
            ) + effective_block_id
            tl.store(dst_s_ptr, y_s)
        else:
            effective_block_id = raw_block_id - NUM_NOPE_BLOCKS
            offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
            mask = offs < DIM_ROPE
            src_ptr = k_rope_ptr + token_id * k_rope_stride_0.to(tl.int64) + offs
            dst_rope_ptr = (kv_u8_ptr + row_off + DIM_NOPE + NUM_NOPE_BLOCKS * 4).to(
                tl.pointer_type(tl.bfloat16)
            ) + offs
            data = tl.load(src_ptr, mask=mask)
            tl.store(dst_rope_ptr, data, mask=mask)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()
