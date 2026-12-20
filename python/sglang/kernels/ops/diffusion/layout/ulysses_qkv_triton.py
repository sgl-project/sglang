# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_MAX_INT32 = 2**31 - 1

# Devices with a Triton backend for this kernel. "cuda" also covers ROCm.
_SUPPORTED_DEVICE_TYPES = ("cuda", "xpu")


@triton.jit(do_not_specialize=["rows"])
def _pack_qkv_destination_major_kernel(
    output_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    total_elements,
    rows,
    local_heads,
    head_size,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    IDX64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if IDX64:
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(
            0, BLOCK_SIZE
        ).to(tl.int64)
    else:
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    dim = offsets % head_size
    head_slot = offsets // head_size
    local_head = head_slot % local_heads
    row_slot = head_slot // local_heads
    row = row_slot % rows
    destination = row_slot // rows
    global_head = destination * local_heads + local_head

    q = tl.load(
        q_ptr + row * stride_q_row + global_head * stride_q_head + dim,
        mask=mask,
    )
    k = tl.load(
        k_ptr + row * stride_k_row + global_head * stride_k_head + dim,
        mask=mask,
    )
    v = tl.load(
        v_ptr + row * stride_v_row + global_head * stride_v_head + dim,
        mask=mask,
    )
    output_base = head_slot * (3 * head_size) + dim
    tl.store(output_ptr + output_base, q, mask=mask)
    tl.store(output_ptr + output_base + head_size, k, mask=mask)
    tl.store(output_ptr + output_base + 2 * head_size, v, mask=mask)


@replay_launches
def pack_qkv_destination_major(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack matching ``[rows, global_heads, head_size]`` Q/K/V tensors."""
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have the same 3D shape")
    if not all(t.device.type in _SUPPORTED_DEVICE_TYPES for t in (q, k, v)):
        raise ValueError(
            f"q, k, and v must be on one of {_SUPPORTED_DEVICE_TYPES}, "
            f"got {q.device.type}"
        )
    if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype):
        raise ValueError("q, k, and v must have the same device and dtype")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q, k, and v must be contiguous in head_size")
    if world_size < 1 or q.shape[1] % world_size != 0:
        raise ValueError("world_size must be positive and divide global_heads")

    rows, global_heads, head_size = q.shape
    local_heads = global_heads // world_size
    expected_shape = (world_size, rows, local_heads, 3 * head_size)
    if out is not None:
        if not (
            out.shape == expected_shape
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.device == q.device
        ):
            raise ValueError(
                "out must be a contiguous tensor with the expected shape, "
                "device, and dtype"
            )
        output = out
    else:
        output = torch.empty(
            expected_shape,
            dtype=q.dtype,
            device=q.device,
        )
    total_elements = rows * global_heads * head_size
    if total_elements == 0:
        return output

    # Input views may be strided (e.g. slices of a fused qkv projection), so
    # bound each tensor by one past the largest element offset it is addressed at.
    max_offset = max(
        output.numel(),
        *(
            (rows - 1) * t.stride(0) + (global_heads - 1) * t.stride(1) + head_size
            for t in (q, k, v)
        ),
    )
    block_size = 1024
    with torch.get_device_module().device(q.device):
        _pack_qkv_destination_major_kernel[(triton.cdiv(total_elements, block_size),)](
            output,
            q,
            k,
            v,
            total_elements,
            rows,
            local_heads,
            head_size,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            IDX64=max_offset > _MAX_INT32,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    return output


_NORM_ROPE_HEAD_SIZE = 128
_NORM_ROPE_VECTORS_PER_PROGRAM = 4


@triton.jit(do_not_specialize=["num_vectors", "total_rows", "row_offset"])
def _pack_qkv_norm_rope_kernel(
    output_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    rope_ptr,
    num_vectors,
    num_heads,
    global_heads,
    local_heads,
    total_rows,
    row_offset,
    stride_q_row,
    stride_k_row,
    stride_v_row,
    eps,
    HEAD_SIZE: tl.constexpr,
    BLOCK_VECTORS: tl.constexpr,
    ROPE_HALVES: tl.constexpr,
    ROUND_NORM: tl.constexpr,
):
    vector = tl.program_id(0).to(tl.int64) * BLOCK_VECTORS + tl.arange(
        0, BLOCK_VECTORS
    ).to(tl.int64)
    cols = tl.arange(0, HEAD_SIZE)
    mask = (vector < num_vectors)[:, None]
    segment_row = vector // global_heads
    head = vector % global_heads
    row = row_offset + segment_row
    dtype = output_ptr.dtype.element_ty

    # Padding heads past num_heads load zeros, which the norm and RoPE keep zero.
    load_mask = mask & (head < num_heads)[:, None]
    head_offset = head[:, None] * HEAD_SIZE + cols[None, :]
    q = tl.load(
        q_ptr + segment_row[:, None] * stride_q_row + head_offset,
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        k_ptr + segment_row[:, None] * stride_k_row + head_offset,
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        v_ptr + segment_row[:, None] * stride_v_row + head_offset,
        mask=load_mask,
        other=0.0,
    )

    q_weight = tl.load(q_weight_ptr + cols).to(tl.float32)[None, :]
    k_weight = tl.load(k_weight_ptr + cols).to(tl.float32)[None, :]
    if ROUND_NORM:
        # Rounded after the normalization and after the weight, like eager.
        q = (q / tl.sqrt(tl.sum(q * q, axis=1) / HEAD_SIZE + eps)[:, None]).to(dtype)
        k = (k / tl.sqrt(tl.sum(k * k, axis=1) / HEAD_SIZE + eps)[:, None]).to(dtype)
        q = (q.to(tl.float32) * q_weight).to(dtype)
        k = (k.to(tl.float32) * k_weight).to(dtype)
    else:
        # Kept in fp32 until the rotated output, like fused_inplace_qknorm_rope.
        q_rstd = tl.rsqrt(tl.sum(q * q, axis=1) / HEAD_SIZE + eps)
        k_rstd = tl.rsqrt(tl.sum(k * k, axis=1) / HEAD_SIZE + eps)
        q = q * (q_rstd[:, None] * q_weight)
        k = k * (k_rstd[:, None] * k_weight)

    # Interleaved (non-NeoX) rotation. The table row holds (cos, sin) per pair,
    # or with ROPE_HALVES all cos values and then all sin values.
    if ROPE_HALVES:
        pairs = tl.arange(0, HEAD_SIZE // 2)
        rope_row = rope_ptr + row[:, None] * HEAD_SIZE + pairs[None, :]
        cos = tl.load(rope_row, mask=mask, other=0.0)
        sin = tl.load(rope_row + HEAD_SIZE // 2, mask=mask, other=0.0)
    else:
        rotation = tl.load(
            rope_ptr + row[:, None] * HEAD_SIZE + cols[None, :], mask=mask, other=0.0
        )
        cos, sin = tl.split(tl.reshape(rotation, (BLOCK_VECTORS, HEAD_SIZE // 2, 2)))
    q_re, q_im = tl.split(
        tl.reshape(q.to(tl.float32), (BLOCK_VECTORS, HEAD_SIZE // 2, 2))
    )
    k_re, k_im = tl.split(
        tl.reshape(k.to(tl.float32), (BLOCK_VECTORS, HEAD_SIZE // 2, 2))
    )
    q = tl.reshape(
        tl.join(q_re * cos - q_im * sin, q_re * sin + q_im * cos),
        (BLOCK_VECTORS, HEAD_SIZE),
    )
    k = tl.reshape(
        tl.join(k_re * cos - k_im * sin, k_re * sin + k_im * cos),
        (BLOCK_VECTORS, HEAD_SIZE),
    )

    destination = head // local_heads
    local_head = head % local_heads
    base = ((destination * total_rows + row) * local_heads + local_head) * (
        3 * HEAD_SIZE
    )
    out = output_ptr + base[:, None] + cols[None, :]
    tl.store(out, q.to(dtype), mask=mask)
    tl.store(out + HEAD_SIZE, k.to(dtype), mask=mask)
    tl.store(out + 2 * HEAD_SIZE, v, mask=mask)


def _norm_rope_segment_ok(segment, num_heads, dtype, device) -> bool:
    q, k, v, q_weight, k_weight = segment
    if not all(t.dim() == 3 for t in (q, k, v)) or not (q.shape == k.shape == v.shape):
        return False
    rows, heads, head_size = q.shape
    return (
        heads == num_heads
        and head_size == _NORM_ROPE_HEAD_SIZE
        and all(
            t.dtype == dtype
            and t.device == device
            and t.stride(-1) == 1
            and t.stride(-2) == _NORM_ROPE_HEAD_SIZE
            for t in (q, k, v)
        )
        and all(
            w.shape == (_NORM_ROPE_HEAD_SIZE,)
            and w.dtype == dtype
            and w.device == device
            and w.is_contiguous()
            for w in (q_weight, k_weight)
        )
    )


def can_use_pack_qkv_norm_rope(
    segments,
    rope: torch.Tensor,
    world_size: int,
    padded_heads: int | None = None,
) -> bool:
    """Whether ``pack_qkv_norm_rope_destination_major`` serves these inputs."""
    if not segments:
        return False
    first = segments[0][0]
    if first.dim() != 3 or first.device.type != "cuda":
        return False
    num_heads = first.shape[1]
    global_heads = num_heads if padded_heads is None else padded_heads
    total_rows = sum(segment[0].shape[0] for segment in segments)
    return (
        first.dtype in (torch.float16, torch.bfloat16)
        and world_size >= 1
        and global_heads >= num_heads
        and global_heads % world_size == 0
        and total_rows > 0
        and rope.dtype == torch.float32
        and rope.device == first.device
        and rope.is_contiguous()
        and rope.shape
        in (
            (total_rows, _NORM_ROPE_HEAD_SIZE // 2, 2),
            (total_rows, _NORM_ROPE_HEAD_SIZE),
        )
        and all(
            _norm_rope_segment_ok(segment, num_heads, first.dtype, first.device)
            for segment in segments
        )
    )


def pack_qkv_norm_rope_destination_major(
    segments,
    rope: torch.Tensor,
    eps: float,
    world_size: int,
    out: torch.Tensor | None = None,
    padded_heads: int | None = None,
    round_norm_before_rope: bool = True,
) -> torch.Tensor:
    """RMSNorm + interleaved RoPE on Q/K, packed with V for the Ulysses exchange.

    ``segments`` lists ``(q, k, v, q_weight, k_weight)`` in token order, each
    Q/K/V a ``[rows_i, global_heads, 128]`` view with unit head-dim stride and
    heads 128 apart (e.g. slices of a fused QKV projection), so text and image
    segments with their own norm weights are joined by the pack itself. ``rope``
    is the real view ``[sum(rows_i), 64, 2]`` of the complex rotation table, or
    ``[sum(rows_i), 128]`` holding the 64 cos values and then the 64 sin values. The
    output layout matches ``pack_qkv_destination_major`` on the normalized and
    rotated Q/K. The rounding points follow the eager chain; the RMS reduction
    order differs, so the result matches eager to rounding error. Without
    ``round_norm_before_rope``, Q/K stay in fp32 from the norm to the rotated
    output, as in ``fused_inplace_qknorm_rope``. With
    ``padded_heads``, the output holds that many heads and the heads past the
    input's are zero, as if Q/K/V were zero-padded before the pack.
    """
    if not can_use_pack_qkv_norm_rope(segments, rope, world_size, padded_heads):
        raise ValueError("invalid input for pack_qkv_norm_rope_destination_major")
    first = segments[0][0]
    num_heads = first.shape[1]
    global_heads = num_heads if padded_heads is None else padded_heads
    local_heads = global_heads // world_size
    total_rows = rope.shape[0]
    expected_shape = (world_size, total_rows, local_heads, 3 * _NORM_ROPE_HEAD_SIZE)
    if out is None:
        out = torch.empty(expected_shape, dtype=first.dtype, device=first.device)
    elif not (
        out.shape == expected_shape
        and out.is_contiguous()
        and out.dtype == first.dtype
        and out.device == first.device
    ):
        raise ValueError("out must be a contiguous tensor with the expected shape")
    if out.numel() > _MAX_INT32:
        raise ValueError("pack_qkv_norm_rope_destination_major uses 32-bit offsets")

    row_offset = 0
    with torch.get_device_module().device(first.device):
        for q, k, v, q_weight, k_weight in segments:
            num_vectors = q.shape[0] * global_heads
            if num_vectors:
                _pack_qkv_norm_rope_kernel[
                    (triton.cdiv(num_vectors, _NORM_ROPE_VECTORS_PER_PROGRAM),)
                ](
                    out,
                    q,
                    k,
                    v,
                    q_weight,
                    k_weight,
                    rope,
                    num_vectors,
                    num_heads,
                    global_heads,
                    local_heads,
                    total_rows,
                    row_offset,
                    q.stride(0),
                    k.stride(0),
                    v.stride(0),
                    eps,
                    HEAD_SIZE=_NORM_ROPE_HEAD_SIZE,
                    BLOCK_VECTORS=_NORM_ROPE_VECTORS_PER_PROGRAM,
                    ROPE_HALVES=rope.dim() == 2,
                    ROUND_NORM=round_norm_before_rope,
                    num_warps=4,
                )
            row_offset += q.shape[0]
    return out


@triton.jit(do_not_specialize=["rows"])
def _pack_qkv_rownorm_rope_kernel(
    output_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    rope_ptr,
    q_bias_ptr,
    k_bias_ptr,
    v_bias_ptr,
    rows,
    local_heads,
    stride_q_row,
    stride_k_row,
    stride_v_row,
    head_stride,
    role_stride,
    eps,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, HEADS_PAD)
    cols = tl.arange(0, HEAD_SIZE)
    pairs = tl.arange(0, HEAD_SIZE // 2)
    mask = (heads < HEADS)[:, None]
    offset = heads[:, None] * HEAD_SIZE + cols[None, :]
    dtype = output_ptr.dtype.element_ty

    # [cos | sin] row of the rotation table, shared by every head.
    cos = tl.load(rope_ptr + row * HEAD_SIZE + pairs)[None, :]
    sin = tl.load(rope_ptr + row * HEAD_SIZE + HEAD_SIZE // 2 + pairs)[None, :]

    destination = heads // local_heads
    local_head = heads % local_heads
    base = ((destination * rows + row) * local_heads + local_head) * head_stride
    out = output_ptr + base[:, None] + cols[None, :]

    for part in tl.static_range(2):
        x_ptr = q_ptr if part == 0 else k_ptr
        weight_ptr = q_weight_ptr if part == 0 else k_weight_ptr
        stride = stride_q_row if part == 0 else stride_k_row
        x = tl.load(x_ptr + row * stride + offset, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            # Rounded to the input dtype as the separate eager bias add does.
            bias_ptr = q_bias_ptr if part == 0 else k_bias_ptr
            bias = tl.load(bias_ptr + offset, mask=mask, other=0.0).to(tl.float32)
            x = (x + bias).to(dtype).to(tl.float32)
        # One RMS over every head of the row, kept in fp32 until the rotated output.
        rstd = tl.rsqrt(
            tl.sum(tl.sum(x * x, axis=1), axis=0) / (HEADS * HEAD_SIZE) + eps
        )
        weight = tl.load(weight_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        x = x * (rstd * weight)
        x_re, x_im = tl.split(tl.reshape(x, (HEADS_PAD, HEAD_SIZE // 2, 2)))
        x = tl.reshape(
            tl.join(x_re * cos - x_im * sin, x_re * sin + x_im * cos),
            (HEADS_PAD, HEAD_SIZE),
        )
        tl.store(out + part * role_stride, x.to(dtype), mask=mask)

    v = tl.load(v_ptr + row * stride_v_row + offset, mask=mask, other=0.0)
    if HAS_BIAS:
        bias = tl.load(v_bias_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        v = (v.to(tl.float32) + bias).to(dtype)
    tl.store(out + 2 * role_stride, v, mask=mask)


def can_use_pack_qkv_rownorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    world_size: int,
) -> bool:
    """Whether ``pack_qkv_rownorm_rope_destination_major`` serves these inputs."""
    if q.dim() != 3 or q.device.type != "cuda" or not (q.shape == k.shape == v.shape):
        return False
    rows, heads, head_size = q.shape
    hidden = heads * head_size
    return (
        q.dtype in (torch.float16, torch.bfloat16)
        and head_size == _NORM_ROPE_HEAD_SIZE
        and rows > 0
        and world_size >= 1
        and heads % world_size == 0
        and all(
            t.dtype == q.dtype
            and t.device == q.device
            and t.stride(-1) == 1
            and t.stride(-2) == head_size
            for t in (k, v)
        )
        and q.stride(-1) == 1
        and q.stride(-2) == head_size
        and all(
            w.shape == (hidden,)
            and w.dtype in (q.dtype, torch.float32)
            and w.device == q.device
            and w.is_contiguous()
            for w in (q_weight, k_weight)
        )
        and rope.dtype == torch.float32
        and rope.device == q.device
        and rope.is_contiguous()
        and rope.shape == (rows, head_size)
    )


def pack_qkv_rownorm_rope_destination_major(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSNorm across all heads + interleaved RoPE on Q/K, packed with V.

    Q/K/V are ``[rows, heads, 128]`` views with unit head-dim stride and heads
    128 apart (e.g. slices of a fused QKV projection); ``q_weight``/``k_weight``
    are ``[heads * 128]``, the norm spanning the whole row as in Wan's
    ``rms_norm_across_heads``. ``rope`` is ``[rows, 128]`` holding the 64 cos
    values and then the 64 sin values. Q/K stay in fp32 from the norm to the
    rotated output; the output layout matches ``pack_qkv_destination_major``.
    """
    if not can_use_pack_qkv_rownorm_rope(q, k, v, q_weight, k_weight, rope, world_size):
        raise ValueError("invalid input for pack_qkv_rownorm_rope_destination_major")
    rows, heads, head_size = q.shape
    local_heads = heads // world_size
    expected_shape = (world_size, rows, local_heads, 3 * head_size)
    if out is None:
        out = torch.empty(expected_shape, dtype=q.dtype, device=q.device)
    elif not (
        out.shape == expected_shape
        and out.is_contiguous()
        and out.dtype == q.dtype
        and out.device == q.device
    ):
        raise ValueError("out must be a contiguous tensor with the expected shape")
    with torch.get_device_module().device(q.device):
        _pack_qkv_rownorm_rope_kernel[(rows,)](
            out,
            q,
            k,
            v,
            q_weight,
            k_weight,
            rope,
            q,
            q,
            q,
            rows,
            local_heads,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            3 * head_size,
            head_size,
            eps,
            HEADS=heads,
            HEADS_PAD=triton.next_power_of_2(heads),
            HEAD_SIZE=head_size,
            HAS_BIAS=False,
            num_warps=8,
        )
    return out


def rownorm_rope_qkv_planes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    *,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``pack_qkv_rownorm_rope_destination_major`` for one rank, written as planes.

    Arguments are as there; the optional ``[heads * 128]`` biases are added to
    Q/K/V first, rounded as a separate add would round. Returns
    ``[3, rows, heads, 128]``: the normalized and rotated Q and K and V, each
    plane a contiguous ``[rows, heads, 128]``.
    """
    biases = (q_bias, k_bias, v_bias)
    if any(b is None for b in biases) != all(b is None for b in biases):
        raise ValueError("pass all three biases or none")
    if q_bias is not None and not all(
        b.shape == (q.shape[1] * q.shape[2],)
        and b.dtype == q.dtype
        and b.is_contiguous()
        and b.device == q.device
        for b in biases
    ):
        raise ValueError(
            "biases must be contiguous [heads * head_size] in the input dtype"
        )
    if not can_use_pack_qkv_rownorm_rope(q, k, v, q_weight, k_weight, rope, 1):
        raise ValueError("invalid input for rownorm_rope_qkv_planes")
    rows, heads, head_size = q.shape
    out = torch.empty((3, rows, heads, head_size), dtype=q.dtype, device=q.device)
    with torch.get_device_module().device(q.device):
        _pack_qkv_rownorm_rope_kernel[(rows,)](
            out,
            q,
            k,
            v,
            q_weight,
            k_weight,
            rope,
            q if q_bias is None else q_bias,
            q if k_bias is None else k_bias,
            q if v_bias is None else v_bias,
            rows,
            heads,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            head_size,
            rows * heads * head_size,
            eps,
            HEADS=heads,
            HEADS_PAD=triton.next_power_of_2(heads),
            HEAD_SIZE=head_size,
            HAS_BIAS=q_bias is not None,
            num_warps=8,
        )
    return out


__all__ = [
    "rownorm_rope_qkv_planes",
    "can_use_pack_qkv_rownorm_rope",
    "pack_qkv_rownorm_rope_destination_major",
    "can_use_pack_qkv_norm_rope",
    "pack_qkv_destination_major",
    "pack_qkv_norm_rope_destination_major",
]
