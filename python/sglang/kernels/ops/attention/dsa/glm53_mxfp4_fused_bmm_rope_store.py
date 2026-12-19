"""Fused query absorb, GPT-J RoPE, and DSA MXFP4 cache store for GLM-5.3 decode.

One Triton grid runs the FP8 query absorb BMM and the per-token RoPE/store work.
The cache store writes the same 400-byte ``mxfp4_ds_mla`` rows as
``set_mla_kv_buffer_mxfp4``; the parity test compares the complete cache bytes.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import _encode_mxfp4_row

_NOPE = 512
_ROPE = 64
_ROW_BYTES = 400
_GROUP = 128


@triton.jit
def _gptj_rope(x, c, s, H: tl.constexpr):
    """Rotate ``x`` as [H, 64] with GPT-J interleaved cos/sin vectors."""
    even, odd = tl.split(tl.reshape(x, (H, 32, 2)))
    rotated_even = even * c[None, :] - odd * s[None, :]
    rotated_odd = odd * c[None, :] + even * s[None, :]
    return tl.reshape(tl.join(rotated_even, rotated_odd), (H, 64))


@triton.jit(do_not_specialize=["M", "num_store_rows", "num_slots", "bmm_programs"])
def _glm53_mxfp4_bmm_rope_store_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    q_out_ptr,
    q_pe_ptr,
    k_nope_ptr,
    k_pe_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    k_pe_out_ptr,
    cache_ptr,
    loc_ptr,
    M,
    K,
    num_store_rows,
    num_slots,
    bmm_programs,
    num_pid_n,
    stride_ah,
    stride_am,
    stride_ak,
    stride_bh,
    stride_bk,
    stride_bn,
    stride_qo_m,
    stride_qo_h,
    stride_qpe_m,
    stride_qpe_h,
    stride_kn_m,
    stride_kpe_m,
    stride_kpo_m,
    stride_cos,
    QH: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < bmm_programs:
        grid_mn = tl.cdiv(M, BLOCK_M) * num_pid_n
        head = (pid // grid_mn).to(tl.int64)
        tile = pid % grid_mn
        pid_m = tile // num_pid_n
        pid_n = tile % num_pid_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_ok = offs_m < M
        a_ptrs = (
            a_ptr
            + head * stride_ah
            + offs_m[:, None].to(tl.int64) * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            b_ptr
            + head * stride_bh
            + offs_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, tl.cdiv(K, BLOCK_K)):
            k_ok = offs_k < K - kk * BLOCK_K
            a = tl.load(a_ptrs, mask=m_ok[:, None] & k_ok[None, :], other=0.0).to(
                tl.float32
            )
            b = tl.load(b_ptrs, mask=k_ok[:, None], other=0.0, cache_modifier=".cg")
            amax = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-10)[:, None]
            a_scale = amax * (1.0 / DTYPE_MAX)
            aq = tl.clamp(a * (1.0 / a_scale), -DTYPE_MAX, DTYPE_MAX).to(
                b_ptr.dtype.element_ty
            )
            acc += tl.dot(aq, b) * a_scale
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        acc *= tl.load(b_scale_ptr)
        out_ptrs = (
            q_out_ptr
            + offs_m[:, None].to(tl.int64) * stride_qo_m
            + head * stride_qo_h
            + offs_n[None, :]
        )
        tl.store(
            out_ptrs,
            acc.to(q_out_ptr.dtype.element_ty),
            mask=m_ok[:, None] & (offs_n[None, :] < N),
        )
    else:
        row = (pid - bmm_programs).to(tl.int64)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        freq = tl.arange(0, 32)
        cos = tl.load(cos_ptr + pos * stride_cos + freq).to(tl.float32)
        sin = tl.load(sin_ptr + pos * stride_cos + freq).to(tl.float32)
        d = tl.arange(0, 64)
        heads = tl.arange(0, QH)
        if row < M:
            q_pe = tl.load(
                q_pe_ptr
                + row * stride_qpe_m
                + heads[:, None] * stride_qpe_h
                + d[None, :]
            ).to(tl.float32)
            q_rotated = _gptj_rope(q_pe, cos, sin, QH)
            tl.store(
                q_out_ptr
                + row * stride_qo_m
                + heads[:, None] * stride_qo_h
                + (N + d)[None, :],
                q_rotated.to(q_out_ptr.dtype.element_ty),
            )
        if row < num_store_rows:
            k_pe = tl.load(k_pe_ptr + row * stride_kpe_m + d).to(tl.float32)
            k_rotated = tl.reshape(
                _gptj_rope(tl.reshape(k_pe, (1, 64)), cos, sin, 1), (64,)
            ).to(tl.bfloat16)
            tl.store(k_pe_out_ptr + row * stride_kpo_m + d, k_rotated)

            dst = tl.load(loc_ptr + row).to(tl.int64)
            valid = (dst > 0) & (dst < num_slots)
            x = tl.load(k_nope_ptr + row * stride_kn_m + tl.arange(0, 512)).to(
                tl.float32
            )
            packed, encoded, rope, _ = _encode_mxfp4_row(x, k_rotated)
            dst_ptr = cache_ptr + tl.where(valid, dst, 0) * 400
            tl.store(dst_ptr + tl.arange(0, 256), packed.to(tl.uint8), mask=valid)
            tl.store(
                dst_ptr + 256 + tl.arange(0, 16),
                encoded.to(tl.uint8),
                mask=valid,
            )
            tl.store(dst_ptr + 272 + 2 * d, (rope & 255).to(tl.uint8), mask=valid)
            tl.store(dst_ptr + 273 + 2 * d, (rope >> 8).to(tl.uint8), mask=valid)


def _bmm_tiles(*, heads: int, rows: int, width: int, num_cus: int) -> tuple[int, int]:
    block_n = 128
    while (
        block_n > 32
        and heads * triton.cdiv(rows, 16) * triton.cdiv(width, block_n) < 2 * num_cus
    ):
        block_n //= 2
    block_m = 16
    while (
        block_m < 64
        and heads * triton.cdiv(rows, block_m) * triton.cdiv(width, block_n)
        > 2 * num_cus
    ):
        block_m *= 2
    return block_m, block_n


@lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _as_k_rows(tensor: torch.Tensor, *, width: int, name: str) -> torch.Tensor:
    if tensor.ndim == 3:
        if tensor.shape[1] != 1:
            raise ValueError(f"{name} must be [T, 1, {width}] or [T, {width}]")
        return tensor.reshape(tensor.shape[0], width)
    if tensor.ndim != 2 or tensor.shape[1] != width:
        raise ValueError(f"{name} must be [T, 1, {width}] or [T, {width}]")
    return tensor


def _validate_inputs(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    w_scale: torch.Tensor | float,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    locations: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    device = q_nope.device
    if device.type != "cuda" or torch.version.hip is None:
        raise ValueError("fused MXFP4 store requires a ROCm HIP device")
    if q_nope.ndim != 3 or q_nope.dtype != torch.bfloat16:
        raise ValueError("q_nope must be bfloat16 [B, QH, P]")
    batch, num_heads, projection = q_nope.shape
    if projection <= 0:
        raise ValueError("q_nope projection width must be positive")
    if num_heads <= 0 or num_heads & (num_heads - 1):
        raise ValueError("query head count must be a power of two")
    if w_kc.dtype != torch.float8_e4m3fn or w_kc.shape != (
        num_heads,
        projection,
        _NOPE,
    ):
        raise ValueError(
            f"w_kc must be float8_e4m3fn [{num_heads}, {projection}, {_NOPE}]"
        )
    if q_pe.shape != (batch, num_heads, _ROPE) or q_pe.stride(-1) != 1:
        raise ValueError("q_pe must be [B, QH, 64] with stride-one width")
    if q_pe.dtype != torch.bfloat16:
        raise ValueError("q_pe must be bfloat16")

    k_nope = _as_k_rows(k_nope, width=_NOPE, name="k_nope")
    k_pe = _as_k_rows(k_pe, width=_ROPE, name="k_pe")
    store_rows = k_nope.shape[0]
    if k_pe.shape[0] != store_rows or store_rows < batch:
        raise ValueError(
            "k_nope and k_pe must have the same row count, at least the query batch"
        )
    if k_nope.dtype != torch.bfloat16 or k_pe.dtype != torch.bfloat16:
        raise ValueError("k_nope and k_pe must be bfloat16")
    if k_nope.stride(-1) != 1 or k_pe.stride(-1) != 1:
        raise ValueError("k_nope and k_pe must have stride-one width")

    if (
        positions.ndim != 1
        or positions.shape[0] < store_rows
        or not positions.is_contiguous()
    ):
        raise ValueError("positions must be contiguous and cover every k row")
    if (
        locations.ndim != 1
        or locations.shape[0] < store_rows
        or not locations.is_contiguous()
    ):
        raise ValueError("locations must be contiguous and cover every k row")
    if positions.dtype not in (torch.int32, torch.int64) or locations.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("positions and locations must be int32 or int64")

    if cos.dim() == 4:
        if sin.shape != cos.shape or cos.shape[1] != 1 or cos.shape[2] != 1:
            raise ValueError("cos/sin must be [max_pos, 32] or [max_pos, 1, 1, 32]")
        cos = cos.squeeze(1).squeeze(1)
        sin = sin.squeeze(1).squeeze(1)
    if (
        cos.ndim != 2
        or cos.shape[1] != 32
        or sin.shape != cos.shape
        or sin.stride() != cos.stride()
        or cos.stride(-1) != 1
    ):
        raise ValueError("cos/sin must have matching [max_pos, 32] stride-one layouts")
    if cos.dtype not in (torch.float32, torch.bfloat16) or sin.dtype != cos.dtype:
        raise ValueError("cos/sin must both be float32 or both be bfloat16")
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.shape[1:] != (1, _ROW_BYTES)
        or kv_cache.shape[0] == 0
        or not kv_cache.is_contiguous()
    ):
        raise ValueError(
            "fused MXFP4 store requires a nonempty contiguous uint8 [slots, 1, 400] cache"
        )

    tensors = (
        q_nope,
        w_kc,
        q_pe,
        k_nope,
        k_pe,
        positions,
        cos,
        sin,
        kv_cache,
        locations,
    )
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("fused MXFP4 store operands must share one device")
    if isinstance(w_scale, torch.Tensor):
        if (
            w_scale.device != device
            or w_scale.dtype != torch.float32
            or w_scale.numel() != 1
        ):
            raise ValueError(
                "w_scale must be a one-element float32 tensor on the input device"
            )
        scale = w_scale.reshape(())
    else:
        scale = torch.tensor(float(w_scale), dtype=torch.float32, device=device)
    return k_nope, k_pe, cos, sin, scale


def glm53_mxfp4_fused_bmm_rope_store(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    w_scale: torch.Tensor | float,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    locations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb Q, apply GPT-J RoPE, and store 400-byte ``mxfp4_ds_mla`` rows.

    ``q_nope`` is bfloat16 [B, QH, P], ``w_kc`` is fp8 [QH, P, 512], and
    ``q_pe``/``k_pe`` are bfloat16. ``k_nope`` and ``k_pe`` accept [T, 1, D]
    or [T, D] with T >= B. Locations outside the cache or at slot zero are
    skipped; nonzero locations must be unique and positions must index
    ``cos``/``sin``. Non-finite/overflowing rows are written as zeros.
    Returns ``(q_out [B, QH, 576], k_pe_out [T, 64])``.
    """
    k_nope, k_pe, cos, sin, scale = _validate_inputs(
        q_nope=q_nope,
        w_kc=w_kc,
        w_scale=w_scale,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        positions=positions,
        cos=cos,
        sin=sin,
        kv_cache=kv_cache,
        locations=locations,
    )
    batch, num_heads, projection = q_nope.shape
    store_rows = k_nope.shape[0]
    q_out = torch.empty(
        (batch, num_heads, _NOPE + _ROPE),
        dtype=torch.bfloat16,
        device=q_nope.device,
    )
    k_pe_out = torch.empty(
        (store_rows, _ROPE), dtype=torch.bfloat16, device=q_nope.device
    )
    device_index = (
        q_nope.device.index
        if q_nope.device.index is not None
        else torch.cuda.current_device()
    )
    block_m, block_n = _bmm_tiles(
        heads=num_heads,
        rows=batch,
        width=_NOPE,
        num_cus=_num_cus(device_index),
    )
    num_pid_n = triton.cdiv(_NOPE, block_n)
    bmm_programs = (
        num_heads * triton.cdiv(batch, block_m) * num_pid_n if batch > 0 else 0
    )
    grid = (bmm_programs + store_rows,)
    if grid[0] == 0:
        return q_out, k_pe_out
    _glm53_mxfp4_bmm_rope_store_kernel[grid](
        q_nope,
        w_kc,
        scale,
        q_out,
        q_pe,
        k_nope,
        k_pe,
        positions,
        cos,
        sin,
        k_pe_out,
        kv_cache,
        locations,
        batch,
        projection,
        store_rows,
        kv_cache.shape[0],
        bmm_programs,
        num_pid_n,
        q_nope.stride(1),
        q_nope.stride(0),
        q_nope.stride(2),
        w_kc.stride(0),
        w_kc.stride(1),
        w_kc.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        q_pe.stride(0),
        q_pe.stride(1),
        k_nope.stride(0),
        k_pe.stride(0),
        k_pe_out.stride(0),
        cos.stride(0),
        QH=num_heads,
        N=_NOPE,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=_GROUP,
        DTYPE_MAX=torch.finfo(w_kc.dtype).max,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    return q_out, k_pe_out
