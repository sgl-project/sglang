"""Sparse MLA decode on gfx950 over fp8_ds_mla or BF16 KV, one query per row (a DCP rank's partial).

Same contract as `triton_sparse_mla_decode_splitk` with `return_lse=True` and `topk_length`.
For fp8_ds_mla KV (656 B/row), Q's NoPE is quantized to MXFP8 directly in registers in the
kernel prologue and V is read directly from FP8 KV rows in LDS via gfx950 ds_read_b64_tr_b8
(41.25 KiB LDS, bpsm = 2..3, XCD L2 swizzled). For BF16 KV (1152 B/row: 512 NoPE + 64 RoPE),
both QK and PV use native BF16 MFMA with gfx950 ds_read_b64_tr_b16 (73.25 KiB LDS, bpsm = 2,
zero FP8 dequant, 0 spills).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

D_V, D_ROPE, ROW_BYTES, ROW_BYTES_BF16, TILE = 512, 64, 656, 1152, 32

_CFLAGS = [
    "-O3",
    "-mllvm",
    "-amdgpu-mfma-vgpr-form",
]


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_mla_decode_gfx950",
        cuda_files=["attention/sparse_mla_decode_gfx950.cuh"],
        cuda_wrappers=[("run", "SparseMlaDecodeGfx950Kernel::run")],
        extra_cuda_cflags=_CFLAGS,
    )


def supports_sparse_mla_decode_gfx950(
    q_nope: torch.Tensor,
    kv: torch.Tensor,
    d_v: int,
    *,
    allow_bf16: bool = True,
) -> bool:
    heads = q_nope.shape[1]
    row_bytes = kv.shape[-1] * kv.element_size()
    kv_ok = (
        kv.ndim >= 2
        and kv.stride(-1) == 1
        and kv.stride(0) * kv.element_size() == row_bytes
        and (
            row_bytes == ROW_BYTES
            or (
                allow_bf16
                and kv.dtype == torch.bfloat16
                and row_bytes == ROW_BYTES_BF16
            )
        )
    )
    return (
        d_v == D_V
        and heads > 0
        and heads % 16 == 0
        and heads <= 128
        and q_nope.dtype == torch.bfloat16
        and q_nope.stride(-1) == 1
        and q_nope.stride(0) % 8 == 0
        and q_nope.stride(1) % 8 == 0
        and kv_ok
        and kv.shape[0] < (1 << 31)
    )


@triton.jit
def _mxfp8_quant_kernel(
    q_ptr,
    out_ptr,
    scale_ptr,
    rope_ptr,
    rope_out_ptr,
    stride_qr,
    stride_qh,
    stride_rr,
    stride_rh,
    H,
    HB: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = h < H
    d = tl.arange(0, 64)
    rope = tl.load(
        rope_ptr + r * stride_rr + h[:, None] * stride_rh + d[None, :], mask=hm[:, None]
    )
    tl.store(
        rope_out_ptr + (r * H + h)[:, None] * 64 + d[None, :], rope, mask=hm[:, None]
    )
    c = tl.arange(0, 512)
    x = tl.load(
        q_ptr + r * stride_qr + h[:, None] * stride_qh + c[None, :],
        mask=hm[:, None],
        other=0.0,
    )
    xb = tl.reshape(x.to(tl.float32), (HB, 16, 32))
    amax = tl.max(tl.abs(xb), axis=2)
    e = tl.ceil(tl.log2(tl.maximum(amax, 1e-30) / 448.0))
    e = tl.minimum(tl.maximum(e, -127.0), 127.0)
    y = tl.reshape(xb * tl.exp2(-e)[:, :, None], (HB, 512))
    tl.store(
        out_ptr + (r * H + h)[:, None] * 512 + c[None, :],
        y.to(tl.float8e4nv),
        mask=hm[:, None],
    )
    s = tl.arange(0, 16)
    tl.store(
        scale_ptr + (r * H + h)[:, None] * 16 + s[None, :],
        (e + 127.0).to(tl.uint8),
        mask=hm[:, None],
    )


def num_splits_for(rows: int, expected_topk: int) -> int:
    # With head-split (2..3 CTAs/row at H=96), unsplit already saturates at >=20 rows
    # when topk<=512; keep splits >= 2 tiles (64 keys) to avoid merge overhead.
    tiles = max(1, -(-expected_topk // TILE))
    if tiles <= 1:
        return 1
    if expected_topk <= 512:
        if rows >= 20:
            return 1
        max_s = 4 if rows <= 12 else 2
    else:
        if rows >= 32:
            return 1
        max_s = 8
    per_row = max(1, 192 // max(rows, 1))
    return min(triton.next_power_of_2(tiles // 2), 1 << (per_row.bit_length() - 1), max_s)


def quantize_q_sparse_mla_decode_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy helper: quantize q_nope to MXFP8 and pack q_rope."""
    R, H, _ = q_nope.shape
    device = q_nope.device
    q8 = torch.empty(R, H, D_V, device=device, dtype=torch.float8_e4m3fn)
    qs = torch.empty(R, H, D_V // 32, device=device, dtype=torch.uint8)
    qr = torch.empty(R, H, D_ROPE, device=device, dtype=torch.bfloat16)
    if R > 0:
        _mxfp8_quant_kernel[(R, triton.cdiv(H, 16))](
            q_nope,
            q8,
            qs,
            q_rope,
            qr,
            q_nope.stride(0),
            q_nope.stride(1),
            q_rope.stride(0),
            q_rope.stride(1),
            H,
            HB=16,
        )
    return q8, qs, qr


def sparse_mla_decode_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor,
    expected_topk: Optional[int] = None,
    num_splits: Optional[int] = None,
    prequant_q: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    warps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA decode of one query per row over fp8_ds_mla or BF16 KV rows.

    q_nope [R, H, 512] / q_rope [R, H, 64] bf16 (16-B aligned row / head strides, unit last dim),
    kv [N, 1, 656] fp8_ds_mla or [N, 1, 576] bf16 rows, indices [R, 1, topk] int32 slots of which
    row r reads its first topk_length[r]. Returns ([1, R, H, 512] bf16, [R, H] fp32 natural-log LSE,
    -inf for rows with no key)."""
    del prequant_q  # Q quantization is fused in registers inside the kernel prologue.
    R, H, _ = q_nope.shape
    row_bytes = kv.shape[-1] * kv.element_size()
    assert row_bytes in (ROW_BYTES, ROW_BYTES_BF16), (
        f"kv row width must be {ROW_BYTES} B (fp8_ds_mla) or {ROW_BYTES_BF16} B (bf16), got {row_bytes} B"
    )
    idx = indices.reshape(R, -1)
    assert idx.is_contiguous() and idx.dtype == torch.int32
    assert topk_length.dtype == torch.int32 and topk_length.numel() >= R
    topk = idx.shape[1]
    device = q_nope.device
    if num_splits is None:
        num_splits = num_splits_for(R, min(expected_topk or topk, topk))
    S = num_splits

    if q_rope.stride(-1) != 1 or q_rope.stride(0) % 8 != 0 or q_rope.stride(1) % 8 != 0:
        q_rope = q_rope.contiguous()

    out = torch.empty(R, H, D_V, device=device, dtype=torch.bfloat16)
    lse = torch.empty(R, H, device=device, dtype=torch.float32)
    o_acc = (
        torch.empty(R * S, H, D_V, device=device, dtype=torch.float32)
        if S > 1
        else None
    )
    lse_acc = (
        torch.empty(R * S, H, device=device, dtype=torch.float32) if S > 1 else None
    )
    _jit_module().run(
        q_nope,
        q_rope,
        kv.view(torch.uint8).reshape(-1, row_bytes),
        idx,
        topk_length,
        o_acc,
        lse_acc,
        out,
        lse,
        float(sm_scale),
        S,
        int(warps),
    )
    return out.unsqueeze(0), lse
