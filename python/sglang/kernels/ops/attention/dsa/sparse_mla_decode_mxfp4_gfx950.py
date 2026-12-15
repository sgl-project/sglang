"""Native gfx950 DSA sparse MLA decode over packed MXFP4 KV rows.

Same contract as ``sparse_mla_decode_gfx950`` (``triton_sparse_mla_decode_splitk`` with
``return_lse=True`` and ``topk_length``), without aiter/OPUS: Q NoPE is quantized on the
fly to MXFP8 inside the HIP kernel for scaled FP4xFP8 MFMA over 400-byte MXFP4 KV rows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import num_splits_for

if TYPE_CHECKING:
    from tvm_ffi.module import Module

D_V = 512
D_ROPE = 64
ROW_BYTES = 400


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_mla_decode_mxfp4_gfx950",
        cuda_files=["attention/sparse_mla_decode_mxfp4_gfx950.cuh"],
        cuda_wrappers=[("run", "SparseMlaDecodeMxfp4Gfx950Kernel::run")],
    )


@lru_cache(maxsize=None)
def _is_gfx950_device_index(device_index: int) -> bool:
    return (
        torch.cuda.get_device_properties(device_index).gcnArchName.split(":", 1)[0]
        == "gfx950"
    )


def _is_gfx950_device(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is None:
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _is_gfx950_device_index(index)


def supports_sparse_mla_decode_mxfp4_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    d_v: int,
) -> bool:
    """Check the gfx950 architecture and layout contract."""
    return (
        d_v == D_V
        and _is_gfx950_device(q_nope.device)
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.device == q_rope.device == kv.device
        and q_nope.ndim == 3
        and q_nope.shape[2] == D_V
        and 1 <= q_nope.shape[1] <= 128
        and q_rope.shape == (*q_nope.shape[:2], D_ROPE)
        and q_nope.stride(-1) == q_rope.stride(-1) == 1
        and all(s % 8 == 0 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        and q_nope.data_ptr() % 16 == q_rope.data_ptr() % 16 == 0
        and kv.dtype == torch.uint8
        and kv.shape[1:] == (1, ROW_BYTES)
        and kv.stride(-1) == 1
        and kv.stride(0) >= ROW_BYTES
        and kv.stride(0) % 16 == 0
        and kv.data_ptr() % 16 == 0
    )


def _num_splits_for(rows: int, heads: int, expected_topk: int) -> int:
    # Measured on MI355X (H=96, expected_topk=256): S=4 beats FP8's S=8 across
    # every active key count for 4 <= R <= 16; R >= 32 stays on S=1 to avoid
    # short-row combine regressions.
    if heads == 96 and expected_topk == 256 and 4 <= rows <= 16:
        return 4
    return num_splits_for(rows, expected_topk)


def sparse_mla_decode_mxfp4_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor,
    expected_topk: Optional[int] = None,
    num_splits: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA decode of one query per row over 400-byte MXFP4 KV rows.

    q_nope [R, H, 512] / q_rope [R, H, 64] bf16 (1 <= H <= 128, 16-B aligned),
    kv [N, 1, 400] uint8 (possibly padded row stride >= 400, 16-B aligned),
    indices [R, 1, topk] or [R, topk] int32 slots of which row r reads its first
    topk_length[r]. Returns ([1, R, H, 512] bf16, [R, H] fp32 natural-log LSE,
    -inf for rows with no valid key).
    """
    if not supports_sparse_mla_decode_mxfp4_gfx950(q_nope, q_rope, kv, D_V):
        raise ValueError("Unsupported native MXFP4 decode device, query, or KV layout")

    R, H, _ = q_nope.shape
    idx = indices.squeeze(1) if indices.ndim == 3 else indices
    if (
        idx.ndim != 2
        or idx.shape[0] != R
        or idx.dtype != torch.int32
        or idx.device != q_nope.device
    ):
        raise ValueError(
            "Expected int32 indices [R, 1, topk] or [R, topk] on query device"
        )
    if (
        topk_length.ndim != 1
        or topk_length.shape[0] < R
        or topk_length.dtype != torch.int32
        or topk_length.device != q_nope.device
    ):
        raise ValueError(
            "Expected 1-D int32 topk_length with length >= R on query device"
        )

    idx = idx.contiguous()
    topk_length = topk_length.contiguous()
    topk = idx.shape[1]
    if num_splits is None:
        num_splits = _num_splits_for(R, H, min(expected_topk or topk, topk))
    if not 1 <= num_splits <= 65535:
        raise ValueError(f"num_splits must be in [1, 65535], got {num_splits}")

    device = q_nope.device
    out = torch.empty((R, H, D_V), device=device, dtype=torch.bfloat16)
    lse = torch.empty((R, H), device=device, dtype=torch.float32)
    if num_splits > 1 and R > 0:
        part_acc = torch.empty(
            (R, num_splits, H, D_V), device=device, dtype=torch.float32
        )
        part_ml = torch.empty((2, R, num_splits, H), device=device, dtype=torch.float32)
    else:
        part_acc = None
        part_ml = None

    _jit_module().run(
        q_nope,
        q_rope,
        kv,
        idx,
        topk_length,
        out,
        lse,
        part_acc,
        part_ml,
        float(sm_scale),
        num_splits,
    )
    return out.unsqueeze(0), lse
