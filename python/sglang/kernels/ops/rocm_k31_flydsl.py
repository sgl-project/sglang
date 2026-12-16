"""Dispatch for the gfx950 FlyDSL kernels of Kimi-K3.1 decode.

Each entry returns None when its kernel does not cover the input or has not
been warmed outside graph capture, and the caller keeps its existing path.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_IS_GFX95 = is_gfx95_supported()
_FLYDSL_AVAILABLE: Optional[bool] = None

# Per-device reusable buffers for HIP-graph-safe CSR packing.
_CSR_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_WARMED: set[str] = set()


def k31_flydsl_available() -> bool:
    global _FLYDSL_AVAILABLE
    if _FLYDSL_AVAILABLE is not None:
        return _FLYDSL_AVAILABLE
    if not _IS_GFX95:
        _FLYDSL_AVAILABLE = False
        return False
    try:
        import flydsl  # noqa: F401

        _FLYDSL_AVAILABLE = True
    except ImportError:
        _FLYDSL_AVAILABLE = False
    return _FLYDSL_AVAILABLE


def _is_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def warmup_router_top16(device: torch.device) -> bool:
    if not k31_flydsl_available() or not envs.SGLANG_ROCM_K3_FLYDSL_ROUTER.get():
        return False
    key = f"router_top16:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.moe.router_sigmoid_bias_top16_e896_h7168 import (
            top16,
        )

        x = torch.zeros(16, 896, dtype=torch.float32, device=device)
        b = torch.zeros(896, dtype=torch.float32, device=device)
        top16(x, b, 1.0)
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl router top16 warmup failed: %s", e)
        return False


def k31_flydsl_router_top16(
    route_logits: torch.Tensor,
    route_bias: torch.Tensor,
    renormalize: bool,
    scaling: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Top-16 of 896 for inputs ``moe_route_radix4.covered`` accepted, or None."""
    if (
        not envs.SGLANG_ROCM_K3_FLYDSL_ROUTER.get()
        or not k31_flydsl_available()
        or not renormalize
        or route_logits.dtype != torch.float32
    ):
        return None
    if not warmup_router_top16(route_logits.device):
        return None
    from sglang.kernels.ops.kimi_k3_flydsl.moe.router_sigmoid_bias_top16_e896_h7168 import (
        top16,
    )

    if not route_logits.is_contiguous():
        route_logits = route_logits.contiguous()
    return top16(route_logits, route_bias, float(scaling))


@triton.jit
def _pack_dcp_csr_kernel(
    table_ptr,
    lengths_ptr,
    indptr_ptr,
    slots_ptr,
    stride_t,
    T,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= T:
        return
    base = tl.load(indptr_ptr + r)
    length = tl.load(lengths_ptr + r)
    row_ptr = table_ptr + r * stride_t
    for off in range(0, length, BLOCK_K):
        k = off + tl.arange(0, BLOCK_K)
        m = k < length
        vals = tl.load(row_ptr + k, mask=m, other=0)
        tl.store(slots_ptr + base + k, vals, mask=m)


def _get_csr_scratch(
    device: torch.device, rows: int, width: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    need_indptr = rows + 1
    need_slots = max(1, rows * width)
    bufs = _CSR_SCRATCH.get(dev_idx)
    if (
        bufs is not None
        and bufs[0].numel() >= need_indptr
        and bufs[1].numel() >= need_slots
    ):
        return bufs
    if _is_capturing():
        return None
    cap_rows = max(512, rows)
    cap_slots = max(512 * 2048, need_slots)
    bufs = (
        torch.zeros(cap_rows + 1, dtype=torch.int32, device=device),
        torch.empty(cap_slots, dtype=torch.int32, device=device),
    )
    _CSR_SCRATCH[dev_idx] = bufs
    return bufs


def warmup_sparse_mla_decode(device: torch.device) -> bool:
    if (
        not k31_flydsl_available()
        or not envs.SGLANG_ROCM_K3_FLYDSL_SPARSE_MLA_DECODE.get()
    ):
        return False
    key = f"sparse_mla:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048 import (
            fp8_sparse_mla_decode,
        )

        # Warm up all 3 internal kernel variants: row (<=42), tile (43..128 & >256), pair (129..256)
        kv = torch.zeros(16, 656, dtype=torch.uint8, device=device)
        for rows in (1, 48, 144):
            q = torch.zeros(rows, 96, 576, dtype=torch.bfloat16, device=device)
            indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
            slots = torch.zeros(1, dtype=torch.int32, device=device)
            fp8_sparse_mla_decode(q, kv, indptr, slots, 192**-0.5)
        # Warm up CSR packer and reserve scratch
        _get_csr_scratch(device, 512, 2048)
        tbl = torch.zeros(4, 16, dtype=torch.int32, device=device)
        lens = torch.ones(4, dtype=torch.int32, device=device)
        indptr, slots = _get_csr_scratch(device, 4, 16)
        indptr[:5] = torch.arange(5, dtype=torch.int32, device=device)
        _pack_dcp_csr_kernel[(4,)](tbl, lens, indptr, slots, 16, 4, BLOCK_K=256)
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl sparse_mla_decode warmup failed: %s", e)
        return False


def _reconstruct_q_576(q_nope: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    rows = q_nope.shape[0]
    # Fast zero-copy view when q_nope and q_rope are slices of a contiguous [T, 96, 576] tensor
    if (
        q_nope.stride(2) == 1
        and q_rope.stride(2) == 1
        and q_nope.stride(1) == 576
        and q_rope.stride(1) == 576
        and q_nope.stride(0) == 96 * 576
        and q_rope.stride(0) == 96 * 576
        and q_rope.data_ptr() == q_nope.data_ptr() + 512 * 2
    ):
        return torch.as_strided(q_nope, (rows, 96, 576), (96 * 576, 576, 1))
    return torch.cat((q_nope, q_rope), dim=-1).contiguous()


def k31_flydsl_sparse_mla_decode(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    topk_length: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not envs.SGLANG_ROCM_K3_FLYDSL_SPARSE_MLA_DECODE.get()
        or not k31_flydsl_available()
        or v_head_dim != 512
        or q_nope.ndim != 3
        or q_rope.ndim != 3
        or q_nope.shape[1:] != (96, 512)
        or q_rope.shape[1:] != (96, 64)
        or q_nope.shape[0] != q_rope.shape[0]
        or q_nope.shape[0] == 0
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
        or kv_cache.element_size() != 1
        or kv_cache.shape[-1] != 656
        or page_table_1.ndim != 2
        or page_table_1.dtype != torch.int32
        or not page_table_1.is_contiguous()
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        return None
    dev = q_nope.device
    if not warmup_sparse_mla_decode(dev):
        return None
    rows, width = page_table_1.shape
    scratch = _get_csr_scratch(dev, rows, width)
    if scratch is None:
        return None
    indptr_buf, slots_buf = scratch
    indptr = indptr_buf[: rows + 1]
    indptr[0].zero_()
    torch.cumsum(topk_length[:rows], dim=0, dtype=torch.int32, out=indptr[1:])
    _pack_dcp_csr_kernel[(rows,)](
        page_table_1,
        topk_length,
        indptr,
        slots_buf,
        page_table_1.stride(0),
        rows,
        BLOCK_K=256,
    )
    q = _reconstruct_q_576(q_nope, q_rope)
    kv_rows = kv_cache.view(torch.uint8).reshape(-1, 656)
    from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048 import (
        fp8_sparse_mla_decode,
        supports_fp8_sparse_mla_decode,
    )

    if not supports_fp8_sparse_mla_decode(q, kv_rows, indptr, slots_buf):
        return None
    o, lse = fp8_sparse_mla_decode(q, kv_rows, indptr, slots_buf, float(sm_scale))
    return o, lse
