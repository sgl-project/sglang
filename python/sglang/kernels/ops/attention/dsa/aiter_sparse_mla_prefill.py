"""DSA sparse MLA prefill on gfx950 through AITER's fp8 kernel: same contract as
`triton_sparse_mla_fwd` for raw (unscaled) fp8 576-wide KV rows, 8 or 16 heads,
prefill-sized batches (more rows than CUs) and top-k rows longer than 512 keys;
everything else stays on Triton."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.dsa.triton_kernel import get_valid_kv_indices
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import _cu_count
from sglang.srt.utils import is_gfx95_supported, print_info_once

_D_V = 512
_D_ROPE = 64
_KV_DIM = _D_V + _D_ROPE


def supports_aiter_sparse_mla_prefill(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor | None,
    kv: torch.Tensor,
    indices: torch.Tensor,
    max_topk_length: int | None,
) -> bool:
    if q_rope is None or not is_gfx95_supported():
        return False
    rows, topk = indices.shape
    return (
        q_nope.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and q_rope.dtype == q_nope.dtype
        and q_nope.shape[-1] == _D_V
        and q_rope.shape[-1] == _D_ROPE
        # Measured at 8 and 16 heads per rank; AITER also takes 32-128.
        and q_nope.shape[1] in (8, 16)
        and kv.dtype == torch.float8_e4m3fn
        and kv.shape[-1] == _KV_DIM
        # A strided pool would make the flat [slots, 576] view a full-cache copy.
        and kv.is_contiguous()
        and rows == q_nope.shape[0]
        # get_valid_kv_indices loads one whole row with tl.arange(0, topk).
        and topk >= 128
        and topk & (topk - 1) == 0
        # At most one row per CU, triton_sparse_mla_fwd runs its split-K plan,
        # which short verify and draft batches keep; not measured against AITER.
        and rows > _cu_count(q_nope.device)
        # At <= 512 keys per row Triton skips the empty tiles itself (its
        # topk_length path); not measured against AITER.
        and (max_topk_length is None or max_topk_length > 512)
    )


def aiter_sparse_mla_prefill(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """q_nope [T, H, 512] / q_rope [T, H, 64] bf16 or raw fp8, kv [N, 1, 576] raw
    fp8, indices [T, topk] int32 slots (-1 = no key). Returns [T, H, 512] bf16.

    AITER takes its fast gfx950 fp8 kernel only for -1-free ragged indices
    (has_invalid=False) with fp8 dots, so the table is compacted first. A bf16 q
    is quantized to fp8 by the kernel per tile; an fp8 q is used as is."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    print_info_once("DSA sparse MLA prefill runs on AITER's gfx950 fp8 kernel")
    rows, topk = indices.shape
    device = q_nope.device
    indices = indices.to(torch.int32).contiguous()
    kv_indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
    torch.cumsum(
        (indices != -1).sum(dim=1, dtype=torch.int32),
        dim=0,
        dtype=torch.int32,
        out=kv_indptr[1:],
    )
    kv_indices = torch.empty(rows * topk, dtype=torch.int32, device=device)
    get_valid_kv_indices(indices, kv_indptr, kv_indices, rows)

    q = _joined_q(q_nope, q_rope)
    # The raw fp8 MLA store writes K/V unscaled and the Triton kernel this
    # replaces reads K/V and an fp8 q unscaled, so both scales are the identity.
    unit_scale = torch.ones(1, dtype=torch.float32, device=device)
    out = q.new_empty((rows, q.shape[1], _D_V), dtype=torch.bfloat16)
    sparse_mla_fwd(
        q,
        kv.reshape(-1, _KV_DIM),
        kv_indptr,
        kv_indices,
        sm_scale,
        kv_scale=unit_scale,
        q_scale=unit_scale if q.dtype == torch.float8_e4m3fn else None,
        kv_lora_rank=_D_V,
        qk_rope_head_dim=_D_ROPE,
        has_invalid=False,
        dot_precision="fp8",
        out=out,
    )
    return out


def _joined_q(q_nope: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    """[T, H, 576] q. The ROCm MLA path hands over q_nope / q_rope as adjacent
    slices of one such buffer, which is then used without a copy."""
    rows, heads = q_nope.shape[:2]
    if (
        q_rope.data_ptr() == q_nope.data_ptr() + _D_V * q_nope.element_size()
        and q_nope.stride() == q_rope.stride() == (heads * _KV_DIM, _KV_DIM, 1)
    ):
        return torch.as_strided(q_nope, (rows, heads, _KV_DIM), q_nope.stride())
    q = q_nope.new_empty((rows, heads, _KV_DIM))
    q[..., :_D_V].copy_(q_nope)
    q[..., _D_V:].copy_(q_rope)
    return q
