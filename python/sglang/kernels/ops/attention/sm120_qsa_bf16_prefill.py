"""SM120 direct-paged / flat bitmasked tile-union sparse GQA prefill for BF16 KV.

Accelerates single-query-per-CTA Triton QSA prefill on NVIDIA SM12x GPUs
(auto-dispatched on exact SM120 ``(12, 0)``) for BF16 Q/K/V with
``head_dim == 256`` and GQA group size in ``{4, 8, 12, 16}``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    device_guard,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HEAD_DIM = 256
_SUPPORTED_GROUP_SIZES = frozenset({4, 8, 12, 16})
_MAX_SPLIT_K = 16
_MAX_UNION_TOKENS_PER_TILE = 16384
_MAX_WORKSPACE_BYTES = 128 * 1024 * 1024
_BYTES_PER_UNION_TOKEN = 5  # int32 slot + uint8 qmask


def _tile_q_for_group_size(group_size: int) -> int:
    return 8 if group_size == 4 else 4


def _target_blocks_per_sm(group_size: int) -> int:
    return 4 if group_size in (4, 8) else 2


def _round_up_32(n: int) -> int:
    return ((n + 31) // 32) * 32


def _is_fake_or_compiling(*tensors: Optional[torch.Tensor]) -> bool:
    return torch.compiler.is_compiling() or any(
        isinstance(t, FakeTensor) for t in tensors if t is not None
    )


def _require_sm12x() -> None:
    if not current_arch().is_sm(12):
        raise RuntimeError("sm120_qsa_bf16_prefill requires NVIDIA SM12x")


@cache_once
def _get_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@cache_once
def _jit_sm120_qsa_bf16_prefill_module(head_dim: int, group_size: int) -> Module:
    """Compile and cache ONE JIT module per (head_dim, group_size, use_pdl).

    Exports ``run_flat``, ``run_paged_i32``, and ``run_paged_i64`` so serving
    never recompiles across flat vs paged calls or int32 vs int64 req_indices.
    """
    _require_sm12x()
    if head_dim != _SUPPORTED_HEAD_DIM:
        raise ValueError(
            f"sm120_qsa_bf16_prefill requires head_dim={_SUPPORTED_HEAD_DIM}, "
            f"got {head_dim}"
        )
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"sm120_qsa_bf16_prefill requires group_size in "
            f"{sorted(_SUPPORTED_GROUP_SIZES)}, got {group_size}"
        )
    args = make_cpp_args(head_dim, group_size, is_arch_support_pdl())
    return load_jit(
        "sm120_qsa_bf16_prefill",
        *args,
        cuda_files=["attention/sm120_qsa_bf16_prefill.cuh"],
        cuda_wrappers=[
            ("run_flat", f"Sm120QsaBf16PrefillKernel<{args}>::run_flat"),
            ("run_paged_i32", f"Sm120QsaBf16PrefillKernel<{args}>::run_paged_i32"),
            ("run_paged_i64", f"Sm120QsaBf16PrefillKernel<{args}>::run_paged_i64"),
        ],
    )


def _tensor_bf16_aligned_3d(
    t: torch.Tensor,
    *,
    check_ptr: bool = True,
) -> bool:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.ndim != 3
        or t.shape[2] != _SUPPORTED_HEAD_DIM
        or t.stride(2) != 1
        or t.stride(1) % 8 != 0
        or t.stride(0) % 8 != 0
    ):
        return False
    if check_ptr and t.numel() > 0 and (t.data_ptr() % 16) != 0:
        return False
    return True


def can_use_sm120_qsa_bf16_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
) -> bool:
    """Side-effect-free, zero-allocation tensor contract check for Q/K/V/topk."""
    if _is_fake_or_compiling(q, k, v, topk_indices):
        return False
    if not (
        _tensor_bf16_aligned_3d(q)
        and _tensor_bf16_aligned_3d(k)
        and _tensor_bf16_aligned_3d(v)
    ):
        return False
    if q.shape[0] <= 0 or k.shape != v.shape:
        return False
    if k.device != q.device or v.device != q.device:
        return False
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    if (num_q_heads // num_kv_heads) not in _SUPPORTED_GROUP_SIZES:
        return False
    if (
        not isinstance(topk_indices, torch.Tensor)
        or not topk_indices.is_cuda
        or topk_indices.device != q.device
        or topk_indices.ndim != 2
        or topk_indices.shape[0] != q.shape[0]
        or topk_indices.shape[1] < 1
        or topk_indices.dtype not in (torch.int32, torch.int64)
    ):
        return False
    return True


def _compute_launch_plan(
    total_q: int,
    batch_size: int,
    num_kv_heads: int,
    group_size: int,
    topk: int,
    max_kv_len: int,
    device_index: int,
) -> tuple[int, int, int, int]:
    tile_q = _tile_q_for_group_size(group_size)
    max_tiles = max(1, (total_q + batch_size * (tile_q - 1)) // tile_q)

    if max_kv_len >= 0:
        raw_upper = min(max_kv_len, tile_q * topk)
        max_kv_hint = max(1, min(max_kv_len, topk))
    else:
        raw_upper = tile_q * topk
        max_kv_hint = max(1, topk)

    upper_unique = max(32, _round_up_32(raw_upper))
    tile_cap = min(_MAX_UNION_TOKENS_PER_TILE, upper_unique)
    # Chunk workspace tiles rather than shrinking tile_cap so large total_q
    # (e.g. Q >= 16K with chunked_prefill_size=-1) stays <= 128 MiB without
    # triggering artificial Stage 4 rescue overflow.
    chunk_tiles = min(
        max_tiles,
        max(1, _MAX_WORKSPACE_BYTES // (_BYTES_PER_UNION_TOKEN * tile_cap)),
    )

    sm_count = _get_sm_count(device_index)
    target_ctas = sm_count * _target_blocks_per_sm(group_size)
    base_ctas = chunk_tiles * num_kv_heads
    if base_ctas >= target_ctas or max_kv_hint < 256:
        split_k = 1
    else:
        split_k = min(
            _MAX_SPLIT_K,
            max(1, (target_ctas + base_ctas - 1) // base_ctas),
            max(1, max_kv_hint // 128),
        )
    return max_tiles, chunk_tiles, tile_cap, split_k


def _launch_sm120_qsa_bf16_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    max_kv_len: int,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    req_to_token: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
) -> None:
    total_q, num_q_heads, head_dim = q.shape
    batch_size = kv_lens.shape[0]
    if total_q == 0:
        return
    if batch_size == 0:
        raise ValueError("batch size must be > 0 when total_q > 0")
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = topk_indices.shape[1]

    with device_guard(q):
        dev_idx = (
            q.device.index
            if q.device.index is not None
            else torch.cuda.current_device()
        )
        max_tiles, chunk_tiles, tile_cap, split_k = _compute_launch_plan(
            total_q=total_q,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            group_size=group_size,
            topk=topk,
            max_kv_len=max_kv_len,
            device_index=dev_idx,
        )
        module = _jit_sm120_qsa_bf16_prefill_module(head_dim, group_size)

        topk_i32 = (
            topk_indices
            if topk_indices.dtype == torch.int32 and topk_indices.stride(1) == 1
            else topk_indices.to(torch.int32).contiguous()
        )
        cu_q_i32 = (
            cu_seqlens_q
            if cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.is_contiguous()
            else cu_seqlens_q.to(torch.int32).contiguous()
        )
        kv_lens_i32 = (
            kv_lens
            if kv_lens.dtype == torch.int32 and kv_lens.is_contiguous()
            else kv_lens.to(torch.int32).contiguous()
        )

        tile_desc = torch.empty((max_tiles, 4), dtype=torch.int32, device=q.device)
        tile_meta = torch.empty((chunk_tiles,), dtype=torch.int32, device=q.device)
        union_slots = torch.empty(
            (chunk_tiles, tile_cap), dtype=torch.int32, device=q.device
        )
        union_qmask = torch.empty(
            (chunk_tiles, tile_cap), dtype=torch.uint8, device=q.device
        )
        if split_k > 1:
            partial_o = torch.empty(
                (split_k, total_q, num_q_heads, head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            partial_lse = torch.empty(
                (split_k, total_q, num_q_heads),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            partial_o = torch.empty((0,), dtype=torch.float32, device=q.device)
            partial_lse = torch.empty((0,), dtype=torch.float32, device=q.device)

        if cu_seqlens_k is not None:
            if cu_seqlens_k is cu_seqlens_q:
                cu_k_i32 = cu_q_i32
            elif cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.is_contiguous():
                cu_k_i32 = cu_seqlens_k
            else:
                cu_k_i32 = cu_seqlens_k.to(torch.int32).contiguous()
            module.run_flat(
                q,
                k,
                v,
                topk_i32,
                cu_q_i32,
                kv_lens_i32,
                cu_k_i32,
                tile_desc,
                tile_meta,
                union_slots,
                union_qmask,
                partial_o,
                partial_lse,
                out,
                split_k,
                float(scale),
            )
        else:
            assert req_to_token is not None and req_indices is not None
            req_idx_contig = (
                req_indices if req_indices.is_contiguous() else req_indices.contiguous()
            )
            if req_idx_contig.dtype == torch.int64:
                module.run_paged_i64(
                    q,
                    k,
                    v,
                    topk_i32,
                    cu_q_i32,
                    kv_lens_i32,
                    req_to_token,
                    req_idx_contig,
                    tile_desc,
                    tile_meta,
                    union_slots,
                    union_qmask,
                    partial_o,
                    partial_lse,
                    out,
                    split_k,
                    float(scale),
                )
            else:
                req_idx_i32 = (
                    req_idx_contig
                    if req_idx_contig.dtype == torch.int32
                    else req_idx_contig.to(torch.int32)
                )
                module.run_paged_i32(
                    q,
                    k,
                    v,
                    topk_i32,
                    cu_q_i32,
                    kv_lens_i32,
                    req_to_token,
                    req_idx_i32,
                    tile_desc,
                    tile_meta,
                    union_slots,
                    union_qmask,
                    partial_o,
                    partial_lse,
                    out,
                    split_k,
                    float(scale),
                )


@register_custom_op(
    op_name="sm120_qsa_bf16_prefill_flat",
    mutates_args=["out"],
)
def _sm120_qsa_bf16_prefill_flat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    max_kv_len: int,
) -> None:
    _launch_sm120_qsa_bf16_prefill(
        q=q,
        k=k,
        v=v,
        topk_indices=topk_indices,
        cu_seqlens_q=cu_seqlens_q,
        kv_lens=kv_lens,
        out=out,
        scale=scale,
        max_kv_len=max_kv_len,
        cu_seqlens_k=cu_seqlens_k,
    )


@register_custom_op(
    op_name="sm120_qsa_bf16_prefill_paged",
    mutates_args=["out"],
)
def _sm120_qsa_bf16_prefill_paged(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    max_kv_len: int,
) -> None:
    _launch_sm120_qsa_bf16_prefill(
        q=q,
        k=k,
        v=v,
        topk_indices=topk_indices,
        cu_seqlens_q=cu_seqlens_q,
        kv_lens=kv_lens,
        out=out,
        scale=scale,
        max_kv_len=max_kv_len,
        req_to_token=req_to_token,
        req_indices=req_indices,
    )


def sm120_qsa_bf16_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    *,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    req_to_token: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None,
) -> torch.Tensor:
    """SM12x bitmasked tile-union sparse GQA prefill for BF16 KV (flat or paged).

    Exactly one addressing mode must be supplied:
      - Flat mode: ``cu_seqlens_k`` (shape ``[B + 1]``, int32)
      - Paged mode: ``req_to_token`` (shape ``[R, max_seq]``, int32) and
        ``req_indices`` (shape ``[B]``, int32 or int64).

    Supports aligned strided views on ``q``, ``k``, and ``v`` (``stride(2) == 1``,
    ``stride(1) % 8 == 0``, ``stride(0) % 8 == 0``, 16B aligned) so split QKV
    slices execute without contiguous copies. Returns a contiguous BF16 tensor
    matching ``q.shape``.

    Note on ``topk_indices`` semantics: this kernel attends to every column in
    ``topk_indices`` satisfying ``0 <= tok < kv_lens[b]`` (matching
    ``qsa_sparse_attention_reference``). The Triton QSA prefill path truncates
    each row at ``min(topk, ceil_block(visible_tokens))``, which is equivalent
    for standard ``expand_qsa_block_indices`` outputs where valid entries are
    front-packed with ``-1`` padding.
    """
    is_flat = cu_seqlens_k is not None
    is_paged = req_to_token is not None or req_indices is not None
    if is_flat == is_paged:
        raise ValueError(
            "sm120_qsa_bf16_prefill requires exactly one of cu_seqlens_k (flat) "
            "or (req_to_token, req_indices) (paged)"
        )
    if is_paged and (req_to_token is None or req_indices is None):
        raise ValueError(
            "sm120_qsa_bf16_prefill paged mode requires both req_to_token and req_indices"
        )

    tracing = _is_fake_or_compiling(
        q,
        k,
        v,
        topk_indices,
        cu_seqlens_q,
        kv_lens,
        cu_seqlens_k,
        req_to_token,
        req_indices,
    )
    check_ptr = not tracing
    if not (
        _tensor_bf16_aligned_3d(q, check_ptr=check_ptr)
        and _tensor_bf16_aligned_3d(k, check_ptr=check_ptr)
        and _tensor_bf16_aligned_3d(v, check_ptr=check_ptr)
    ):
        raise ValueError(
            "sm120_qsa_bf16_prefill requires 3D CUDA bf16 q, k, v with "
            "head_dim=256, contiguous last dim, and 16B-aligned strides"
        )
    if k.shape != v.shape or k.device != q.device or v.device != q.device:
        raise ValueError("k and v must match in shape and reside on q.device")
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    group_size = num_q_heads // num_kv_heads
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be in {sorted(_SUPPORTED_GROUP_SIZES)}, got {group_size}"
        )
    if (
        topk_indices.ndim != 2
        or topk_indices.shape[0] != q.shape[0]
        or topk_indices.shape[1] < 1
        or topk_indices.dtype not in (torch.int32, torch.int64)
        or not topk_indices.is_cuda
        or topk_indices.device != q.device
    ):
        raise ValueError(
            "topk_indices must be 2D CUDA int32/int64 [total_q, topk] with topk >= 1"
        )
    if (
        kv_lens.ndim != 1
        or cu_seqlens_q.ndim != 1
        or cu_seqlens_q.shape[0] != kv_lens.shape[0] + 1
        or kv_lens.dtype not in (torch.int32, torch.int64)
        or cu_seqlens_q.dtype not in (torch.int32, torch.int64)
        or not kv_lens.is_cuda
        or not cu_seqlens_q.is_cuda
        or kv_lens.device != q.device
        or cu_seqlens_q.device != q.device
    ):
        raise ValueError(
            "cu_seqlens_q [B + 1] and kv_lens [B] must be 1D CUDA int32/int64 on q.device"
        )

    batch_size = kv_lens.shape[0]
    if not tracing and batch_size == 0 and q.shape[0] > 0:
        raise ValueError("batch size must be > 0 when total_q > 0")

    if is_flat:
        assert cu_seqlens_k is not None
        if (
            cu_seqlens_k.ndim != 1
            or cu_seqlens_k.shape[0] != batch_size + 1
            or cu_seqlens_k.dtype not in (torch.int32, torch.int64)
            or not cu_seqlens_k.is_cuda
            or cu_seqlens_k.device != q.device
        ):
            raise ValueError(
                "cu_seqlens_k must be 1D CUDA int32/int64 [B + 1] on q.device"
            )
    else:
        assert req_to_token is not None and req_indices is not None
        if (
            req_to_token.ndim != 2
            or req_to_token.dtype != torch.int32
            or req_to_token.stride(-1) != 1
            or not req_to_token.is_cuda
            or req_to_token.device != q.device
        ):
            raise ValueError(
                "req_to_token must be 2D CUDA int32 with contiguous last dim on q.device"
            )
        if (
            req_indices.ndim != 1
            or req_indices.shape[0] != batch_size
            or req_indices.dtype not in (torch.int32, torch.int64)
            or not req_indices.is_cuda
            or req_indices.device != q.device
        ):
            raise ValueError("req_indices must be 1D CUDA int32/int64 [B] on q.device")

    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if not tracing and (q.shape[0] == 0 or batch_size == 0):
        return out

    max_kv_arg = -1 if max_kv_len is None else int(max_kv_len)
    if is_flat:
        assert cu_seqlens_k is not None
        _sm120_qsa_bf16_prefill_flat(
            q,
            k,
            v,
            topk_indices,
            cu_seqlens_q,
            kv_lens,
            cu_seqlens_k,
            out,
            float(scale),
            max_kv_arg,
        )
    else:
        assert req_to_token is not None and req_indices is not None
        _sm120_qsa_bf16_prefill_paged(
            q,
            k,
            v,
            topk_indices,
            cu_seqlens_q,
            kv_lens,
            req_to_token,
            req_indices,
            out,
            float(scale),
            max_kv_arg,
        )
    return out


__all__ = [
    "can_use_sm120_qsa_bf16_prefill",
    "sm120_qsa_bf16_prefill",
]
