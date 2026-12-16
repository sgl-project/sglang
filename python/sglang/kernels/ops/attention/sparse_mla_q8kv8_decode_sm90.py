"""JIT-compiled SM90 Q8KV8 FP8 Paged Sparse Decode MLA kernel (KVLayout.V4).

Reads paged ``KVLayout.V4`` SWA and optional extra (c1/c2 compressed) KV caches
directly using FlashMLA's ``DecodingSchedMeta`` persistent split-KV schedule,
fusing 1-pass collaborative 256-thread BF16->FP8 per-head Q quantization in
Consumer WG0+WG1, on-the-fly KVLayout.V4 branchless half2 UE8M0 scaling +
BF16->FP8 RoPE + V-transpose in Producer WG2, and Hopper PDL split-KV combine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from flash_mla.flash_mla_interface import FlashMLASchedMeta
    from tvm_ffi.module import Module

_V4_BYTES_PER_TOKEN = 584
_HEAD_DIM_QK = 512
_HEAD_DIM_V = 512
_SUPPORTED_HEADS = (64, 128)


def _q8kv8_decode_cuda_flags() -> list[str]:
    return [
        "-O3",
        "-DNDEBUG",
        "-DCUTE_USE_PACKED_TUPLE=1",
        "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
        "--use_fast_math",
    ]


@cache_once
def _jit_sparse_mla_q8kv8_decode_module() -> Module:
    return load_jit(
        "sparse_mla_q8kv8_decode_sm90",
        cuda_files=[
            "sparse_mla_q8kv8_decode_sm90/entry.cuh",
        ],
        cuda_wrappers=[
            ("dispatch_swa", "sparse_decode_q8kv8_dispatch_swa"),
            ("dispatch_dual", "sparse_decode_q8kv8_dispatch_dual"),
            ("preload", "sparse_decode_q8kv8_preload"),
        ],
        extra_cuda_cflags=_q8kv8_decode_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


_resolved_entries: Optional[tuple] = None


def _get_entries() -> tuple:
    global _resolved_entries
    if _resolved_entries is None:
        m = _jit_sparse_mla_q8kv8_decode_module()
        _resolved_entries = (m["dispatch_swa"], m["dispatch_dual"], m["preload"])
    return _resolved_entries


def preload_sparse_mla_q8kv8_decode(device: Optional[torch.device] = None) -> None:
    """Eagerly compile/load the JIT module and configure max dynamic SMEM attrs
    outside CUDA graph capture."""
    _, _, preload = _get_entries()
    dev_idx = (
        torch.cuda.current_device()
        if device is None or device.index is None
        else int(device.index)
    )
    preload(dev_idx)


_get_current_stream_raw = torch._C._cuda_getCurrentRawStream
_V4_VALID_DTYPES = (torch.uint8, torch.float8_e4m3fn)


def _is_valid_v4_kv_cache(cache: torch.Tensor, device: torch.device) -> bool:
    if not (cache.is_cuda and cache.device == device):
        return False
    if cache.ndim != 4 or cache.dtype not in _V4_VALID_DTYPES:
        return False
    if cache.shape[2] != 1 or cache.shape[3] != _V4_BYTES_PER_TOKEN:
        return False
    if cache.stride(3) != 1 or cache.stride(1) != _V4_BYTES_PER_TOKEN:
        return False
    ps = int(cache.shape[1])
    if ps <= 0 or (ps & (ps - 1)) != 0:
        return False
    page_stride = int(cache.stride(0))
    if page_stride < ps * _V4_BYTES_PER_TOKEN or page_stride % 16 != 0:
        return False
    if cache.data_ptr() % 16 != 0:
        return False
    return True


def can_use_sparse_mla_q8kv8_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    indices: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
) -> bool:
    """Return True if inputs satisfy the SM90 Q8KV8 V4 paged sparse decode contract."""
    if not (q.is_cuda and q.dtype == torch.bfloat16):
        return False
    if q.ndim != 4 or q.shape[1] != 1:
        return False
    b, _, h_q, d_qk = q.shape
    if b > 1024 or h_q not in _SUPPORTED_HEADS or d_qk != _HEAD_DIM_QK:
        return False
    if head_dim_v != _HEAD_DIM_V:
        return False
    device = q.device
    if (
        indices is None
        or topk_length is None
        or not (indices.is_cuda and indices.device == device and indices.dtype == torch.int32)
        or not (
            topk_length.is_cuda
            and topk_length.device == device
            and topk_length.dtype == torch.int32
        )
    ):
        return False
    if not _is_valid_v4_kv_cache(k_cache, device):
        return False
    if attn_sink is not None and not (
        attn_sink.is_cuda and attn_sink.device == device and attn_sink.numel() >= h_q
    ):
        return False
    if extra_k_cache is not None:
        if (
            extra_indices is None
            or not (
                extra_indices.is_cuda
                and extra_indices.device == device
                and extra_indices.dtype == torch.int32
            )
        ):
            return False
        if extra_topk_length is not None and not (
            extra_topk_length.is_cuda
            and extra_topk_length.device == device
            and extra_topk_length.dtype == torch.int32
        ):
            return False
        if not _is_valid_v4_kv_cache(extra_k_cache, device):
            return False
    return True


@debug_kernel_api
def sparse_mla_q8kv8_decode_fwd(
    q: torch.Tensor,  # [B, 1, H_q, 512], bfloat16
    k_cache: torch.Tensor,  # [N_pages, P, 1, 584], uint8 (KVLayout.V4)
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta,
    softmax_scale: Optional[float] = None,
    indices: Optional[torch.Tensor] = None,  # [B, 1, topk] int32
    topk_length: Optional[torch.Tensor] = None,  # [B] int32
    attn_sink: Optional[torch.Tensor] = None,  # [H_q] float32
    extra_k_cache: Optional[torch.Tensor] = None,  # [N_ext_pages, P_ext, 1, 584] uint8
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,  # [B, 1, extra_topk] int32
    extra_topk_length: Optional[torch.Tensor] = None,  # [B] int32
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM90 Q8KV8 FP8 Paged Sparse Decode MLA (KVLayout.V4).

    Returns ``out`` of shape ``[B, 1, H_q, 512]`` in ``bfloat16`` (matching
    ``flash_mla_with_kvcache(...)[0]``). Zero host syncs (CUDA Graph safe).
    """
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"q must have shape (B, 1, H_q, 512), got {tuple(q.shape)}")
    b, _, h_q, d_qk = q.shape
    if h_q not in _SUPPORTED_HEADS or d_qk != _HEAD_DIM_QK or head_dim_v != _HEAD_DIM_V:
        raise ValueError(
            f"Unsupported shape h_q={h_q}, d_qk={d_qk}, head_dim_v={head_dim_v}"
        )
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError(f"q must be CUDA bfloat16, got {q.dtype} on {q.device}")
    if indices is None or topk_length is None:
        raise ValueError("indices and topk_length are required")

    device = q.device
    if softmax_scale is None:
        softmax_scale = d_qk ** (-0.5)

    # Ensure 16-byte aligned uint4 loads for Q
    if (
        q.stride(-1) != 1
        or q.data_ptr() % 16 != 0
        or q.stride(0) % 8 != 0
        or q.stride(2) % 8 != 0
    ):
        q = q.contiguous()

    if indices.stride(-1) != 1:
        indices = indices.contiguous()
    if not topk_length.is_contiguous():
        topk_length = topk_length.contiguous()

    meta = tile_scheduler_metadata.tile_scheduler_metadata
    num_splits = tile_scheduler_metadata.num_splits
    if meta is None or num_splits is None:
        raise ValueError(
            "tile_scheduler_metadata and num_splits must be populated before "
            "calling sparse_mla_q8kv8_decode_fwd"
        )
    if not meta.is_contiguous():
        meta = meta.contiguous()
    if not num_splits.is_contiguous():
        num_splits = num_splits.contiguous()

    if out is None:
        out = torch.empty((b, 1, h_q, head_dim_v), dtype=torch.bfloat16, device=device)
    else:
        if (
            tuple(out.shape) != (b, 1, h_q, head_dim_v)
            or out.dtype != torch.bfloat16
            or out.device != device
            or not out.is_contiguous()
            or out.data_ptr() % 16 != 0
        ):
            raise ValueError(f"Invalid out buffer: {out.shape}/{out.dtype}/{out.device}")

    if b == 0:
        return out

    num_sm_parts = int(meta.shape[0])
    max_splits = b + num_sm_parts + 1
    o_accum = torch.empty((max_splits, h_q, head_dim_v), dtype=torch.float32, device=device)
    lse_accum = torch.empty((max_splits, h_q), dtype=torch.float32, device=device)

    has_attn_sink = 1 if attn_sink is not None else 0
    if attn_sink is not None:
        if not attn_sink.is_contiguous() or attn_sink.dtype != torch.float32:
            attn_sink = attn_sink.to(dtype=torch.float32).contiguous()
        sink_arg = attn_sink
    else:
        sink_arg = lse_accum  # unused placeholder when has_attn_sink == 0

    if k_cache.dtype != torch.uint8:
        k_cache = k_cache.view(torch.uint8)
    swa_page_size = int(k_cache.shape[1])
    swa_page_stride_bytes = int(k_cache.stride(0))
    swa_max_tokens = int(k_cache.shape[0]) * swa_page_size
    topk = int(indices.shape[-1])
    stride_swa_indices_b = int(indices.stride(0))

    cuda_stream = _get_current_stream_raw(device.index)
    dispatch_swa, dispatch_dual, _ = _get_entries()

    if extra_k_cache is not None:
        if extra_k_cache.dtype != torch.uint8:
            extra_k_cache = extra_k_cache.view(torch.uint8)
        if extra_indices_in_kvcache is None:
            raise ValueError("extra_indices_in_kvcache is required with extra_k_cache")
        if extra_indices_in_kvcache.stride(-1) != 1:
            extra_indices_in_kvcache = extra_indices_in_kvcache.contiguous()
        has_extra_len = 1 if extra_topk_length is not None else 0
        if extra_topk_length is not None:
            if not extra_topk_length.is_contiguous():
                extra_topk_length = extra_topk_length.contiguous()
            ext_len_arg = extra_topk_length
        else:
            ext_len_arg = topk_length  # unused placeholder when has_extra_len == 0

        extra_page_size = int(extra_k_cache.shape[1])
        extra_page_stride_bytes = int(extra_k_cache.stride(0))
        extra_max_tokens = int(extra_k_cache.shape[0]) * extra_page_size
        extra_topk = int(extra_indices_in_kvcache.shape[-1])
        stride_extra_indices_b = int(extra_indices_in_kvcache.stride(0))

        dispatch_dual(
            q,
            k_cache,
            indices,
            topk_length,
            extra_k_cache,
            extra_indices_in_kvcache,
            ext_len_arg,
            sink_arg,
            meta,
            num_splits,
            o_accum,
            lse_accum,
            out,
            b,
            h_q,
            int(q.stride(0)),
            int(q.stride(2)),
            swa_page_stride_bytes,
            swa_page_size,
            swa_max_tokens,
            topk,
            stride_swa_indices_b,
            extra_page_stride_bytes,
            extra_page_size,
            extra_max_tokens,
            extra_topk,
            stride_extra_indices_b,
            has_extra_len,
            num_sm_parts,
            float(softmax_scale),
            has_attn_sink,
            cuda_stream,
        )
    else:
        dispatch_swa(
            q,
            k_cache,
            indices,
            topk_length,
            sink_arg,
            meta,
            num_splits,
            o_accum,
            lse_accum,
            out,
            b,
            h_q,
            int(q.stride(0)),
            int(q.stride(2)),
            swa_page_stride_bytes,
            swa_page_size,
            swa_max_tokens,
            topk,
            stride_swa_indices_b,
            num_sm_parts,
            float(softmax_scale),
            has_attn_sink,
            cuda_stream,
        )

    return out
