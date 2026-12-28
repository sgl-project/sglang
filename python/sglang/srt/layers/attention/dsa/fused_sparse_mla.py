"""Fused FP8 sparse MLA decode on the DSA trtllm route (SGLANG_OPT_DSA_FUSED_SPARSE_MLA).

Nope-only FP8 calls of 1-32 rows (decode, draft decode and extend, target verify) run
kernels.ops.attention.dsa.fp8_sparse_mla_decode instead of trtllm-gen. With
SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV, the absorbed-MLA forward opens a deferral scope around
the attention call (``defer_merge_to_w_uv``): the backend then leaves the split merge pending,
returns an unwritten latent, and the W_UV projection that follows (``project_deferred_merge``)
merges and projects in one kernel.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Iterator, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsa.fp8_sparse_mla_decode import (
    fp8_sparse_mla_decode_splits,
    fp8_sparse_mla_merge,
    fp8_sparse_mla_merge_w_uv,
)
from sglang.srt.environ import SparseMlaWUvFusion, envs

logger = logging.getLogger(__name__)

_ENABLED = envs.SGLANG_OPT_DSA_FUSED_SPARSE_MLA.get()
_BULK_KV_GATHER = envs.SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BULK_KV_GATHER.get()
_W_UV_FUSION = (
    SparseMlaWUvFusion(envs.SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV.get())
    if _ENABLED
    else SparseMlaWUvFusion.OFF
)
# trtllm-gen's skip-softmax approximation has no counterpart in the fused kernel.
_SKIP_SOFTMAX_SET = (
    envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None
)

_MAX_ROWS = 32
_LATENT_DIM = 512
_V_HEAD_DIM = 256
_HEADS_PER_RANK = (8, 16)
_MAX_COLS = 17 * 128
_LOG2E = 1.0 / math.log(2.0)

# (partial, stats) per (device, top-k columns), sized for the most rows, heads and splits.
_workspaces: dict = {}


class _MergeHandoff:
    """The split merge the backend left to the W_UV projection of the same layer."""

    def __init__(self) -> None:
        self.defer = False
        # (latent data_ptr, rows, splits, scale_log2, partial, stats), or None
        self.pending: Optional[
            Tuple[int, int, int, float, torch.Tensor, torch.Tensor]
        ] = None


_handoff = _MergeHandoff()
_logged: set = set()


def _log_once(key: str, msg: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(msg)


def is_enabled() -> bool:
    return _ENABLED


def w_uv_fusion_enabled() -> bool:
    return _W_UV_FUSION != SparseMlaWUvFusion.OFF


def is_eligible(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: Optional[torch.Tensor],
    kv_cache_dim: int,
    num_heads: int,
    kernel_heads: int,
    qk_rope_head_dim: int,
) -> bool:
    """q: [rows, heads, 512] FP8; page_table: [rows, cols] int32 slots; lengths: [>= rows] int32."""
    return (
        _ENABLED
        and num_heads in _HEADS_PER_RANK
        and kernel_heads == num_heads
        and qk_rope_head_dim == 0
        and kv_cache_dim == _LATENT_DIM
        and lengths is not None
        and not _SKIP_SOFTMAX_SET
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        and q.shape[-1] == _LATENT_DIM
        and 1 <= q.shape[0] <= _MAX_ROWS
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.stride(-1) == 1
        and page_table.shape[0] == q.shape[0]
        and lengths.shape[0] >= q.shape[0]
        and page_table.shape[1] <= _MAX_COLS
    )


def is_w_uv_eligible(w_uv: Optional[torch.Tensor], num_local_heads: int) -> bool:
    """w_uv: [heads, 512, 256] bf16, v- or d-contiguous."""
    if not w_uv_fusion_enabled() or w_uv is None or w_uv.dtype != torch.bfloat16:
        return False
    if num_local_heads not in _HEADS_PER_RANK or w_uv.dim() != 3:
        return False
    if tuple(w_uv.shape) != (num_local_heads, _LATENT_DIM, _V_HEAD_DIM):
        return False
    if w_uv.stride(0) != _LATENT_DIM * _V_HEAD_DIM:
        return False
    return (w_uv.stride(2) == 1 and w_uv.stride(1) == _V_HEAD_DIM) or (
        w_uv.stride(1) == 1 and w_uv.stride(2) == _LATENT_DIM
    )


@contextlib.contextmanager
def defer_merge_to_w_uv(enabled: bool) -> Iterator[None]:
    """Around the attention call whose output feeds the plain bf16 W_UV bmm."""
    _handoff.defer = enabled
    try:
        yield
    finally:
        _handoff.defer = False


def _tokens_per_split(rows: int, heads: int) -> int:
    # 256 tokens per CTA is faster from 10 rows at 16 heads and from 4 rows at 8 heads (GB300 bench).
    return 256 if rows >= (4 if heads == 8 else 10) else 128


def _workspace(device: torch.device, cols: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, cols)
    ws = _workspaces.get(key)
    if ws is None:
        splits = -(-cols // 128)
        heads = max(_HEADS_PER_RANK)
        ws = (
            torch.empty(
                _MAX_ROWS * splits * heads * _LATENT_DIM,
                dtype=torch.float32,
                device=device,
            ),
            torch.empty(
                _MAX_ROWS * splits * heads * 2, dtype=torch.float32, device=device
            ),
        )
        _workspaces[key] = ws
    return ws


def forward(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    bmm1_scale: float,
    allow_defer: bool,
) -> torch.Tensor:
    """Returns the latent [rows, 1, heads, 512] bf16; unwritten while its merge is deferred."""
    if _handoff.pending is not None:
        raise RuntimeError(
            "fused sparse MLA: a deferred merge was not consumed by the W_UV projection"
        )
    rows, cols, heads = q.shape[0], page_table.shape[1], q.shape[-2]
    tokens = _tokens_per_split(rows, heads)
    splits = -(-cols // tokens)
    partial, stats = _workspace(q.device, cols)
    scale_log2 = float(bmm1_scale) * _LOG2E
    fp8_sparse_mla_decode_splits(
        q.reshape(rows, heads * _LATENT_DIM).view(torch.uint8),
        kv_cache.view(torch.uint8).reshape(-1),
        page_table,
        lengths[:rows],
        partial,
        stats,
        scale_log2=scale_log2,
        tokens_per_split=tokens,
        bulk_kv_gather=_BULK_KV_GATHER,
    )
    out = torch.empty(
        (rows, 1, heads, _LATENT_DIM), dtype=torch.bfloat16, device=q.device
    )
    _log_once(
        "core",
        f"Fused FP8 sparse MLA decode in use ({heads} heads, "
        f"bulk KV gather {_BULK_KV_GATHER})",
    )
    if _handoff.defer and allow_defer:
        _handoff.pending = (out.data_ptr(), rows, splits, scale_log2, partial, stats)
        return out
    fp8_sparse_mla_merge(
        partial,
        stats,
        out.view(rows, heads * _LATENT_DIM),
        splits=splits,
        scale_log2=scale_log2,
    )
    return out


def project_deferred_merge(
    *, attn_output: torch.Tensor, w_uv: torch.Tensor, out: torch.Tensor
) -> bool:
    """If the merge of ``attn_output`` was deferred, merge and project it by ``w_uv`` into
    ``out`` [rows, heads * 256] bf16 and return True."""
    pending = _handoff.pending
    if pending is None:
        return False
    ptr, rows, splits, scale_log2, partial, stats = pending
    if ptr != attn_output.data_ptr() or attn_output.shape[0] != rows:
        raise RuntimeError(
            "fused sparse MLA: the deferred merge does not match the W_UV input"
        )
    _handoff.pending = None
    _log_once(
        "w_uv",
        f"Fused FP8 sparse MLA merge + W_UV in use ({_W_UV_FUSION.name.lower()})",
    )
    fp8_sparse_mla_merge_w_uv(
        partial,
        stats,
        w_uv,
        out,
        splits=splits,
        scale_log2=scale_log2,
        per_row=_W_UV_FUSION == SparseMlaWUvFusion.PER_ROW,
    )
    return True
