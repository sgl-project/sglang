"""Native MXFP4 DSA prefill indexer top-k on gfx950 without the ``[rows, keys]``
logits matrix (csrc/dsa/prefill_filter_topk_fp4_hip.cuh).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.attention.dsa.prefill_filter_topk_hip import (
    HEAD_DIM,
    NUM_HEADS,
    SAMPLE_STRIDE,
    SIGMAS,
    SLAB,
    TOPK,
    _SCORE_CFLAGS,
    _SELECT_THREADS,
    _THRESHOLD_THREADS,
    _TILE,
    _splits,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _score_module_fp4(rows_per_wave: int) -> Module:
    args = make_cpp_args(rows_per_wave)
    return load_jit(
        "dsa_prefill_filter_topk_fp4_score_hip",
        *args,
        cuda_files=["dsa/prefill_filter_topk_fp4_hip.cuh"],
        cuda_wrappers=[
            ("sample", f"PrefillFilterTopkFp4Hip<{args}>::sample"),
            ("filter", f"PrefillFilterTopkFp4Hip<{args}>::filter"),
        ],
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


@cache_once
def _select_module_fp4() -> Module:
    args = make_cpp_args(_THRESHOLD_THREADS, _SELECT_THREADS)
    return load_jit(
        "dsa_prefill_filter_topk_fp4_select_hip",
        *args,
        cuda_files=["dsa/prefill_filter_topk_fp4_hip.cuh"],
        cuda_wrappers=[
            ("threshold", f"PrefillFilterTopkFp4SelectHip<{args}>::threshold"),
            ("select", f"PrefillFilterTopkFp4SelectHip<{args}>::select"),
        ],
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


_FILTER_FP4_WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}


def release_prefill_filter_fp4_workspace(
    device: Optional[torch.device] = None,
) -> None:
    """Release cached prefill_filter_topk_fp4 workspace tensors."""
    if device is None:
        _FILTER_FP4_WORKSPACES.clear()
    else:
        _FILTER_FP4_WORKSPACES.pop(device, None)


def _get_filter_fp4_workspaces(
    device: torch.device, rows: int, sample_cols: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((rows, sample_cols), dtype=torch.float32, device=device),
            torch.empty((rows,), dtype=torch.float32, device=device),
            torch.empty((rows, SLAB), dtype=torch.int64, device=device),
            torch.empty((rows,), dtype=torch.int32, device=device),
        )
    ws = _FILTER_FP4_WORKSPACES.setdefault(device, {})
    need_sample = rows * sample_cols
    sample_buf = ws.get("sample")
    if sample_buf is None or sample_buf.numel() < need_sample:
        ws.pop("sample", None)
        del sample_buf
        sample_buf = torch.empty((need_sample,), dtype=torch.float32, device=device)
        ws["sample"] = sample_buf
    need_cand = rows * SLAB
    cand_buf = ws.get("cand")
    if cand_buf is None or cand_buf.numel() < need_cand:
        ws.pop("cand", None)
        del cand_buf
        cand_buf = torch.empty((need_cand,), dtype=torch.int64, device=device)
        ws["cand"] = cand_buf
    thr_buf = ws.get("thr")
    if thr_buf is None or thr_buf.numel() < rows:
        ws.pop("thr", None)
        del thr_buf
        thr_buf = torch.empty((rows,), dtype=torch.float32, device=device)
        ws["thr"] = thr_buf
    cnt_buf = ws.get("cnt")
    if cnt_buf is None or cnt_buf.numel() < rows:
        ws.pop("cnt", None)
        del cnt_buf
        cnt_buf = torch.empty((rows,), dtype=torch.int32, device=device)
        ws["cnt"] = cnt_buf
    return (
        sample_buf[:need_sample].view(rows, sample_cols),
        thr_buf[:rows],
        cand_buf[:need_cand].view(rows, SLAB),
        cnt_buf[:rows],
    )


_FP4_TARGET_BLOCKS = 65536
_FP4_MAX_SPLITS = 256
_FP4_MIN_SPLIT_TILES = 32


def _splits_fp4(blocks: int, keys: int) -> int:
    """Shares of the key window per FP4 row group (higher parallelism for long cached KV)."""
    want = -(-_FP4_TARGET_BLOCKS // max(blocks, 1))
    return max(1, min(want, _FP4_MAX_SPLITS, keys // (_FP4_MIN_SPLIT_TILES * _TILE)))


def _default_rpw_fp4() -> int:
    raw = os.environ.get("SGLANG_ROCM_FILTER_TOPK_FP4_RPW", "4").strip()
    val = int(raw) if raw else 4
    if val not in (1, 2, 4):
        raise ValueError(
            f"SGLANG_ROCM_FILTER_TOPK_FP4_RPW must be 1, 2, or 4, got {raw!r}"
        )
    return val


def prefill_filter_topk_fp4(
    q_fp4,
    weights: torch.Tensor,
    weight_scale: float,
    kv_rows: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    out: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    *,
    rows_per_wave: Optional[int] = None,
    splits: Optional[int] = None,
    sigmas: float = SIGMAS,
) -> None:
    """MXFP4 version of ``prefill_filter_topk`` scoring ``Fp4IndexQuery`` directly
    against gathered 68-byte ``kv_rows`` [n_kv, 68] uint8."""
    if rows_per_wave is None:
        rows_per_wave = _default_rpw_fp4()
    qp = q_fp4.payload.contiguous()
    qs = q_fp4.scale.contiguous()
    w = weights
    if w.ndim == 3 and w.shape[-1] == 1:
        w = w.squeeze(-1)
    if w.dtype != torch.bfloat16:
        w = w.to(torch.bfloat16)
    w = w.contiguous()
    kv = kv_rows.contiguous()
    rows = qp.shape[0]
    n_kv = kv.shape[0]
    device = qp.device
    score = _score_module_fp4(rows_per_wave)
    select = _select_module_fp4()
    blocks = -(-rows // rows_per_wave)
    slots = -(-n_kv // SAMPLE_STRIDE)
    sample_cols = -(-slots // _TILE) * _TILE
    sample, thr, cand, cnt = _get_filter_fp4_workspaces(device, rows, sample_cols)
    score.sample(
        qp, qs, kv, w, float(weight_scale), ks, ke, sample, SAMPLE_STRIDE,
        _splits(blocks, slots),
    )  # fmt: skip
    select.threshold(sample, ks, ke, thr, cnt, n_kv, SAMPLE_STRIDE, topk, sigmas)
    if splits is None:
        splits = _splits_fp4(blocks, n_kv)
    score.filter(
        qp, qs, kv, w, float(weight_scale), ks, ke, thr, cand, cnt, splits
    )
    select.select(
        qp, qs, kv, w, float(weight_scale), ks, ke, cand, cnt, offsets, out
    )


__all__ = [
    "HEAD_DIM",
    "NUM_HEADS",
    "SAMPLE_STRIDE",
    "SIGMAS",
    "SLAB",
    "TOPK",
    "prefill_filter_topk_fp4",
]
