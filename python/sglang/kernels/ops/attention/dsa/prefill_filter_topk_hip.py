"""DSA prefill indexer top-k on gfx950 without the ``[rows, keys]`` logits matrix
(csrc/dsa/prefill_filter_topk_hip.cuh).

A strided sample of each row's scores sets a per-row threshold; one scoring launch
then keeps only the keys that reach it and a select launch takes the exact top-k of
those. A row the threshold served badly is redone by its select block, exactly and
slowly, so nothing is read back. The scores are bit-identical to AITER's FlyDSL
``fp8_mqa_logits`` (the mfma32x32x64 variants it picks for 32 heads), so the selected
scores are those of the dense path; equal scores at the k-th place go to the lowest
positions.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch
from packaging.version import Version

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_HEADS = 32
HEAD_DIM = 128
TOPK = 2048
# index K rows the launchers accept (check_inputs)
MAX_KEYS = (1 << 24) - 1
# Odd, so a sample does not lock onto a period of the context.
SAMPLE_STRIDE = 61
# The sample's j-th largest score is the threshold, j this many standard deviations
# over the sample's expected share of the top-k: about 2 * topk keys reach it, and
# fewer than topk (a row to redo) at this many sigmas of a uniform sample.
SIGMAS = 5.0
# (position, score) pairs a row's slab holds: kCandCap of the kernels
SLAB = 8192
_TILE = 32
# One wave per block, 2048 of them resident on the 256 CUs of an MI350X / MI355X.
# A scoring launch wants about four times that: measured at 1118 rows x 140K keys,
# 2240 / 4480 / 8960 / 17920 blocks take 1241 / 1002 / 944 / 948 us.
_TARGET_BLOCKS = 8192
_MAX_SPLITS = 64
# tiles a block keeps at least: below it the per-block row setup shows
_MIN_SPLIT_TILES = 8
# threads of a threshold / select block
_THRESHOLD_THREADS = 256
_SELECT_THREADS = 512
_ROWS_PER_WAVE = 4
# FlyDSL's picks for 32 heads (_auto_variant), which the scores are tested against
_FLYDSL_VARIANTS = (
    "mfma32x32x64_bkv64_r2_w2_lds3",
    "mfma32x32x64_bkv64_r2_w4_lds3",
)
# contract=off: the scores must round exactly as FlyDSL fp8_mqa_logits does;
# no-honor-nans: one v_max per relu instead of two
_SCORE_CFLAGS = [
    "-O3",
    "-ffp-contract=off",
    "-fno-honor-nans",
    "-mllvm",
    "-amdgpu-mfma-vgpr-form",
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
]


def _flydsl_fma_head_sum() -> bool:
    """kFma of the kernels: whether FlyDSL fp8_mqa_logits' head sum is an FMA chain."""
    try:
        import flydsl
    except ImportError:
        return True
    # FlyDSL's LLVM decides (AITER builds the kernel fast-math): releases 0.5.0 to 0.5.4
    # round every product, 0.5.5 and 0.6.0 fuse them. base_version as in AITER's gate.
    return Version(Version(flydsl.__version__).base_version) >= Version("0.5.5")


@cache_once
def _score_module(rows_per_wave: int) -> Module:
    args = make_cpp_args(rows_per_wave, _flydsl_fma_head_sum())
    return load_jit(
        "dsa_prefill_filter_topk_score_hip",
        *args,
        cuda_files=["dsa/prefill_filter_topk_hip.cuh"],
        cuda_wrappers=[
            ("sample", f"PrefillFilterTopkHip<{args}>::sample"),
            ("filter", f"PrefillFilterTopkHip<{args}>::filter"),
        ],
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


@cache_once
def _select_module() -> Module:
    args = make_cpp_args(_THRESHOLD_THREADS, _SELECT_THREADS, _flydsl_fma_head_sum())
    return load_jit(
        "dsa_prefill_filter_topk_select_hip",
        *args,
        cuda_files=["dsa/prefill_filter_topk_hip.cuh"],
        cuda_wrappers=[
            ("threshold", f"PrefillFilterTopkSelectHip<{args}>::threshold"),
            ("select", f"PrefillFilterTopkSelectHip<{args}>::select"),
        ],
        # redoing a row rescores it: the same flags as the scoring module
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


def matches_prefill_logits(logits_fn) -> bool:
    """Whether ``logits_fn`` (the dense prefill logits) scores as this kernel does:
    FlyDSL fp8_mqa_logits on its own variant pick, not the Triton fallback."""
    if logits_fn.__name__ != "flydsl_fp8_mqa_logits":
        return False
    forced_variant = os.environ.get("FLYDSL_FP8_MQA_LOGITS_VARIANT", "")
    return not forced_variant or forced_variant in _FLYDSL_VARIANTS


def build() -> None:
    """Compile the JIT modules prefill_filter_topk uses."""
    _score_module(_ROWS_PER_WAVE)
    _select_module()


def workspace_bytes_per_row(n_kv: int) -> int:
    """Device bytes prefill_filter_topk allocates per query row over ``n_kv`` keys:
    its sample row, threshold, slab and count. No [rows, keys] matrix."""
    slots = -(-n_kv // SAMPLE_STRIDE)
    return -(-slots // _TILE) * _TILE * 4 + 4 + SLAB * 8 + 4


def _splits(blocks: int, keys: int) -> int:
    """Shares of the key window per row group, a block each."""
    want = -(-_TARGET_BLOCKS // max(blocks, 1))
    return max(1, min(want, _MAX_SPLITS, keys // (_MIN_SPLIT_TILES * _TILE)))


def prefill_filter_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    out: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    *,
    rows_per_wave: int = _ROWS_PER_WAVE,
    splits: Optional[int] = None,
    sigmas: float = SIGMAS,
) -> None:
    """``out[r] = offsets[r] +`` the ``topk`` positions ``j - ks[r]`` of row ``r``'s
    largest ``kv_scale[j] * sum_h weights[r, h] * relu(q_fp8[r, h] . kv_fp8[j])`` over
    ``j`` in ``[ks[r], ke[r])``, equal scores by lowest position, in no particular
    order; a row of fewer than ``topk`` keys gets them all, then -1.
    """
    rows = q_fp8.shape[0]
    n_kv = kv_fp8.shape[0]
    device = q_fp8.device
    score = _score_module(rows_per_wave)
    select = _select_module()
    blocks = -(-rows // rows_per_wave)
    slots = -(-n_kv // SAMPLE_STRIDE)
    sample = torch.empty(
        (rows, -(-slots // _TILE) * _TILE), dtype=torch.float32, device=device
    )
    thr = torch.empty((rows,), dtype=torch.float32, device=device)
    cand = torch.empty((rows, SLAB), dtype=torch.int64, device=device)
    cnt = torch.empty((rows,), dtype=torch.int32, device=device)
    score.sample(
        q_fp8,
        kv_fp8,
        kv_scale,
        weights,
        ks,
        ke,
        sample,
        SAMPLE_STRIDE,
        _splits(blocks, slots),
    )
    select.threshold(sample, ks, ke, thr, cnt, n_kv, SAMPLE_STRIDE, topk, sigmas)
    if splits is None:
        splits = _splits(blocks, n_kv)
    score.filter(q_fp8, kv_fp8, kv_scale, weights, ks, ke, thr, cand, cnt, splits)
    select.select(q_fp8, kv_fp8, kv_scale, weights, ks, ke, cand, cnt, offsets, out)
