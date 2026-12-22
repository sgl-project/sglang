"""QSA prefill block selection on gfx950 (MI355X): the top-512 compressed blocks of each request-relative row.

Contract, the same as the QSA relative prefill scorer followed by a top-512 (``qsa_mqa_prefill_relative`` +
``qsa_fast_topk`` in ``srt/layers/attention/qsa``): row r scores the keys ``[starts[r], ends[r])`` (cut at the key
count) as ``sum over its 4 heads of relu(q[r, h] . k[j])`` and returns the 512 highest-scoring ones as row-relative
block ids. Here the scores are the scorer's fp32 sums before its 1/sqrt(head_dim) scale (same order), the result is
exact (ties at the 512th score take the lowest columns), and every row is written in ascending column order, -1
padded; a row of at most 512 keys gets 0..L-1, an empty or padded row (end <= start) all -1.

How (qsa_filtered_topk.hip): sample every 16th key, take the 64th largest sample (low 16 bits cleared) as a per-row
threshold, score every key once more and keep only those at or above it, then an exact top-512 of those candidates.
A row whose candidates cannot prove its top-512 (fewer than min(512, L), more than 2048, or a split overflow) is
redone exactly by one persistent fallback launch, so the result never depends on the threshold.

Coverage: gfx950 only, built with hipcc at first use (``available()``; any build or load failure leaves it
unavailable and the caller keeps the stock path). Inputs: q bf16 [rows, 4, 128], keys bf16 [K, 1, 128] with K > 0,
int32 starts / ends, ``width`` = max row length rounded up to a multiple of 4, at most 65536. The caller checks
these (``supports()``). Measured on MI355X for rows >= 7168 and widths >= 16384, where it is faster than the stock
path; the caller only sends those.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib, hipcc_path

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qsa_filtered_topk.hip")

TOPK = 512
HEADS, HEAD_DIM = 4, 128
ALIGN = 4
MAX_WIDTH = 65536
# Sampling stride, samples ranked for the threshold, candidate slots per (row, key split).
SAMPLE_STRIDE, SAMPLE_RANK, CAND_CAP = 16, 64, 2048
# Blocks per CU of the sample and filter scorers (key splits are sized from these), and of the fallback.
SAMPLE_BLOCKS_PER_CU, FILTER_BLOCKS_PER_CU, FALLBACK_BLOCKS_PER_CU = 6, 4, 1
# Candidate buffer cap: rows * key splits * CAND_CAP * 8 B. Key splits are reduced to stay under it.
CAND_BUDGET_BYTES = 512 * 1024 * 1024
# Rows per pipeline pass: the most that fit the candidate budget with one key split, so the budget holds at any row
# count. The sample scores are freed before the candidates are allocated, so a pass peaks at the larger of the two
# phases: workspace_bytes(), at most ~580 MiB (32768 rows; ~545 MiB at the served 16384), not reserved by the memory
# planner (the stock loop's logits budget is 128 MiB).
MAX_ROWS_PER_PASS = CAND_BUDGET_BYTES // (CAND_CAP * 8)

_mod = None  # None: not tried yet; False: unavailable
_fns = {}
_cus = None


_KERNELS = (
    "qsa_ftk_sample_scores",
    "qsa_ftk_threshold_16",
    "qsa_ftk_threshold_32",
    "qsa_ftk_threshold_64",
    "qsa_ftk_filter",
    "qsa_ftk_select",
    "qsa_ftk_exact_fallback",
)


def _build() -> ctypes.c_void_p:
    tmp = tempfile.mkdtemp(prefix="sglang_qsa_ftk_")
    co = os.path.join(tmp, "k.co")
    # Scores of finite inputs are never NaN; without -fno-honor-nans every relu also quiets its input.
    cmd = [
        hipcc_path(),
        "--genco",
        "--offload-arch=gfx950",
        "-O3",
        "-fno-honor-nans",
        "-o",
        co,
        _SRC,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        mod = ctypes.c_void_p()
        check_hip(
            hip_lib().hipModuleLoad(ctypes.byref(mod), co.encode()), "hipModuleLoad"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # the loaded module no longer needs it
    # Every entry point now, so a missing one leaves the path off instead of failing a call.
    for name in _KERNELS:
        _fns[name] = HipKernel(mod, name).fn
    return mod


def available() -> bool:
    """Whether the kernels run here: a gfx950 device and a successful build (tried once per process)."""
    global _mod
    if _mod is None:
        _mod = False
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx950":
            return False
        try:
            _mod = _build()
        except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            RuntimeError,
        ) as e:
            detail = getattr(e, "stderr", None) or e
            logger.warning("QSA filtered top-k unavailable (build failed): %s", detail)
            _mod = False
    return _mod is not False


def supports(
    q: torch.Tensor,
    keys: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> bool:
    return (
        q.dtype == torch.bfloat16
        and q.dim() == 3
        and tuple(q.shape[1:]) == (HEADS, HEAD_DIM)
        and keys.dtype == torch.bfloat16
        and keys.dim() == 3
        and tuple(keys.shape[1:]) == (1, HEAD_DIM)
        and keys.shape[0] > 0
        and starts.dtype == torch.int32
        and ends.dtype == torch.int32
        and starts.numel() == q.shape[0]
        and ends.numel() == q.shape[0]
        and 0 < width <= MAX_WIDTH
        and width % ALIGN == 0
    )


def _launch(name: str, grid: Tuple[int, int], block: int, *args) -> None:
    fn = _fns.get(name)
    if fn is None:
        fn = _fns[name] = HipKernel(_mod, name).fn
    vals = []
    for a in args:
        if isinstance(a, torch.Tensor):
            vals.append(ctypes.c_void_p(a.data_ptr()))
        elif a is None:
            vals.append(ctypes.c_void_p(None))
        else:
            vals.append(ctypes.c_int(a))
    params = (ctypes.c_void_p * len(vals))(*(ctypes.addressof(v) for v in vals))
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = hip_lib().hipModuleLaunchKernel(
        fn, grid[0], grid[1], 1, block, 1, 1, 0, stream, params, None
    )
    check_hip(rc, f"launch {name}")


def _num_cus() -> int:
    global _cus
    if _cus is None:
        _cus = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _cus


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _splits(rows: int, width: int) -> Tuple[int, int]:
    """Key splits of the sample scorer and of the filter for a pass of `rows` rows."""
    row_blocks = _cdiv(rows, 32)
    samples = width // SAMPLE_STRIDE + 2
    sample_splits = max(
        1,
        min(
            _cdiv(SAMPLE_BLOCKS_PER_CU * _num_cus(), row_blocks),
            _cdiv(samples, 64),
            1024,
        ),
    )
    cand_splits = max(1, CAND_BUDGET_BYTES // (row_blocks * 32 * CAND_CAP * 8))
    filter_splits = max(
        1,
        min(
            _cdiv(FILTER_BLOCKS_PER_CU * _num_cus(), row_blocks),
            _cdiv(width, 64),
            1024,
            cand_splits,
        ),
    )
    return sample_splits, filter_splits


def workspace_bytes(rows: int, width: int) -> int:
    """Peak transient device memory of one call (rows are processed MAX_ROWS_PER_PASS at a time): the sample phase
    (scores + thresholds), the filter phase (thresholds, counts, candidates, blocks, flags) or the fallback (blocks,
    flags, scratch), whichever is largest."""
    r = min(rows, MAX_ROWS_PER_PASS)
    _, filter_splits = _splits(r, width)
    samples = width // SAMPLE_STRIDE + 2
    sample_phase = r * (samples + 1) * 4
    filter_phase = (
        r * (1 + filter_splits + TOPK + 1) * 4 + r * filter_splits * CAND_CAP * 8
    )
    fallback = (
        r * (TOPK + 1) * 4 + FALLBACK_BLOCKS_PER_CU * _num_cus() * (width + 4) * 4
    )
    return max(sample_phase, filter_phase, fallback)


def filtered_blocks(q, keys, starts, ends, width) -> Tuple[torch.Tensor, torch.Tensor]:
    """Blocks [rows, 512] from the threshold-filtered candidates, and flag [rows] (1: the fallback must redo the row;
    its blocks are -1 meanwhile). Contiguous inputs, rows <= MAX_ROWS_PER_PASS."""
    dev = q.device
    rows, nkeys = q.shape[0], keys.shape[0]
    samples = width // SAMPLE_STRIDE + 2
    sample_splits, filter_splits = _splits(rows, width)
    slog = torch.empty((rows, samples), dtype=torch.float32, device=dev)
    thr = torch.empty(rows, dtype=torch.float32, device=dev)
    row_blocks = _cdiv(rows, 32)
    _launch("qsa_ftk_sample_scores", (row_blocks, sample_splits), 512, starts, ends, keys, q, nkeys, rows,
            sample_splits, SAMPLE_STRIDE, slog, samples, None, None, None, 0)  # fmt: skip
    per_lane = _cdiv(samples, 64)
    npl = 16 if per_lane <= 16 else 32 if per_lane <= 32 else 64
    _launch(f"qsa_ftk_threshold_{npl}", (_cdiv(rows, 4), 1), 256, starts, ends, slog, thr, samples, SAMPLE_STRIDE,
            SAMPLE_RANK, rows, nkeys)  # fmt: skip
    # Freed before the candidates exist (same stream), so the two never add up.
    del slog
    cnt = torch.empty(rows * filter_splits, dtype=torch.int32, device=dev)
    cand = torch.empty(
        (rows * filter_splits * CAND_CAP, 2), dtype=torch.int32, device=dev
    )
    blocks = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    flag = torch.empty(rows, dtype=torch.int32, device=dev)
    _launch("qsa_ftk_filter", (row_blocks, filter_splits), 512, starts, ends, keys, q, nkeys, rows, filter_splits, 1,
            None, 0, thr, cnt, cand, CAND_CAP)  # fmt: skip
    _launch("qsa_ftk_select", (_cdiv(rows, 4), 1), 256, starts, ends, cnt, cand, blocks, flag, filter_splits,
            CAND_CAP, rows, nkeys)  # fmt: skip
    return blocks, flag


def exact_fallback(
    q, keys, starts, ends, width, flag, blocks, force: bool = False
) -> torch.Tensor:
    """Rewrites blocks[row] exactly for every row with flag != 0 (every row when `force`)."""
    grid = FALLBACK_BLOCKS_PER_CU * _num_cus()
    scratch = torch.empty((grid, width + 4), dtype=torch.float32, device=q.device)
    _launch("qsa_ftk_exact_fallback", (grid, 1), 512, starts, ends, keys, q, keys.shape[0], q.shape[0], flag, blocks,
            scratch, width + 4, int(force))  # fmt: skip
    return blocks


def qsa_prefill_filtered_topk(
    q: torch.Tensor,
    keys: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> Optional[torch.Tensor]:
    """Top-512 row-relative blocks [rows, 512] int32 (contract above), or None when ``available()`` or ``supports()``
    is False."""
    if not (supports(q, keys, starts, ends, width) and available()):
        return None
    q, keys = q.contiguous(), keys.contiguous()
    starts, ends = starts.contiguous(), ends.contiguous()
    rows = q.shape[0]
    if rows <= MAX_ROWS_PER_PASS:
        blocks, flag = filtered_blocks(q, keys, starts, ends, width)
        return exact_fallback(q, keys, starts, ends, width, flag, blocks)
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=q.device)
    for r0 in range(0, rows, MAX_ROWS_PER_PASS):
        r1 = min(r0 + MAX_ROWS_PER_PASS, rows)
        blocks, flag = filtered_blocks(
            q[r0:r1], keys, starts[r0:r1], ends[r0:r1], width
        )
        out[r0:r1] = exact_fallback(
            q[r0:r1], keys, starts[r0:r1], ends[r0:r1], width, flag, blocks
        )
    return out
