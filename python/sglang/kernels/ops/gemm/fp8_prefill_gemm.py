"""Prefill-width FP8 dense GEMMs on gfx950 (Muse Spark attention QKV / O projections, MoE pooler / unpooler).

Above the row counts ``fp8w_small_m_gemm`` serves, the GEMM is aiter's CK a8w8 row-wise kernel: FP8 e4m3
activation rows with one FP32 scale each, the FP8 weight copy ``quantize_weight`` makes at load (one FP32 scale per
output channel), BF16 output. The activation's per-row quantization is fused into the boundary kernel that produces
it where one exists (``fused_norm_residual`` with ``fp8_out``) and otherwise is ``quantize_rows_fp8`` here, one
Triton pass over the BF16 rows (5.9-6.9 TB/s; aiter's ``pertoken_quant`` reads these widths at 0.3 TB/s and would
cost more than the GEMM saves). Measured cold on MI355X at a 32K-token TP4 extend's shard width of 8192 rows,
quant + GEMM vs BF16 hipBLASLt (bench_prefill_fp8_dense.py): gathered Ulysses QKV [18432, 8192] 1649 -> 1259 us,
Ulysses O [8192, 8192] 734 -> 468, pooler [4096, 8192] 362 -> 315, unpooler [8192, 4096] 367 -> 319; per-rank QKV
[4608, 8192] 550 -> 394 and O [8192, 2048] 207 -> 176 at the same rows. aiter has no tuned a8w8 config for any
of these shapes (its default CK config runs at 1.7-2.6 PF/s). At the row counts in ``HIPBLASLT_ROWS`` the same FP8
operands go to hipBLASLt's row-wise FP8 GEMM (``torch._scaled_mm``) instead.
"""

import functools

import torch
import triton
import triton.language as tl
from packaging.version import Version

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported

F8 = torch.float8_e4m3fn
# Rows from which the CK GEMM (+ the row quantization) beats hipBLASLt, measured cold on MI355X
# (bench_prefill_fp8_dense.py): the per-rank TP4 / TP8 shapes only from 2048 rows (aiter's default a8w8 config is
# slower than BF16 at 129..1024 rows, +5..+90 %, -4..-18 % from 4096); the gathered Ulysses QKV / O [18432, 8192] /
# [8192, 8192] from any SP shard width (-3..-38 % at 256..2048 rows, -24..-39 % above).
MIN_ROWS = 2048
_MIN_ROWS = {(18432, 8192): 129, (8192, 8192): 129}
# K -> (rows per program, warps) for the row quantization; tuned on MI355X at 32768 rows (bench_prefill_fp8_dense.py
# --tune-quant): 29 / 68 / 135 us for K 2048 / 4096 / 8192, 5.9-6.9 TB/s.
_ROW_QUANT_CONFIGS = {2048: (1, 2), 4096: (1, 2), 8192: (1, 4)}
_gemm_a8w8_ck = None
# (N, K) -> the row counts M at which an [N, K] weight's GEMM runs on hipBLASLt's row-wise FP8 GEMM; every other
# (N, K, M) runs the CK kernel. hipBLASLt takes 0.61-0.84x of the CK default's time at these widths (measured cold on
# MI355X), with the same FP32 accumulation in another K order: its BF16 outputs are bitwise equal to CK's at 10 of
# the 16 widths and at most one ulp apart at the other 6. The rows are the widths Muse Spark's TP4 sequence-parallel prefill launches: torch._scaled_mm runs hipBLASLt's heuristic
# for every (M, N, K) it has not seen (0.1-0.3 ms of host time, CK 0.02 ms) and the first call of a width can load a
# solution for up to ~1.2 s (``warm_hipblaslt_widths``), so only fixed widths take it.
HIPBLASLT_ROWS = {
    # MoE pooler / unpooler: the shard widths of full 8K / 12K / 16K chunks.
    (4096, 8192): frozenset({2048, 3072, 4096}),
    (8192, 4096): frozenset({2048, 3072, 4096}),
    # Gathered Ulysses QKV: the shard widths of 2K-8K passes and the QKV chunks of a pipelined 16K chunk's shard.
    (18432, 8192): frozenset({512, 1024, 1536, 2048, 2560}),
    # Gathered Ulysses O: shard widths and pipelined row blocks.
    (8192, 8192): frozenset({768, 1024, 1280, 1536, 2560}),
}
# [N, K] -> launch of aiter's FlyDSL preshuffle a8w8 GEMM (tile_m, tile_n, tile_k, async copy, waves per EU, LDS
# stages) for a weight kept in its preshuffle layout (``preshuffle_weight``): the full-width QKV / O projections
# (gathered Ulysses shards, pipeline stages) and a pipeline stage's pooler / unpooler. One launch per weight shape
# at every row count, so a row chunk's rows equal the whole shard's.
PRESHUFFLE_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {
    (18432, 8192): (128, 256, 128, 1, 2, 2),
    (8192, 8192): (128, 256, 128, 1, 2, 2),
    (4096, 8192): (128, 256, 128, 1, 2, 2),
    (8192, 4096): (256, 128, 128, 1, 2, 2),
}
_preshuffle_gemm_a8 = None
_USE_TLX = envs.SGLANG_USE_TLX_FP8_PREFILL_GEMM.get()
# Rows from which tlx.ops.mm_fp8's own route beats CK, MI355X under uTLX (tlx_ports/ck/test_mm_fp8.py, CUDA-graph
# timed): at the 2048-row TP8 shards 0.62-0.86x of CK on QKV / O / pooler / unpooler.
TLX_MIN_ROWS = 1024
# Below TLX_MIN_ROWS, per (N, K): (last row count, simple-kernel tile (block_m, block_n, block_k, warps, stages) or
# None for the kernel's own route). Only the gathered Ulysses QKV / O weights reach the FP8 GEMM below 2048 rows
# (_MIN_ROWS), e.g. the last prefill chunk's tail. CUDA-graph timed against CK on MI355X at 129..1023 rows
# (tlx_ports/ck/sweep_all.py, then through this dispatch at 44 row counts): 0.65-0.99x of CK on QKV, 0.73-0.98x
# on O, 0.87x summed.
_TLX_SMALL_M = {
    (18432, 8192): (
        (192, (64, 256, 128, 8, 3)),
        (511, (128, 128, 128, 4, 2)),
        (512, None),
        (767, (128, 128, 128, 4, 2)),
        (1023, None),
    ),
    (8192, 8192): (
        (255, (64, 64, 256, 8, 2)),
        (383, (128, 64, 128, 8, 3)),
        (575, (128, 128, 128, 8, 3)),
        (767, None),
        (1023, (128, 256, 128, 8, 3)),
    ),
    # The MoE pooler [4096, 8192] and unpooler [8192, 4096] (FP8 below 2048 rows only when opted in, see min_rows): vs
    # hipBLASLt BF16 at 128..2047 rows 0.37-0.66x and 0.41-0.79x (tlx_ports/ck/sweep_pool.py), so their tables run
    # to 2047 rows, past TLX_MIN_ROWS (the own route is slower there: 94.5 vs 63.2 us at 2047 rows for the pooler).
    (4096, 8192): (
        (255, None),
        (511, (128, 64, 128, 8, 3)),
        (767, (64, 64, 128, 4, 3)),
        (1535, (128, 128, 128, 4, 2)),
        (2047, (128, 256, 128, 8, 3)),
    ),
    (8192, 4096): (
        (255, (64, 64, 256, 8, 3)),
        (383, (64, 128, 128, 4, 3)),
        (511, (128, 128, 128, 8, 3)),
        (2047, (128, 128, 128, 4, 2)),
    ),
}
# Under SGLANG_USE_TLX_FP8_PREFILL_POOLER_SMALL_M (opt-in, with SGLANG_USE_TLX_FP8_PREFILL_GEMM) the pooler / unpooler
# take their FP8 copies from this many rows, as QKV / O do, instead of from MIN_ROWS (where CK started to beat BF16).
# It changes those prefills' numerics: BF16 -> FP8 for prompts over 128 rows per rank (12 of 24 seeded greedy outputs
# diverge after a common prefix); the default keeps BF16 hipBLASLt below MIN_ROWS.
_TLX_MIN_ROWS_SMALL_M = 129
_TLX_POOLER_SMALL_M = envs.SGLANG_USE_TLX_FP8_PREFILL_POOLER_SMALL_M.get()


@triton.jit
def _quantize_rows_kernel(
    X,
    XQ,
    XS,
    M,
    stride_w,
    K: tl.constexpr,
    HW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    # Row r is K // HW pieces of HW contiguous columns, piece w at X + w * stride_w + r * HW (HW = K: row-major).
    src = (
        X
        + rows.to(tl.int64)[:, None] * HW
        + (cols // HW).to(tl.int64)[None, :] * stride_w
        + (cols % HW)[None, :]
    )
    x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    # 448 = e4m3 max; the floor keeps an all-zero row at zeros instead of NaN (same as the boundary kernel).
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-20)
    f8_max = tl.full(amax.shape, 448.0, tl.float32)
    # Correctly rounded per-row divisions (Triton's `/` is an approximate reciprocal on AMD), then one exact
    # multiply per element: bit-identical to torch's ``x * (448 / amax)`` and ``amax / 448``.
    scale = tl.div_rn(amax, f8_max)
    inv = tl.div_rn(f8_max, amax)
    xq = (x * inv[:, None]).to(tl.float8e4nv)
    tl.store(XQ + rows.to(tl.int64)[:, None] * K + cols[None, :], xq, mask=mask)
    tl.store(XS + rows, scale, mask=rows < M)


def _quantize(x: torch.Tensor, m: int, k: int, hw: int, stride_w: int):
    xq = torch.empty((m, k), device=x.device, dtype=F8)
    xs = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m == 0:
        return xq, xs
    block_m, warps = _ROW_QUANT_CONFIGS.get(k, (1, 4))
    _quantize_rows_kernel[(triton.cdiv(m, block_m),)](
        x,
        xq,
        xs,
        m,
        stride_w,
        k,
        hw,
        block_m,
        triton.next_power_of_2(k),
        num_warps=warps,
    )
    return xq, xs


def quantize_rows_fp8(x: torch.Tensor):
    """Per-row FP8 e4m3 copy of the BF16 rows ``x [M, K]`` and their FP32 scales [M]: ``xs = amax / 448`` and
    ``xq = fp8(x * (448 / amax))`` per row, so ``xq * xs[:, None] ~= x``."""
    assert x.dim() == 2 and x.dtype == torch.bfloat16
    x = x.contiguous()
    return _quantize(x, x.shape[0], x.shape[1], x.shape[1], 0)


def quantize_head_rows_fp8(x: torch.Tensor):
    """``quantize_rows_fp8(x.transpose(0, 1).reshape(M, W * HW))`` of ``x [W, M, HW]`` read in place: the Ulysses
    all-to-all output, this rank's token rows with the head blocks outermost."""
    assert x.dim() == 3 and x.dtype == torch.bfloat16
    x = x.contiguous()
    w, m, hw = x.shape
    return _quantize(x, m, w * hw, hw, m * hw)


def min_rows(n: int, k: int) -> int:
    """Rows from which an [N, K] weight's GEMM runs on the FP8 copy."""
    rows = _MIN_ROWS.get((n, k), MIN_ROWS)
    if _USE_TLX and _TLX_POOLER_SMALL_M and (n, k) in _TLX_SMALL_M:
        rows = min(rows, _TLX_MIN_ROWS_SMALL_M)
    return rows


def fp8_prefill_gemm_applies(x: torch.Tensor, fp8_weight) -> bool:
    """Whether ``fp8_prefill_gemm`` serves these operands: an activation (BF16 rows, or their FP8 copy) at or above
    the weight's ``min_rows`` against ``quantize_weight(W)``. The K / N multiples are what the CK row-wise kernels
    were checked with."""
    if fp8_weight is None or x.dim() != 2:
        return False
    n, k = fp8_weight[0].shape
    return (
        x.shape[0] >= min_rows(n, k)
        and x.dtype in (torch.bfloat16, F8)
        and x.shape[1] == k
        and k % 64 == 0
        and n % 64 == 0
    )


def _gemm():
    global _gemm_a8w8_ck
    if _gemm_a8w8_ck is None:
        from aiter import gemm_a8w8_CK

        _gemm_a8w8_ck = gemm_a8w8_CK
    return _gemm_a8w8_ck


@functools.cache
def _rowwise_scaled_mm_supported() -> bool:
    # ROCm row-wise FP8 torch._scaled_mm goes through hipBLASLt from torch 2.7 (pytorch/pytorch#144432); the
    # HIPBLASLT_ROWS widths were measured on gfx950 only.
    return is_gfx95_supported() and Version(torch.__version__).release >= (2, 7)


def on_hipblaslt(m: int, n: int, k: int) -> bool:
    """Whether an [N, K] weight's GEMM at M rows runs on hipBLASLt when the caller enables it (else on CK)."""
    return m in HIPBLASLT_ROWS.get((n, k), ()) and _rowwise_scaled_mm_supported()


def preshuffle_weight(fp8_weight):
    """``quantize_weight(W)`` with the FP8 copy moved to aiter's preshuffle layout and the FlyDSL launch of its
    shape appended, which ``fp8_prefill_gemm`` then runs instead of the CK kernel; unchanged for a shape without
    a launch in ``PRESHUFFLE_CONFIGS``."""
    wq, ws = fp8_weight
    config = PRESHUFFLE_CONFIGS.get(tuple(wq.shape))
    if config is None:
        return fp8_weight
    from aiter.ops.shuffle import shuffle_weight

    return shuffle_weight(wq, layout=(16, 16)), ws, config


def _preshuffle_gemm():
    global _preshuffle_gemm_a8
    if _preshuffle_gemm_a8 is None:
        from aiter.ops.flydsl.gemm_kernels import flydsl_preshuffle_gemm_a8

        _preshuffle_gemm_a8 = flydsl_preshuffle_gemm_a8
    return _preshuffle_gemm_a8


def fp8_prefill_gemm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    fp8_weight,
    hipblaslt: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(xq * xs[:, None]) @ (wq * ws[:, None]).T`` in BF16: activation scales [M], channel scales [N], both FP32.
    A ``preshuffle_weight`` runs aiter's FlyDSL preshuffle kernel with its launch, into ``out`` (a row block of a
    preallocated output) when given; otherwise, with ``hipblaslt``, hipBLASLt's row-wise FP8 GEMM where
    ``on_hipblaslt``, else aiter's CK a8w8 GEMM, or in its place under ``SGLANG_USE_TLX_FP8_PREFILL_GEMM`` the vendored
    ``tlx.ops.mm_fp8`` (same contract) where ``_tlx_route`` sends the operands."""
    if len(fp8_weight) == 3:
        wq, ws, (tile_m, tile_n, tile_k, async_copy, waves_per_eu, lds_stage) = (
            fp8_weight
        )
        if out is None:
            out = torch.empty(
                (xq.shape[0], wq.shape[0]), device=xq.device, dtype=torch.bfloat16
            )
        _preshuffle_gemm()(
            xq,
            wq,
            xs,
            ws,
            out,
            tile_m,
            tile_n,
            tile_k,
            async_copy,
            waves_per_eu,
            0,
            lds_stage=lds_stage,
        )
        return out
    assert out is None
    wq, ws = fp8_weight
    if hipblaslt and on_hipblaslt(xq.shape[0], *wq.shape):
        return torch._scaled_mm(
            xq, wq.t(), xs.view(-1, 1), ws.view(1, -1), out_dtype=torch.bfloat16
        )
    if (tlx := _tlx_route(xq, wq)) is not None:
        from sglang.kernels.ops.gemm.tlx import mm_fp8

        return mm_fp8(xq, xs, wq, ws, config=tlx[1])
    return _gemm()(
        xq, wq, xs.view(-1, 1), ws.view(-1, 1), bias=None, dtype=torch.bfloat16
    )


def fp8_prefill_gemm_into(
    out: torch.Tensor, xq, xs, fp8_weight, hipblaslt: bool = False
) -> None:
    """``fp8_prefill_gemm`` written into ``out``, a row block of a preallocated output (CK runs without split-K: no
    tuned config for these shapes; ``tlx.ops.mm_fp8`` in its place where ``_tlx_route`` sends the operands)."""
    if len(fp8_weight) == 3:
        fp8_prefill_gemm(xq, xs, fp8_weight, out=out)
        return
    wq, ws = fp8_weight
    if hipblaslt and on_hipblaslt(xq.shape[0], *wq.shape):
        torch._scaled_mm(
            xq,
            wq.t(),
            xs.view(-1, 1),
            ws.view(1, -1),
            out_dtype=torch.bfloat16,
            out=out,
        )
        return
    if (tlx := _tlx_route(xq, wq)) is not None:
        from sglang.kernels.ops.gemm.tlx import mm_fp8

        mm_fp8(xq, xs, wq, ws, out, config=tlx[1])
        return
    from aiter import gemm_a8w8_ck

    gemm_a8w8_ck(xq, wq, xs.view(-1, 1), ws.view(-1, 1), out, None, 0)


@torch.no_grad()
def warm_hipblaslt_widths(fp8_weights) -> None:
    """Run each distinct weight shape of ``fp8_weights`` (``quantize_weight`` pairs; None entries and
    ``preshuffle_weight`` copies, which keep the FlyDSL kernel, skipped) once at
    every row count it takes on hipBLASLt, on zero rows: the first call of a width loads its solution, 0.8-1.2 s
    for some widths on MI355X, which would otherwise stall the first prefill pass that reaches it."""
    weights = {
        tuple(w[0].shape): w for w in fp8_weights if w is not None and len(w) == 2
    }
    for (n, k), weight in weights.items():
        for m in sorted(HIPBLASLT_ROWS.get((n, k), ())):
            if on_hipblaslt(m, n, k):
                xq = torch.zeros((m, k), device=weight[0].device, dtype=F8)
                xs = torch.ones(m, device=xq.device, dtype=torch.float32)
                fp8_prefill_gemm(xq, xs, weight, hipblaslt=True)


def _tlx_route(xq: torch.Tensor, wq: torch.Tensor):
    """``(True, tile or None)`` when ``SGLANG_USE_TLX_FP8_PREFILL_GEMM`` sends these operands to tlx.ops.mm_fp8 (its
    own route from TLX_MIN_ROWS, else a measured _TLX_SMALL_M tile), else None (CK)."""
    if not _USE_TLX:
        return None
    from sglang.kernels.ops.gemm.tlx import mm_fp8_supported

    if not mm_fp8_supported(xq, wq):
        return None
    m = xq.shape[0]
    table = _TLX_SMALL_M.get(tuple(wq.shape))
    if table is None or m > table[-1][0]:
        return (True, None) if m >= TLX_MIN_ROWS else None
    tile = next(t for last, t in table if m <= last)
    if tile is None:
        return True, None
    from sglang.kernels.ops.gemm.tlx_mm_fp8 import Config

    return True, Config(*tile, 1)
