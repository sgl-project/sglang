"""gfx950 DeepSeek-V4 attention output projection (``wo_a`` grouped BMM, ``wo_b`` GEMM) on
aiter's FlyDSL mxfp8 kernels.

- ``shuffle_wo_a_(weight)``: rewrites a row-major fp8 ``wo_a`` weight [G * R, D] in place to
  aiter's ``shuffle_weight(., (16, 16))`` layout, 1024 rows at a time (4 MiB scratch for
  D 4096). Every 16-row slice of the result is the shuffle of the same 16 input rows, so a
  group slice of the weight (decode attention TP) stays a valid shuffled weight.
- ``wo_a_bmm_preshuffled``: [T, G, D] fp8 x [G, R, D] (shuffled) fp8 -> bf16 [T, G, R] with
  e8m0 1x128 / 128x128 block scales, aiter ``run_bmm_a8w8_mxfp8_gfx950`` with a per-(G, M)
  tile. The output matches aiter's ``batched_gemm_a8w8_mxscale`` on the row-major weight up
  to fp32 summation order (split-K tiles). There is no stock fallback for a shuffled
  weight, so every row resolves to a FlyDSL tile; a split-K tile on a stream that has not
  run eagerly yet falls back to ``WO_A_CAPTURE_SAFE`` inside a graph capture.
- ``wo_b_gemm``: bf16 [M, K] x fp8 [7168, K] (bpreshuffled) for K 2048 (decode attention TP
  slice) and 16384, by M bucket: per-1x128 ue8m0 activation quant (aiter ``per_group_quant_hip``)
  then the FlyDSL mxfp8 BMM (B = 1) or the FlyDSL 8-wave 256x256 GEMM, against an e8m0 copy
  of the (power-of-two) fp32 weight scale. Returns None outside the table, for scales that
  are not powers of two, and for a not-yet-compiled kernel inside a graph capture. The
  ue8m0 activation scale rounds up to a power of two where the stock fp32 per-128 quant
  does not, so the result is not bit-equal to the stock GEMM; test_dsv4_attn_proj_gfx950.py
  bounds the o_proj output against it.

gfx950 only; G / K / M outside the tables keep the caller's stock path.
"""

from __future__ import annotations

import bisect
from typing import Dict, Optional, Tuple

import torch

_BMM = "flydsl_bmm_mxfp8_mfma_"
_INF = 1 << 30

# wo_a tiles: G -> [(max M, kernelName)], measured with the in-place shuffled weight.
WO_A_TILES: Dict[int, Tuple[Tuple[int, str], ...]] = {
    16: (
        (16, _BMM + "t16x64x128_w1x2_nb4_sk1_xcd"),
        (32, _BMM + "t32x64x128_w1x2_nb4_sk1_xcd"),
        (48, _BMM + "t48x64x128_w1x2_nb6_sk1_xcd"),
        (64, _BMM + "t64x64x128_w2x2_nb6_sk1_xcd"),
        (96, _BMM + "t96x64x128_w2x2_nb6_sk1_xcd"),
        (128, _BMM + "t128x64x128_w2x2_nb4_sk1_nt_xcd"),
        (192, _BMM + "t96x128x128_w2x2_nb4_sk1_xcd"),
        (256, _BMM + "t128x128x128_w4x2_nb4_sk1_xcd"),
        (384, _BMM + "t192x128x128_w4x2_nb3_sk1_xcd"),
        (512, _BMM + "t256x128x128_w4x2_nb3_sk1_xcd"),
        (576, _BMM + "t192x128x128_w4x2_nb3_sk1_xcd"),
        (1700, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
        (2047, _BMM + "t256x128x128_w4x2_nb3_sk1_xcd"),
        (2304, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
        (3400, _BMM + "t256x256x128_w2x4_nb2_sk1_xcd"),
        (_INF, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
    ),
    2: (
        (16, _BMM + "t16x32x512_w1x2_nb3_sk1_nt"),
        (32, _BMM + "t32x32x256_w2x2_nb5_sk4_nt"),
        (64, _BMM + "t32x32x512_w2x2_nb3_sk2_xcd"),
        (_INF, _BMM + "t64x32x128_w4x1_nb5_sk1"),
    ),
}
# A split-K-free tile per G for a capture on a stream whose split counters do not exist yet.
WO_A_CAPTURE_SAFE = {16: WO_A_TILES[16][0][1], 2: WO_A_TILES[2][-1][1]}

_8W = "flydsl_mxfp8_8w_256x256x128_F8_F8_B16_"
# wo_b tiles: K -> [(max M, kernelName or None = stock)], N 7168.
WO_B_TILES: Dict[int, Tuple[Tuple[int, Optional[str]], ...]] = {
    2048: (
        (16, _BMM + "t16x32x128_w1x2_nb9_sk1_sps"),
        (32, _BMM + "t32x32x256_w2x2_nb4_sk1"),
        (64, _BMM + "t64x32x512_w4x1_nb3_sk1_nt"),
        (128, _BMM + "t64x64x128_w2x2_nb5_sk1_xcd"),
        (192, _BMM + "t96x64x128_w2x2_nb4_sk1_xcd"),
        (256, _BMM + "t128x64x128_w4x2_nb5_sk1"),
        (512, _BMM + "t128x128x128_w4x2_nb4_sk1"),
        (_INF, None),
    ),
    16384: (
        (16, _BMM + "t16x32x256_w1x2_nb6_sk1_nt_xcd_sps"),
        (32, _BMM + "t32x64x128_w2x2_nb4_sk2_nt"),
        (64, _BMM + "t64x64x128_w2x2_nb6_sk2_nt"),
        (128, None),  # aiter asm split-K row of the tuned table
        (160, _BMM + "t160x64x128_w2x2_nb4_sk2"),
        (256, _BMM + "t128x128x128_w4x2_nb4_sk2"),
        (320, _BMM + "t160x128x128_w2x2_nb4_sk2"),
        (384, _BMM + "t192x128x128_w4x2_nb3_sk2"),
        (480, _BMM + "t128x128x128_w4x2_nb4_sk1_xcd"),
        (512, _BMM + "t128x128x128_w4x1_nb4_sk1_xcd"),
        (768, _BMM + "t192x128x128_w1x4_nb4_sk1_bd1_xcd"),
        (1024, _BMM + "t256x128x128_w2x4_nb3_sk1_bd1"),
        (1700, None),
        (2047, _BMM + "t256x256x128_w1x4_nb2_sk1_bd1_xcd"),
        (5120, _8W + "2x4"),
        (12288, _8W + "2x0"),
        (_INF, _8W + "2x4"),
    ),
}
WO_B_N = 7168

_e8m0_scales: Dict[tuple, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
_ready: set = set()  # (device, kernelName) compiled eagerly
_split_ready: set = set()  # (device, stream) whose FlyDSL split-K counters exist


def _quant_e8m0_1x128(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, K] -> fp8 [M, K] and ue8m0 scales: an [M, K/128] tensor whose bytes are
    laid out [K/128, M] (aiter transpose_scale), as the FlyDSL kernels read them."""
    import aiter
    from aiter.ops.quant import per_group_quant_hip

    return per_group_quant_hip(
        x,
        quant_dtype=aiter.dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=torch.float8_e8m0fnu,
    )


def _scale_to_e8m0(scale: torch.Tensor) -> Optional[torch.Tensor]:
    """fp32 positive normal power-of-two scales -> e8m0 bytes, else None (not lossless)."""
    s = scale.detach().float().contiguous()
    bits = s.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    ok = (s > 0) & ((bits & 0x7FFFFF) == 0) & (exp > 0) & (exp < 0xFF)
    if not bool(ok.all()):
        return None
    return exp.to(torch.uint8).view(torch.float8_e8m0fnu).contiguous()


def _row(rows, m: int):
    i = bisect.bisect_left([r[0] for r in rows], m)
    return rows[i][1] if i < len(rows) else None


def _splits(name: str) -> int:
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name

    return parse_bmm_kernel_name(name)["splits"]


def _stream_key(device: torch.device) -> tuple:
    return (device.index, torch.cuda.current_stream(device).cuda_stream)


def _usable(device: torch.device, name: str) -> bool:
    """A kernel may be launched inside a capture only once it compiled eagerly (and, for a
    split-K tile, once this stream owns its counters)."""
    if not torch.cuda.is_current_stream_capturing():
        return True
    if (device.index, name) not in _ready:
        return False
    return (
        name.startswith(_8W)
        or _splits(name) == 1
        or _stream_key(device) in _split_ready
    )


def _mark_ran(device: torch.device, name: str) -> None:
    if not torch.cuda.is_current_stream_capturing():
        _ready.add((device.index, name))
        if not name.startswith(_8W) and _splits(name) > 1:
            _split_ready.add(_stream_key(device))


def shuffle_wo_a_(weight: torch.Tensor, chunk_rows: int = 1024) -> None:
    """In place: row-major fp8 [rows, D] -> aiter (16, 16) shuffled layout."""
    rows, d = weight.shape
    assert rows % 16 == 0 and d % 32 == 0 and weight.is_contiguous()
    flat = weight.view(torch.uint8)
    for r0 in range(0, rows, chunk_rows):
        part = flat[r0 : r0 + chunk_rows]
        n = part.shape[0]
        part.copy_(
            part.view(n // 16, 16, d // 32, 2, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
            .view(n, d)
        )


def wo_a_tile(num_groups: int, m: int, device: torch.device) -> str:
    name = _row(WO_A_TILES[num_groups], m)
    if not _usable(device, name):
        name = WO_A_CAPTURE_SAFE[num_groups]
    return name


def wo_a_bmm_preshuffled(
    o_fp8: torch.Tensor,
    o_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """o_fp8 [T, G, D] fp8, o_scale [T, G, D/128] e8m0, weight [G, R, D] shuffled fp8,
    weight_scale [G, R/128, D/128] e8m0 -> bf16 [T, G, R]."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    t = o_fp8.shape[0]
    g, r, _ = weight.shape
    out = torch.empty((t, g, r), dtype=torch.bfloat16, device=o_fp8.device)
    name = wo_a_tile(g, t, o_fp8.device)
    run_bmm_a8w8_mxfp8_gfx950(
        o_fp8,
        weight,
        o_scale.view(torch.float8_e8m0fnu),
        weight_scale.view(torch.float8_e8m0fnu),
        out,
        kernel_name=name,
    )
    _mark_ran(o_fp8.device, name)
    return out


def e8m0_weight_scale(scale: torch.Tensor) -> Optional[torch.Tensor]:
    """Cached e8m0 copy of an fp32 power-of-two 128x128 block scale; None if not lossless or
    not built yet inside a capture. The entry keeps the source alive so its address is not
    reused while cached."""
    key = (scale.data_ptr(), tuple(scale.shape))
    hit = _e8m0_scales.get(key)
    if hit is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        hit = (scale, _scale_to_e8m0(scale))
        _e8m0_scales[key] = hit
    return hit[1]


def wo_b_tile(k: int, m: int) -> Optional[str]:
    rows = WO_B_TILES.get(k)
    return None if rows is None or m < 1 else _row(rows, m)


def _run_wo_b(xq, xs, weight, ws, out, name):
    m, k = xq.shape
    n = weight.shape[0]
    if name.startswith(_8W):
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import run_gemm_a8w8_mxfp8_8wave

        run_gemm_a8w8_mxfp8_8wave(
            xq, weight, xs, ws, out, kernel_name=name, w_scale_block="128x128"
        )
        return
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    run_bmm_a8w8_mxfp8_gfx950(
        xq.view(m, 1, k),
        weight.view(1, n, k),
        xs.view(m, 1, k // 128),
        ws.view(1, n // 128, k // 128),
        out.view(m, 1, n),
        kernel_name=name,
        x_scale_transposed=True,
    )


def wo_b_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> Optional[torch.Tensor]:
    """bf16 [M, K] x bpreshuffled fp8 [7168, K] (fp32 block scale) -> bf16 [M, 7168] or None."""
    m, k = x.shape
    n = weight.shape[0]
    if not (
        x.dtype == torch.bfloat16
        and n == WO_B_N
        and weight.shape[1] == k
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight_scale.dtype == torch.float32
        and tuple(weight_scale.shape) == (n // 128, k // 128)
    ):
        return None
    name = wo_b_tile(k, m)
    if name is None or not _usable(x.device, name):
        return None
    ws = e8m0_weight_scale(weight_scale)
    if ws is None:
        return None
    xq, xs = _quant_e8m0_1x128(x.contiguous())
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _run_wo_b(xq, xs, weight, ws, out, name)
    _mark_ran(x.device, name)
    return out


def warmup_o_proj(
    device: torch.device, wo_a_groups: Tuple[int, ...], wo_b_ks: Tuple[int, ...]
) -> int:
    """Compile every tile of the given wo_a groups / wo_b K on small dummy operands (and the
    split-K counters of the current stream), outside any graph capture."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    n = 0
    for g in wo_a_groups:
        w = torch.zeros((g, 1024, 4096), dtype=torch.float8_e4m3fn, device=device)
        wsc = torch.full((g, 8, 32), 127, dtype=torch.uint8, device=device)
        for _, name in WO_A_TILES[g]:
            for m in (1, 2):
                x = torch.zeros((m, g, 4096), dtype=torch.float8_e4m3fn, device=device)
                xs = torch.full((m, g, 32), 127, dtype=torch.uint8, device=device)
                out = torch.empty((m, g, 1024), dtype=torch.bfloat16, device=device)
                run_bmm_a8w8_mxfp8_gfx950(
                    x,
                    w,
                    xs.view(torch.float8_e8m0fnu),
                    wsc.view(torch.float8_e8m0fnu),
                    out,
                    kernel_name=name,
                )
                _mark_ran(device, name)
                n += 1
    for k in wo_b_ks:
        w = torch.zeros((WO_B_N, k), dtype=torch.float8_e4m3fn, device=device)
        ws = torch.full(
            (WO_B_N // 128, k // 128), 127, dtype=torch.uint8, device=device
        )
        ws = ws.view(torch.float8_e8m0fnu)
        for _, name in WO_B_TILES[k]:
            if name is None:
                continue
            for m in (1, 2) if not name.startswith(_8W) else (2,):
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                xq, xs = _quant_e8m0_1x128(x)
                out = torch.empty((m, WO_B_N), dtype=torch.bfloat16, device=device)
                _run_wo_b(xq, xs, w, ws, out, name)
                _mark_ran(device, name)
                n += 1
    return n
