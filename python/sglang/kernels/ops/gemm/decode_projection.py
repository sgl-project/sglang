"""Bit-exact Hopper decode projections and router products for MuseSpark (256 rows and fewer)."""

import functools
import logging
from typing import Dict, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

ROUTER_MAX_ROWS = 256
logger = logging.getLogger(__name__)
_failed = set()


def _or_none(run):
    @functools.wraps(run)
    def guarded(*args):
        try:
            return run(*args)
        except RuntimeError:
            if run.__name__ not in _failed:
                _failed.add(run.__name__)
                logger.warning(
                    "%s failed on the host side; using the caller's own path",
                    run.__name__,
                    exc_info=True,
                )
            return None

    return guarded


_CUBLAS_SPLIT_SMS = 132
_CUBLAS_SPLIT: Dict[Tuple[int, int], Tuple[Tuple[int, int], ...]] = {
    (8192, 256): (
        (32, 1408),
        (40, 1664),
        (64, 1408),
        (71, 1664),
        (72, 1408),
        (80, 1664),
        (104, 1408),
        (111, 1664),
        (112, 1408),
        (120, 1664),
        (128, 1408),
        (143, 2048),
        (160, 1664),
        (192, 2048),
        (200, 1664),
        (208, 2048),
        (223, 1408),
        (224, 2048),
        (240, 1664),
        (256, 2048),
    )
}


def _by_rows(split: Tuple[Tuple[int, int], ...]) -> Tuple[int, ...]:
    lengths = [0]
    for last_row, length in split:
        lengths += [length] * (last_row + 1 - len(lengths))
    return tuple(lengths[: ROUTER_MAX_ROWS + 1])


_SEGMENT_LENGTH = {shape: _by_rows(split) for shape, split in _CUBLAS_SPLIT.items()}


@cache_once
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache_once
def _split_known(device: int) -> bool:
    return (
        torch.cuda.get_device_capability(device) == (9, 0)
        and _sm_count(device) == _CUBLAS_SPLIT_SMS
    )


decode_projection_supported = _split_known
_validated: Dict[int, frozenset] = {}


def _valid(kind: str, x, weight_shape) -> bool:
    return (
        x.dim() == 2
        and x.is_cuda
        and (kind, weight_shape[0], weight_shape[1], x.shape[0])
        in _validated.get(x.device.index, ())
    )


@cache_once
def _kernel(name: str):
    return getattr(_decode_bundle8(), name)


# Compute one tile of the qualified router projection.
@triton.jit
def _router_partials(
    X,
    H,
    L,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SEG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PDL: tl.constexpr,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    s = tl.program_id(2)
    r = pm * BM + tl.arange(0, BM)
    c = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    ah = tl.full((BM, BN), 0, tl.float32)
    al = tl.full((BM, BN), 0, tl.float32)
    for it in range(tl.cdiv(SEG, BK)):
        k = s * SEG + it * BK + kk
        mask = (k < K) & (it * BK + kk < SEG)
        a = tl.load(
            X + r[:, None] * K + k[None, :], (r[:, None] < M) & mask[None, :], 0
        )
        h = tl.load(H + k[:, None] * N + c[None, :], mask[:, None], 0)
        l = tl.load(L + k[:, None] * N + c[None, :], mask[:, None], 0)
        ah = tl.dot(a, h, ah)
        al = tl.dot(a, l, al)
    idx = r[:, None] * N + c[None, :]
    tl.store(P + (s * 2) * M * N + idx, ah, r[:, None] < M)
    tl.store(P + (s * 2 + 1) * M * N + idx, al, r[:, None] < M)


# Compute one tile of the qualified router projection.
@triton.jit
def _router_reduce(
    P,
    Y,
    M,
    N: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr = 512,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < M * N
    h = tl.load(P + i, mask, 0)
    l = tl.load(P + M * N + i, mask, 0)
    for s in range(1, S):
        h = h + tl.load(P + s * 2 * M * N + i, mask, 0)
        l = l + tl.load(P + (s * 2 + 1) * M * N + i, mask, 0)
    tl.store(Y + i, h + l, mask)


def _router_split2_triton(x, h, l, seg, cfg):
    m, k = x.shape
    n = h.shape[1]
    s = triton.cdiv(k, seg)
    bm, bn, bk, st, nw = cfg
    p = torch.empty((s * 2, m, n), device=x.device, dtype=torch.float32)
    y = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _router_partials[triton.cdiv(m, bm), triton.cdiv(n, bn), s](
        x,
        h,
        l,
        p,
        m,
        n,
        k,
        seg,
        bm,
        bn,
        bk,
        m <= 96,
        num_stages=st,
        num_warps=nw,
        launch_pdl=m <= 96,
    )
    _router_reduce[(triton.cdiv(m * n, 512),)](
        p, y, m, n, s, PDL=m <= 96, launch_pdl=m <= 96
    )
    return y


@_or_none
def decode_router_split2(hidden_states, hi, lo):
    if not _valid("split2", hidden_states, (256, 8192)):
        return None
    return _router_split2(hidden_states, hi, lo)


def _router_split2(hidden_states, hi, lo):
    if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
        return None
    m = hidden_states.shape[0]
    if not 8 < m <= 256:
        return None
    if (
        hidden_states.shape[1] != 8192
        or hi.shape != (8192, 256)
        or lo.shape != hi.shape
        or not hidden_states.is_cuda
        or hi.device != hidden_states.device
        or lo.device != hidden_states.device
        or hidden_states.stride() != (8192, 1)
        or hi.stride() != (256, 1)
        or lo.stride() != (256, 1)
        or hidden_states.data_ptr() % 16
        or hi.data_ptr() % 16
        or lo.data_ptr() % 16
        or hidden_states.requires_grad
        or torch.compiler.is_compiling()
        or is_batch_invariant_mode_enabled()
        or not _split_known(hidden_states.device.index)
    ):
        return None
    span = _SEGMENT_LENGTH[8192, 256][m]
    segments = triton.cdiv(8192, span)
    available_sms = _sm_count(hidden_states.device.index) - 3 * (4096 // 128)
    row_tiles = max(1, available_sms // (4 * segments))
    bm = triton.cdiv(triton.cdiv(m, row_tiles), 16) * 16
    if bm <= 32:
        return _router_split2_triton(hidden_states, hi, lo, span, (32, 64, 128, 5, 4))
    return _router_tma4(hidden_states, hi, lo, span, (bm, 4))


def _dense_product(x, w, bias, output_slice=None):
    if (
        bias is not None
        or x.dim() != 2
        or w.dim() != 2
        or not 0 < x.shape[0] <= 256
        or x.shape[1] != w.shape[1]
        or w.shape[0] < 1024
        or w.shape[0] % 128
        or w.shape[1] not in (1024, 4096, 8192)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != w.device
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.data_ptr() % 16
        or w.data_ptr() % 16
        or x.requires_grad
        or w.requires_grad
        or torch.compiler.is_compiling()
        or is_batch_invariant_mode_enabled()
        or not _split_known(x.device.index)
    ):
        return None
    columns = w.shape[0] if output_slice is None else w.shape[0] // output_slice[1]
    out = torch.empty((x.shape[0], columns), dtype=x.dtype, device=x.device)
    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=x.device)
    run = _kernel("lt") if output_slice is None else _output_slice_module().lt
    extra = () if output_slice is None else (*output_slice, _POOLER_SLICE_SM_BUDGET)
    if run(
        x,
        w,
        out,
        workspace,
        torch.cuda.current_blas_handle(),
        _DENSE_TILES[(x.shape[0] + 15) // 16 - 1],
        5,
        3,
        *extra,
    ):
        return out
    return None


# cuBLASLt tile id per 16 rows (16, 32, ... 256) for the calls _dense_product takes.
_DENSE_TILES = (
    393,
    394,
    395,
    16,
    396,
    397,
    398,
    18,
    399,
    400,
    401,
    33,
    402,
    403,
    404,
    20,
)
_POOLER_SLICE_SM_BUDGET = 96
_POOLER_SPANS = (
    (8, 2752),
    (15, 4096),
    (16, 2752),
    (23, 4096),
    (24, 2752),
    (31, 4096),
    (32, 2752),
    (39, 4096),
    (40, 2752),
    (47, 4096),
    (48, 2752),
    (72, 4096),
)


def _dense(x, w, bias, output_slice=None):
    if (
        bias is not None
        or x.dim() != 2
        or w.dim() != 2
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_cuda
        or w.device != x.device
        or not 1 < x.shape[0] <= 64
        or x.shape[1] != w.shape[1]
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.data_ptr() % 16
        or w.data_ptr() % 16
        or x.requires_grad
        or w.requires_grad
        or torch.compiler.is_compiling()
        or is_batch_invariant_mode_enabled()
        or not _split_known(x.device.index)
    ):
        return None
    m, k = x.shape
    n = w.shape[0]
    if m <= 8:
        if k == 8192 and n in (2304, 4096):
            span = 1664 if n == 2304 else 2752
            tile = 8, 64, 8
        elif (n, k) == (8192, 1024):
            span = 1024
            tile = 8, 64, 8
        elif (n, k) == (1024, 4096):
            span = 1408
            tile = 8, 64, 8
        else:
            return None
    elif k == 8192 and n == 2304:
        span = 2752
        mt = triton.cdiv(m, 16) * 16
        tile = mt, 64, 10 if mt <= 32 else 8
    elif k == 8192 and n == 4096:
        span = next(v for last, v in _POOLER_SPANS if m <= last)
        mt = max(32, triton.cdiv(m, 16) * 16)
        wide_blocks = triton.cdiv(n, 128) * triton.cdiv(k, span)
        if wide_blocks <= 66:
            tile = mt, 128, 8
        elif mt <= 32 or mt < triton.next_power_of_2(m):
            tile = mt, 64, 6
        else:
            return None
    elif n == 8192 and k in (1024, 4096) and m <= 32:
        span = k
        mt = triton.cdiv(m, 16) * 16
        stages = min(12, 100 * 1024 // (2 * (mt + 64) * 64)) if k <= n // 8 else 12
        tile = mt, 64, stages
    else:
        return None
    if triton.cdiv(k, span) > 8:
        return None
    if output_slice is not None:
        rank, world = output_slice
        local_n = n // world
        out = torch.empty((m, local_n), device=x.device, dtype=x.dtype)
        module = _output_slice_module()
        run = module.tile
        if (n, k) == (4096, 8192):
            columns = triton.cdiv(local_n, 64)
            segments = triton.cdiv(k, span)
            row_tiles = max(1, _POOLER_SLICE_SM_BUDGET // (columns * segments))
            tile_rows = triton.cdiv(triton.cdiv(m, row_tiles), 8) * 8
            if tile_rows == 16:
                run = module.tile16
            elif tile_rows != 8:
                return None
        run(x, w[rank * local_n : (rank + 1) * local_n], out, span)
        return out
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    blocks = triton.cdiv(k, span) * triton.cdiv(n, 64)
    sms = _sm_count(x.device.index)
    if m <= 8 and blocks <= sms // 2 and (64 + 8) * span * 2 + 8 <= 227 * 1024:
        _kernel("whole")(x, w, out, span, 64, 0)
    elif m <= 8 and 2 * n < k:
        _kernel("fine")(x, w, out, span)
    elif m <= 8 and span >= 2048:
        _kernel("resident_input")(x, w, out, span)
    elif m <= 8:
        _kernel("thin_full")(x, w, out, span)
    else:
        _kernel("tile_%d_%d_%d" % tile)(x, w, out, span)
    return out


# Compute one tile of the qualified router projection.
@triton.jit
def _tf_group_part(
    X, W, P, M, S: tl.constexpr, BM: tl.constexpr, G: tl.constexpr, PDL: tl.constexpr
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    rn = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = tl.arange(0, 16)
    for g in range(G):
        s = tl.program_id(1) * G + g
        acc = tl.full((BM, 16), 0, tl.float32)
        for b in range(S // 32):
            kk = s * S + b * 32 + tl.arange(0, 32)
            w = tl.load(W + rn[:, None] * 8192 + kk[None, :], rn[:, None] < 256, 0)
            a = tl.load(X + rm[None, :] * 8192 + kk[:, None], rm[None, :] < M, 0)
            w = tl.inline_asm_elementwise(
                "cvt.rn.tf32.f32 $0, $1;",
                constraints="=f,f",
                args=[w],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            a = tl.inline_asm_elementwise(
                "cvt.rn.tf32.f32 $0, $1;",
                constraints="=f,f",
                args=[a],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            acc = tl.dot(w, a, acc, input_precision="tf32")
        tl.store(
            P + s * M * 256 + rm[None, :] * 256 + rn[:, None],
            acc,
            (rm[None, :] < M) & (rn[:, None] < 256),
        )


# Compute one tile of the qualified router projection.
@triton.jit
def _tf_group_reduce(
    P, Y, M, NS: tl.constexpr, PDL: tl.constexpr, B: tl.constexpr = 256
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(P + i, i < M * 256, 0)
    for s in tl.static_range(1, NS):
        a = a + tl.load(P + s * M * 256 + i, i < M * 256, 0)
    tl.store(Y + i, a, i < M * 256)


def _router_tf(x, w):
    if (
        x.dim() != 2
        or w.dim() != 2
        or not 1 < x.shape[0] <= 8
        or x.shape[1] != 8192
        or w.shape != (256, 8192)
        or x.dtype != torch.float32
        or w.dtype != torch.float32
        or not x.is_cuda
        or x.device != w.device
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.data_ptr() % 16
        or w.data_ptr() % 16
        or x.requires_grad
        or w.requires_grad
        or torch.get_float32_matmul_precision() != "high"
        or torch.compiler.is_compiling()
        or is_batch_invariant_mode_enabled()
        or not _split_known(x.device.index)
    ):
        return None
    m = x.shape[0]
    seglen = 256 if m <= 3 else 128
    ns = 8192 // seglen
    partial = torch.empty((ns, m, 256), device=x.device, dtype=torch.float32)
    out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
    bm = max(
        32, triton.next_power_of_2(triton.cdiv(256 * ns, _sm_count(x.device.index)))
    )
    _tf_group_part[triton.cdiv(256, bm), ns](
        x,
        w,
        partial,
        m,
        seglen,
        bm,
        1,
        True,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    _tf_group_reduce[(triton.cdiv(m * 256, 128),)](
        partial, out, m, ns, True, 128, enable_fp_fusion=False, launch_pdl=True
    )
    return out


def _router_tma4(x, h, l, span, cfg):
    m = x.shape[0]
    bm, st = cfg
    s = triton.cdiv(8192, span)
    y = torch.empty((m, 256), device=x.device, dtype=torch.float32)
    if bm <= 128 and s <= 8 and s & 1 == 0:
        _kernel(f"cluster_{bm}")(x, h, l, y, span)
        return y
    pp = torch.empty((s * 2, m, 256), device=x.device, dtype=torch.float32)
    _kernel(f"tile_{bm}")(x, h, l, pp, span)
    _router_reduce[(triton.cdiv(m * 256, 512),)](
        pp, y, m, 256, s, PDL=True, launch_pdl=True
    )
    return y


@cache_once
def _decode_bundle8():
    wrappers = [
        ("lt", "dense_lt"),
        ("thin_full", "DenseDeep8<8,256,4,1,false>::run"),
        ("whole", "whole_dense"),
        ("fine", "SmallStream<64,8,128,6,0>::run"),
        ("resident_input", "DenseResidentInput<8,64,64,6,1,true>::run"),
    ]
    tiles = (
        (16, 64, 12),
        (32, 64, 12),
        (16, 64, 10),
        (32, 64, 10),
        (48, 64, 8),
        (64, 64, 8),
        (48, 64, 6),
        (48, 128, 8),
        (32, 64, 6),
        (32, 64, 8),
        (32, 128, 8),
        (64, 128, 8),
    )
    for mt, nt, stages in tiles:
        pending = 1 if nt == 64 and stages in (8, 10) or (nt == 128 and mt < 64) else 2
        wrappers.append(
            (
                f"tile_{mt}_{nt}_{stages}",
                f"DenseTma<{mt},{nt},64,{stages},{pending}>::run",
            )
        )
    for bm in range(32, 257, 16):
        wrappers.append((f"tile_{bm}", f"RouterTma4<{bm},4>::run"))
    for bm in range(32, 129, 16):
        wrappers.append((f"cluster_{bm}", f"RouterTma4<{bm},4,true>::run"))
    return load_jit(
        "decode_projection_bundle",
        cuda_files=["gemm/decode_projection.cuh"],
        cuda_wrappers=wrappers,
        extra_dependencies=["cutlass"],
        extra_ldflags=["-lcuda", "-lcublasLt"],
    )


DENSE_SHAPES = frozenset(
    ((2304, 8192), (8192, 1024), (4096, 8192), (8192, 4096), (1024, 4096))
)
MAX_ROWS = ROUTER_MAX_ROWS


@_or_none
def decode_dense(x, weight, bias):
    if (
        bias is not None
        or weight.shape not in DENSE_SHAPES
        or not _valid("dense", x, weight.shape)
    ):
        return None
    return _dense_any(x, weight, None)


def _dense_any(x, w, bias, output_slice=None):
    result = _dense(x, w, bias, output_slice)
    return _dense_product(x, w, bias, output_slice) if result is None else result


def _boundary_probe(
    num_outputs: int, hidden: int, first: int, device: int
) -> torch.Tensor:
    positions = torch.arange(16, hidden - 16, 16, device=device)
    columns = torch.arange(num_outputs, device=device)
    tested = positions[(first + columns) % len(positions)]
    weight = torch.zeros((num_outputs, hidden), dtype=torch.float32, device=device)
    # +2^30, -2^30, 1 around position p: with inputs of 1 the output is 0 if a partial sum starts at p, else 1.
    weight[columns, tested - 16] = 2.0**30
    weight[columns, tested] = -(2.0**30)
    weight[columns, tested + 16] = 1.0
    return weight


def _wide_range_probe(shape, generator: torch.Generator) -> torch.Tensor:
    exponents = torch.randint(
        -8, 9, shape, generator=generator, device=generator.device
    )
    values = torch.randn(
        shape, generator=generator, dtype=torch.float32, device=generator.device
    )
    return values * torch.exp2(exponents.float())


def _bits_differ(ours: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if ours.shape != reference.shape or ours.dtype != reference.dtype:
        return torch.ones((), dtype=torch.bool, device=reference.device)
    as_int = torch.int16 if reference.dtype == torch.bfloat16 else torch.int32
    return (ours.contiguous().view(as_int) != reference.contiguous().view(as_int)).any()


def _validate(device: int, reference_gemm) -> frozenset:
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(0)
    entries, differ, raised = [], [], 0

    def record(kind, shape, rows, run, cases):
        nonlocal raised
        try:
            results = [(run(*args), reference) for args, reference in cases]
        except RuntimeError:
            raised += 1
            return
        if all(ours is not None for ours, _ in results):
            entries.append((kind, shape[0], shape[1], rows))
            differ.append(
                torch.stack(
                    [_bits_differ(ours, reference) for ours, reference in results]
                ).any()
            )

    for shape in sorted(DENSE_SHAPES):
        num_outputs, hidden = shape
        probes = (
            (
                torch.ones((MAX_ROWS, hidden), dtype=torch.bfloat16, device=device),
                _boundary_probe(num_outputs, hidden, 0, device).to(torch.bfloat16),
            ),
            (
                _wide_range_probe((MAX_ROWS, hidden), generator).to(torch.bfloat16),
                _wide_range_probe(shape, generator).to(torch.bfloat16),
            ),
        )
        local = num_outputs // 8
        for rows in range(1, MAX_ROWS + 1):
            rank = rows % 8
            full = [
                ((x[:rows], weight, None), reference_gemm(x[:rows], weight, None))
                for x, weight in probes
            ]
            record("dense", shape, rows, _dense_any, full)
            if rows > 1 and shape in ((4096, 8192), (8192, 4096)):
                part = [
                    (
                        (*args, (rank, 8)),
                        reference[:, rank * local : (rank + 1) * local],
                    )
                    for args, reference in full
                ]
                record("slice", shape, rows, _dense_any, part)
    ones = torch.ones((ROUTER_MAX_ROWS, 8192), dtype=torch.float32, device=device)
    router_probes = [
        (ones, _boundary_probe(256, 8192, first, device)) for first in (0, 255)
    ]
    router_probes.append(
        (
            _wide_range_probe((ROUTER_MAX_ROWS, 8192), generator),
            _wide_range_probe((256, 8192), generator),
        )
    )
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for rows in range(2, 9):
            record(
                "tf32",
                (256, 8192),
                rows,
                _router_tf,
                [
                    ((x[:rows], weight), torch.nn.functional.linear(x[:rows], weight))
                    for x, weight in router_probes
                ],
            )
    finally:
        torch.set_float32_matmul_precision(precision)
    for rows in range(9, ROUTER_MAX_ROWS + 1):
        cases = []
        for x, weight in router_probes:
            hi = weight.to(torch.bfloat16)
            lo = (weight - hi.to(torch.float32)).to(torch.bfloat16)
            x, hi, lo = (
                x[:rows].to(torch.bfloat16),
                hi.t().contiguous(),
                lo.t().contiguous(),
            )
            cases.append(
                (
                    (x, hi, lo),
                    torch.mm(x, hi, out_dtype=torch.float32)
                    + torch.mm(x, lo, out_dtype=torch.float32),
                )
            )
        record("split2", (256, 8192), rows, _router_split2, cases)
    failed = torch.stack(differ).tolist() if differ else []
    if any(failed) or raised:
        logger.warning(
            "Decode projection kernels: %d of %d entries are OFF on cuda:%d: their output bits differ from the existing"
            " path on the validation probes; %d more are OFF because their kernel raised.",
            sum(failed),
            len(entries) + raised,
            device,
            raised,
        )
    return frozenset(entry for entry, bad in zip(entries, failed) if not bad)


@torch.no_grad()
def prebuild_decode_projection(reference_gemm=None) -> bool:
    if not torch.cuda.is_available():
        return False
    device = torch.cuda.current_device()
    if device in _validated:
        return True
    if not _split_known(device):
        return False
    _decode_bundle8()
    _output_slice_module()
    if reference_gemm is None:
        from sglang.srt.layers.quantization.unquant import (
            bf16_gemm_dispatch as reference_gemm,
        )
    _validated[device] = _validate(device, reference_gemm)
    torch.cuda.synchronize(device)
    return True


@_or_none
def decode_router(hidden_states, weight):
    if not _valid("tf32", hidden_states, weight.shape):
        return None
    return _router_tf(hidden_states, weight)


@cache_once
def _output_slice_module():
    return load_jit(
        "decode_projection_output_slice",
        cuda_files=["gemm/decode_projection_slice.cuh"],
        cuda_wrappers=[
            ("tile", "DenseTma<8,64,64,8,1>::run"),
            ("tile16", "DenseTma<16,64,64,8,1>::run"),
            ("lt", "dense_lt_slice"),
        ],
        extra_dependencies=["cutlass"],
        extra_ldflags=["-lcuda", "-lcublasLt"],
    )


@_or_none
def decode_dense_slice(x, weight, rank, world):
    if (
        world != 8
        or not 0 <= rank < world
        or x.dim() != 2
        or tuple(weight.shape) not in ((4096, 8192), (8192, 4096))
        or not _valid("slice", x, weight.shape)
    ):
        return None
    return _dense_any(x, weight, None, (rank, world))
