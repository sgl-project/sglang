# SPDX-License-Identifier: MIT
"""gfx942 DeepSeek-V3/R1 MoE layer output (TP8 shard, FP8 128x128 block-scaled weights)."""

import csv
import ctypes
import functools
import os

import torch

_D = os.path.dirname(os.path.abspath(__file__))
H, I, E, TOPK, ER1 = 7168, 256, 257, 9, 257
_S64 = "fmoe_dsr1_s64.co"


@functools.cache
def _hip():
    libs = sorted(
        {ln.split()[-1] for ln in open("/proc/self/maps") if "libamdhip64" in ln}
    )
    h = ctypes.CDLL(([q for q in libs if "site-packages" in q] or libs)[0])
    h.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    h.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    h.hipModuleLaunchKernel.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.c_uint] * 6
        + [
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
    )
    return h


@functools.cache
def _rows():
    with open(os.path.join(_D, "fmoe_dsr1_l64.csv")) as f:
        return {
            tuple(
                int(r[k]) for k in ("M", "model_dim", "inter_dim", "experts", "topk")
            ): r
            for r in csv.DictReader(f)
        }


def supported(x, gate_weight, bias, w1, w2, w1_scale, w2_scale):
    M, dev = x.shape[0], x.device
    fp8, f32 = torch.float8_e4m3fnuz, torch.float32
    want = (
        (x, (M, H), torch.bfloat16),
        (gate_weight, (E - 1, H), torch.bfloat16),
        (w1, (E, 2 * I, H), fp8),
        (w2, (E, H, I), fp8),
        (w1_scale, (E, 2 * I // 128, H // 128), f32),
        (w2_scale, (E, H // 128, I // 128), f32),
    )
    return (
        (M, H, I, E, TOPK) in _rows()
        and bias is not None
        and bias.shape == (E - 1,)
        and bias.dtype in (torch.bfloat16, f32)
        and bias.is_contiguous()
        and bias.device == dev
        and all(
            t.shape == s and t.dtype == d and t.device == dev and t.is_contiguous()
            for t, s, d in want
        )
        and getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False)
    )


def logits_ok(x, logits):
    return (
        isinstance(logits, torch.Tensor)
        and logits.shape == (x.shape[0], E - 1)
        and logits.dtype == torch.bfloat16
        and logits.device == x.device
        and logits.is_contiguous()
    )


@functools.cache
def _module(dev, co):
    m = ctypes.c_void_p()
    with torch.cuda.device(dev):
        rc = _hip().hipModuleLoad(ctypes.byref(m), os.path.join(_D, co).encode())
    if rc != 0:
        raise RuntimeError(f"hipModuleLoad({co}) failed: {rc}")
    return m


@functools.cache
def _fn(dev, co, name):
    f = ctypes.c_void_p()
    rc = _hip().hipModuleGetFunction(ctypes.byref(f), _module(dev, co), name.encode())
    if rc != 0:
        raise RuntimeError(f"hipModuleGetFunction({name}) failed: {rc}")
    return f


@functools.cache
def _ws(dev, M, stream):
    z = functools.partial(torch.zeros, device=dev)
    i32, f32 = torch.int32, torch.float32
    return {
        "act": torch.empty(M * TOPK, I, dtype=torch.bfloat16, device=dev),
        "xq": torch.empty(M, H, dtype=torch.float8_e4m3fnuz, device=dev),
        "xs": torch.empty(M, H // 128, dtype=f32, device=dev),
        "ti": torch.empty(M, TOPK, dtype=i32, device=dev),
        "tw": torch.empty(M, TOPK, dtype=f32, device=dev),
        "eid": z(ER1, dtype=i32),
        "off": z(ER1, dtype=i32),
        "cnt": z(ER1, dtype=i32),
        "stok": z(M * TOPK, dtype=i32),
        "sw": z(M * TOPK, dtype=f32),
        "ne": z(1, dtype=i32),
        "ie": z(512, dtype=i32),
        "io": z(512, dtype=i32),
        "ic": z(512, dtype=i32),
        "ni": z(1, dtype=i32),
        "sl9": z(2 * M * TOPK, dtype=i32),
        "cntr": z(1, dtype=i32),
        "gate": (
            z(M, E - 1, dtype=torch.bfloat16) if M <= 4 else z(M, 16, E - 1, dtype=f32)
        ),
    }


@functools.cache
def _shared(dev, stream):
    return {
        "y": torch.zeros(128 * TOPK * H, dtype=torch.float32, device=dev),
        "sinv": torch.zeros(128 * TOPK, dtype=torch.int32, device=dev),
        "tcnt": torch.zeros(128, dtype=torch.int32, device=dev),
        "cntr": torch.zeros(1, dtype=torch.int32, device=dev),
    }


def _launch(fn, grid, block, args, stream):
    vals = [
        (
            ctypes.c_void_p(a.data_ptr())
            if isinstance(a, torch.Tensor)
            else (ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a))
        )
        for a in args
    ]
    arr = (ctypes.c_void_p * len(vals))(
        *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals]
    )
    rc = _hip().hipModuleLaunchKernel(
        fn, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream), arr, None
    )
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel failed: {rc}")


def fmoe_dsr1_l64(
    x,
    logits,
    correction_bias,
    w1,
    w2,
    w1_scale,
    w2_scale,
    routed_scaling_factor,
    out=None,
    var=0,
):
    """x [M, 7168] bf16, logits [M, 256] bf16, correction_bias [256] fp32, aiter-shuffled FP8 w1 / w2 -> [M, 7168] bf16."""
    M, dev = x.shape[0], x.device
    r = _rows()[(M, x.shape[1], w2.shape[2], w1.shape[0], TOPK)]
    frt, fs1, fs2, fsf = (
        _fn(dev.index, r["co_name"], n)
        for n in ("fm_routezc4", "fm_s1P4id", "fm_s2E14d", "fm_s2F")
    )
    s = torch.cuda.current_stream(dev).cuda_stream
    B, S = _ws(dev.index, M, s), _shared(dev.index, s)
    if out is None:
        out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
    nt = (M + 3) // 4
    _launch(
        frt,
        nt + (M * 56 + 31) // 32,
        1024,
        [
            logits,
            correction_bias,
            B["ti"],
            B["tw"],
            x,
            B["xq"],
            B["xs"],
            M,
            M * 56,
            float(routed_scaling_factor),
            var,
            S["cntr"],
            nt,
            B["eid"],
            B["off"],
            B["cnt"],
            B["stok"],
            B["sw"],
            B["ne"],
        ],
        s,
    )
    _launch(
        fs1,
        ER1 * 16 + 1,
        256,
        [
            B["xq"],
            B["xs"],
            w1,
            w1_scale,
            B["eid"],
            B["off"],
            B["cnt"],
            B["stok"],
            B["act"],
            B["ne"],
            0,
            B["ie"],
            B["io"],
            B["ic"],
            B["ni"],
        ],
        s,
    )
    _launch(
        fs2,
        1216,
        256,
        [
            B["act"],
            w2,
            w2_scale,
            B["ie"],
            B["io"],
            B["ic"],
            B["stok"],
            B["sw"],
            B["ni"],
            M,
            S["y"],
            S["sinv"],
            S["tcnt"],
            0,
        ],
        s,
    )
    _launch(fsf, M * 7, 256, [S["y"], S["sinv"], S["tcnt"], B["sw"], out, M], s)
    return out


def is_small(M):
    return any(k[0] == M and r["co_name"] == _S64 for k, r in _rows().items())


def fmoe_dsr1_s64(
    x,
    gate_weight,
    correction_bias,
    w1,
    w2,
    w1_scale,
    w2_scale,
    routed_scaling_factor,
):
    M, dev = x.shape[0], x.device
    fn = functools.partial(_fn, dev.index, _S64)
    s = torch.cuda.current_stream(dev).cuda_stream
    B = _ws(dev.index, M, s)
    out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
    units = min(8 * M + 1, E) * 16
    bf_bias = correction_bias.dtype == torch.bfloat16
    slots = [B[k] for k in ("eid", "off", "cnt")]
    if M <= 4:
        _launch(
            fn(f"fm_e{M}"),
            284,
            64 * M,
            [x, gate_weight, B["gate"], B["xq"], B["xs"], 0],
            s,
        )
        _launch(
            fn("fm_d4"),
            units,
            256,
            [
                B["gate"],
                correction_bias,
                B["xq"],
                B["xs"],
                w1,
                w1_scale,
                B["act"],
                *slots,
                B["ne"],
                B["sl9"],
                B["sw"],
                B["stok"],
                M + 256 * bf_bias,
                float(routed_scaling_factor),
            ],
            s,
        )
        items = [*slots, B["ne"]]
    else:
        _launch(
            fn("fm_gb"),
            (M + 15) // 16 * 256,
            64,
            [x, gate_weight, B["gate"], M, 0],
            s,
        )
        per = 16 if M <= 8 else 4
        nt = (M + per - 1) // per
        _launch(
            fn("fr16g" if M <= 8 else "fr4g"),
            nt + (M * 56 + 31) // 32,
            1024,
            [
                B["gate"],
                correction_bias,
                B["ti"],
                B["tw"],
                *slots,
                B["stok"],
                B["sw"],
                B["ne"],
                B["sl9"],
                B["act"],
                x,
                B["xq"],
                B["xs"],
                M,
                0,
                0,
                M * 56,
                float(routed_scaling_factor),
                128 * bf_bias,
                B["cntr"],
                nt,
            ],
            s,
        )
        items = [B[k] for k in ("ie", "io", "ic", "ni")]
        _launch(
            fn("fm_h1"),
            units + 1,
            256,
            [
                B["xq"],
                B["xs"],
                w1,
                w1_scale,
                *slots,
                B["stok"],
                B["act"],
                B["ne"],
                M,
                *items,
            ],
            s,
        )
    if M <= 2:
        args = [B["act"], w2, w2_scale, B["sl9"], B["sw"], out, M, 0]
        _launch(fn("fm_u2n1"), M * 448, 192, args, s)
    else:
        args = [B["act"], w2, w2_scale, *items[:3], B["stok"], B["sw"], items[3]]
        _launch(fn("fm_h2f"), 224, 256, [*args, out, M, 0], s)
    return out
