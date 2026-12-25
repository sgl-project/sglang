# SPDX-License-Identifier: MIT
"""gfx942 DeepSeek-V3/R1 decode: MoE routing, sorting and FP8 quantization in one launch."""

import csv
import ctypes
import functools
import os

import torch

_D = os.path.dirname(os.path.abspath(__file__))
_CO = "dsr1_route_sort.co"
H, I, E, TOPK = 7168, 256, 257, 9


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
    with open(os.path.join(_D, "dsr1_route_sort.csv")) as f:
        return {
            int(r["M"]): int(r["block_m"])
            for r in csv.DictReader(f)
            if tuple(int(r[k]) for k in ("model_dim", "inter_dim", "experts", "topk"))
            == (H, I, E, TOPK)
        }


@functools.cache
def _gfx942(dev):
    return torch.cuda.get_device_properties(dev).gcnArchName.startswith("gfx942")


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
        M in _rows()
        and dev.type == "cuda"
        and _gfx942(dev)
        and isinstance(bias, torch.Tensor)
        and bias.shape == (E - 1,)
        and bias.dtype in (torch.bfloat16, f32)
        and bias.device == dev
        and bias.is_contiguous()
        and all(
            isinstance(t, torch.Tensor)
            and t.shape == s
            and t.dtype == d
            and t.device == dev
            and t.is_contiguous()
            for t, s, d in want
        )
        and getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False)
        and _counter(dev) is not None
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
def _fn(dev):
    h, m, f = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    with torch.cuda.device(dev):
        rc = h.hipModuleLoad(ctypes.byref(m), os.path.join(_D, _CO).encode())
        if rc != 0:
            raise RuntimeError(f"hipModuleLoad({_CO}) failed: {rc}")
        rc = h.hipModuleGetFunction(ctypes.byref(f), m, b"rsortxq")
        if rc != 0:
            raise RuntimeError(f"hipModuleGetFunction(rsortxq) failed: {rc}")
    return f


_counters = {}


def _counter(dev):
    if dev not in _counters:
        if torch.cuda.is_current_stream_capturing():
            return None
        zeros = torch.zeros((256, 16), dtype=torch.int32, device=dev)
        torch.cuda.current_stream(dev).synchronize()
        _counters[dev] = zeros.unbind(), {}
    rows, used = _counters[dev]
    n = used.setdefault(torch.cuda.current_stream(dev).cuda_stream, len(used))
    return rows[n] if n < len(rows) else None


def _launch(fn, grid, args, stream):
    vals = []
    for a in args:
        if isinstance(a, torch.Tensor):
            vals.append(ctypes.c_void_p(a.data_ptr()))
        elif isinstance(a, float):
            vals.append(ctypes.c_float(a))
        else:
            vals.append(ctypes.c_int(a))
    arr = (ctypes.c_void_p * len(vals))(
        *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals]
    )
    rc = _hip().hipModuleLaunchKernel(
        fn, grid, 1, 1, 1024, 1, 1, 0, ctypes.c_void_p(stream), arr, None
    )
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel(rsortxq) failed: {rc}")


def route_sort_quant(x, logits, bias, routed_scaling_factor):
    """Top-k ids and weights, the moe_sorting outputs and the FP8 activations with their scales."""
    M, dev = x.shape[0], x.device
    unit = _rows()[M]
    s = torch.cuda.current_stream(dev).cuda_stream
    ti = torch.empty((M, TOPK), dtype=torch.int32, device=dev)
    tw = torch.empty((M, TOPK), dtype=torch.float32, device=dev)
    nb = (M * TOPK + E * unit - TOPK + unit - 1) // unit
    sids = torch.empty(nb * unit, dtype=torch.int32, device=dev)
    sw = torch.empty(nb * unit, dtype=torch.float32, device=dev)
    seid = torch.empty(nb, dtype=torch.int32, device=dev)
    nv = torch.empty(2, dtype=torch.int32, device=dev)
    moebuf = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    xq = torch.empty((M, H), dtype=torch.float8_e4m3fnuz, device=dev)
    xs = torch.empty((M, H // 128), dtype=torch.float32, device=dev)
    nvec = M * H * 2 // 16
    zb = min(64, max(1, (nvec + 4095) // 4096))
    ng = M * H // 128
    nt = 0 if M <= 16 else (M + 15) // 16
    bf16_bias = 128 if bias.dtype == torch.bfloat16 else 0
    _launch(
        _fn(dev),
        1 + nt + zb + (ng + 31) // 32,
        [
            logits,
            bias,
            ti,
            tw,
            sids,
            sw,
            seid,
            nv,
            moebuf,
            x,
            xq,
            xs,
            M,
            E,
            unit,
            nvec,
            zb,
            ng,
            float(routed_scaling_factor),
            bf16_bias,
            _counter(dev),
            nt,
        ],
        s,
    )
    return (ti, tw), (sids, sw, seid, nv, moebuf), (xq, xs)


def dsr1_route_sort_moe(
    x, logits, bias, w1, w2, w1_scale, w2_scale, routed_scaling_factor
):
    import aiter.fused_moe as afm
    from aiter import ActivationType, QuantType, dtypes

    (ti, tw), (sids, sw, seid, nv, moebuf), (xq, xs) = route_sort_quant(
        x, logits, bias, routed_scaling_factor
    )
    return afm.fused_moe_2stages(
        xq,
        w1,
        w2,
        TOPK,
        sids,
        sw,
        seid,
        nv,
        moebuf,
        True,
        _rows()[x.shape[0]],
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x128,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=w1.dtype,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=xs,
        topk_ids=ti,
        topk_weights=tw,
    )
