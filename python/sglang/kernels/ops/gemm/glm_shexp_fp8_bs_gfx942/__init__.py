"""gfx942 FP8 block-scale GEMMs for the GLM-5.3-Flash shared expert at TP8 (gate_up 512 x 4096, down 4096 x 256) and TP4 (1024 x 4096, 4096 x 512), M 1-64; None outside the table."""

import ctypes
import logging
import os
import re

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
SHAPES = {
    (512, 4096): (
        (range(1, 2), "glm_shexp_gu_qp1"),
        (range(2, 65), "glm_shexp_gu_n512"),
    ),
    (1024, 4096): (
        (range(1, 2), "glm_shexp_gu_n1024_m1"),
        (range(2, 65), "glm_shexp_gu_n1024"),
    ),
}
SHAPES_Q = {
    (4096, 256): ((range(1, 65), "glm_shexp_dn_k256"),),
    (4096, 512): (
        (range(1, 49), "glm_shexp_dn_k512"),
        (range(49, 65), "glm_shexp_dn_k512_m64"),
    ),
}
_THREADS = {
    "glm_shexp_gu_qp1": {1: 512, 2: 512, 4: 512, 8: 512, 16: 512},
    "glm_shexp_gu_n512": {1: 576, 2: 576, 4: 576, 8: 640, 16: 768},
    "glm_shexp_gu_n1024_m1": {1: 512, 2: 512, 4: 512, 8: 512, 16: 512},
    "glm_shexp_gu_n1024": {1: 576, 2: 576, 4: 576, 8: 640, 16: 768},
    "glm_shexp_dn_k256": {1: 192, 2: 192, 4: 192, 8: 256, 16: 384},
    "glm_shexp_dn_k512": {1: 320, 2: 320, 4: 320, 8: 384, 16: 512},
    "glm_shexp_dn_k512_m64": {16: 256},
}
MAX_M = 64
_KP = re.compile(rb"_Z2kpILi16ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E[0-9A-Za-z_]*")
_fns = {}
logger = logging.getLogger(__name__)


class _Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("xs", ctypes.c_void_p),
        ("xs_row", ctypes.c_int32),
        ("xs_col", ctypes.c_int32),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("unused_scratch", ctypes.c_void_p),
    ]


def _load(co, dev):
    lib = hip_lib()
    mod = ctypes.c_void_p()
    path = os.path.join(_DIR, co + ".co")
    with torch.cuda.device(dev):
        check_hip(lib.hipModuleLoad(ctypes.byref(mod), path.encode()), "hipModuleLoad")
        with open(path, "rb") as fh:
            found = {m.group(0): int(m.group(4)) for m in _KP.finditer(fh.read())}
        fns = {}
        for name, rq in found.items():
            f = ctypes.c_void_p()
            check_hip(
                lib.hipModuleGetFunction(ctypes.byref(f), mod, name),
                "hipModuleGetFunction",
            )
            fns[rq] = f
    if sorted(fns) != list(_THREADS[co]):
        raise RuntimeError(f"{co}: kernels {sorted(fns)}")
    return lib.hipModuleLaunchKernel, fns


def _get(co, dev):
    key = (co, dev.index)
    ent = _fns.get(key)
    if ent is None:
        try:
            arch = torch.cuda.get_device_properties(dev).gcnArchName
            if arch.split(":")[0] != "gfx942":
                _fns[key] = False
                return None
            ent = _fns[key] = _load(co, dev)
        except (OSError, RuntimeError) as e:
            _fns[key] = False
            logger.warning("glm_shexp_fp8_bs_gfx942 %s disabled: %s", co, e)
            return None
    return ent or None


def _weights_ok(WQ, w_scale, N, K, dev):
    return (
        WQ.device == dev
        and w_scale.device == dev
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.shape == (N, K)
        and WQ.is_contiguous()
        and w_scale.dtype == torch.float32
        and w_scale.shape == (N // 128, K // 128)
        and w_scale.is_contiguous()
    )


def _pick(table, N, K, M):
    if not (
        0 < M <= MAX_M
        and (N, K) in table
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and not torch.compiler.is_compiling()
    ):
        return None
    return next((c for ms, c in table[N, K] if M in ms), None)


def _launch(co, ent, M, N, dev, x, xs, xs_row, xs_col, WQ, w_scale):
    go, fns = ent
    threads = _THREADS[co]
    rq = next((r for r in threads if M <= r), 16)
    fn, block = fns[rq], threads[rq]
    out = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    args = _Args(
        x.data_ptr(),
        xs,
        xs_row,
        xs_col,
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        None,
    )
    size = ctypes.c_size_t(ctypes.sizeof(args))
    extra = (ctypes.c_void_p * 5)(
        1,
        ctypes.cast(ctypes.pointer(args), ctypes.c_void_p),
        2,
        ctypes.cast(ctypes.pointer(size), ctypes.c_void_p),
        3,
    )
    grid = 8 * ((N // 16 * ((M + 15) // 16) + 7) // 8)
    u = ctypes.c_uint
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    with torch.cuda.device(dev):
        check_hip(
            go(
                fn, u(grid), u(1), u(1), u(block), u(1), u(1), u(0), stream, None, extra
            ),
            "hipModuleLaunchKernel",
        )
    return out


def try_glm_shexp_fp8_bs_linear(x, WQ, w_scale):
    """x (M, K) bf16, WQ aiter-preshuffled fp8 (N, K), w_scale (N/128, K/128) fp32 -> (M, N) bf16, or None."""
    if x.dim() != 2:
        return None
    (M, K), N = x.shape, WQ.shape[0]
    co = _pick(SHAPES, N, K, M)
    if not (
        co
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) == K
        and x.data_ptr() % 16 == 0
        and _weights_ok(WQ, w_scale, N, K, x.device)
    ):
        return None
    ent = _get(co, x.device)
    if ent is None:
        return None
    return _launch(co, ent, M, N, x.device, x, None, 0, 0, WQ, w_scale)


def try_glm_shexp_fp8_bs_linear_q(q, x_scale, WQ, w_scale):
    """q (M, K) fp8 already quantized per 1x128, x_scale (M, K/128) fp32 in any strides -> (M, N) bf16, or None."""
    if q.dim() != 2 or x_scale.dim() != 2:
        return None
    (M, K), N = q.shape, WQ.shape[0]
    co = _pick(SHAPES_Q, N, K, M)
    if not (
        co
        and q.is_cuda
        and q.dtype == torch.float8_e4m3fnuz
        and q.stride(1) == 1
        and q.stride(0) == K
        and q.data_ptr() % 16 == 0
        and x_scale.dtype == torch.float32
        and x_scale.shape == (M, K // 128)
        and x_scale.device == q.device
        and _weights_ok(WQ, w_scale, N, K, q.device)
    ):
        return None
    ent = _get(co, q.device)
    if ent is None:
        return None
    return _launch(
        co,
        ent,
        M,
        N,
        q.device,
        q,
        x_scale.data_ptr(),
        x_scale.stride(0),
        x_scale.stride(1),
        WQ,
        w_scale,
    )
