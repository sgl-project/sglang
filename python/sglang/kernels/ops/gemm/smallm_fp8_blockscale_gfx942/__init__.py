"""gfx942 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
KERNELS = {
    (k, t): (
        f"smallm_fp8_bs_gfx942_k{k}" + (f"_t{t}" if t > 1 else "") + ".co",
        name + (f"_t{t}" if t > 1 else "") + "_sh_gy_pk",
        block,
    )
    for k, name, block in (
        (4096, "m3l_fx_o16", 1024),
        (3072, "m3l_fx_k3072", 768),
        (1536, "m3l_fx_k1536", 768),
    )
    for t in (1, 2, 4)
}
# (N, K) -> ((max M, tiles per workgroup), ...); bit-identical and faster on MI300X
SHAPES = {
    (4096, 4096): ((16, 1), (32, 2), (64, 4)),
    (2048, 4096): ((32, 1), (64, 2), (144, 4)),
    (4096, 1536): ((16, 1), (32, 2), (69, 4)),
    (4096, 3072): ((16, 1), (32, 2), (64, 4)),
    (6144, 4096): ((16, 2), (48, 4)),
}
SHAPES_TWO_STEP = {
    (4096, 4096): (
        (225, 225, "hq_e3RQD"),
        (228, 234, "hq_e3RQD"),
        (236, 248, "hq_e3RQD"),
        (250, 256, "hq_e3RQD"),
        (65, 128, "p32hq4"),
        (129, 255, "p32h2q4"),
    ),
    (2048, 4096): ((145, 256, "p32hq4"),),
    (4096, 1536): (
        (65, 67, "hq_e3QD"),
        (69, 128, "hq_e3QD"),
        (197, 197, "hq_e3RQD"),
        (205, 205, "hq_e3RQD"),
        (225, 225, "hq_e3RQD"),
        (231, 231, "hq_e3RQD"),
        (235, 235, "hq_e3RQD"),
        (238, 239, "hq_e3RQD"),
        (241, 241, "hq_e3RQD"),
        (249, 249, "hq_e3RQD"),
        (70, 89, "g5"),
        (90, 128, "p32hq4"),
        (129, 144, "g5"),
        (145, 191, "p32h"),
        (192, 192, "hb_e2"),
        (193, 255, "p32h"),
        (256, 256, "hb_e2"),
    ),
    (4096, 3072): (
        (65, 71, "hq_e3QD"),
        (74, 74, "hq_e3QD"),
        (77, 79, "hq_e3QD"),
        (82, 88, "hq_e3QD"),
        (91, 96, "hq_e3QD"),
        (99, 101, "hq_e3QD"),
        (103, 103, "hq_e3QD"),
        (106, 106, "hq_e3QD"),
        (110, 110, "hq_e3QD"),
        (115, 117, "hq_e3QD"),
        (119, 119, "hq_e3QD"),
        (123, 123, "hq_e3QD"),
        (126, 128, "hq_e3QD"),
        (246, 246, "hq_e3RQD"),
        (250, 250, "hq_e3RQD"),
        (256, 256, "hq_e3RQD"),
        (65, 128, "p32hq4"),
        (129, 191, "p32h2q4"),
        (192, 192, "hb_e2"),
        (193, 255, "p32h2q4"),
    ),
    (6144, 4096): (
        (66, 66, "hq_e3QD"),
        (68, 68, "hq_e3QD"),
        (161, 191, "hq_e3RQD"),
        (49, 96, "p32hq4"),
        (97, 160, "p32h2q4"),
        (193, 232, "p32h2"),
        (235, 256, "p32h2"),
    ),
}
_TWO_STEP_CO = "smallm_fp8_bs_gfx942_two_step.co"
_TWO_STEP_HB_CO = "smallm_fp8_bs_gfx942_two_step_hb.co"
_TWO_STEP_QKP_CO = "smallm_fp8_bs_gfx942_two_step_qkp.co"
_TWO_STEP_GEMM = {
    "g5": (16, 64, 256),
    "p32hq4": (32, 64, 256),
    "p32h2q4": (32, 64, 128),
    "p32h": (32, 64, 256),
    "p32h2": (32, 64, 128),
    "hb_e2": (32, 64, 256),
    "hq_e3QD": (32, 64, 256),
    "hq_e3RQD": (64, 64, 256),
}
_fns = {}
logger = logging.getLogger(__name__)


class QuantArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("xs", ctypes.c_void_p),
        ("M", ctypes.c_int32),
    ]


class GemmArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("xs", ctypes.c_void_p),
        ("xs_row", ctypes.c_int64),
        ("xs_col", ctypes.c_int64),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("N", ctypes.c_int32),
    ]


class Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("unused_xs", ctypes.c_void_p),
        ("unused_xs_row", ctypes.c_int64),
        ("unused_xs_col", ctypes.c_int64),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("N", ctypes.c_int32),
        ("unused_dbg", ctypes.c_void_p),
    ]


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel on a preshuffled weight, or return None for fallback."""
    (M, K), N = x.shape, WQ.shape[0]
    gemm = next(
        (g for lo, hi, g in SHAPES_TWO_STEP.get((N, K), ()) if lo <= M <= hi), None
    )
    t = (
        0
        if gemm
        else next((t for max_m, t in SHAPES.get((N, K), ()) if 0 < M <= max_m), 0)
    )
    key = (K, gemm) if gemm else (K, t)
    if not (
        (t or gemm)
        and _fns.get(key) is not False
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) == K
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.is_contiguous()
        and w_scale.dtype == torch.float32
        and w_scale.shape == (N // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    fn = _fns.get(key)
    if fn is None:
        if gemm and gemm.startswith("hq_"):
            cos = (_TWO_STEP_QKP_CO, _TWO_STEP_HB_CO)
            rows = _TWO_STEP_GEMM[gemm][0]
            names = (f"m3l_qkp_m{rows}_k{K}", f"m3l_hb_{gemm[3:]}_k{K}")
        elif gemm and gemm.startswith("hb_"):
            cos = (_TWO_STEP_CO, _TWO_STEP_HB_CO)
            names = (f"m3l_tk_qk_k{K}", f"m3l_{gemm}_k{K}")
        elif gemm:
            cos = (_TWO_STEP_CO, _TWO_STEP_CO)
            names = (f"m3l_tk_qk_k{K}", f"m3l_tk_{gemm}_k{K}")
        else:
            cos, names = (KERNELS[K, t][0],), (KERNELS[K, t][1],)
        try:
            arch = torch.cuda.get_device_properties(x.device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                _fns[key] = False
                return None
            mods = {}
            for co in cos:
                if co not in mods:
                    mods[co] = ctypes.c_void_p()
                    path = os.path.join(_DIR, co).encode()
                    check_hip(
                        hip_lib().hipModuleLoad(ctypes.byref(mods[co]), path),
                        "hipModuleLoad",
                    )
            fn = _fns[key] = [HipKernel(mods[co], n) for co, n in zip(cos, names)]
        except (OSError, RuntimeError) as e:
            _fns[key] = False
            logger.warning("smallm_fp8_bs_gfx942 %s disabled: %s", key, e)
            return None
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if gemm:
        rows, cols, threads = _TWO_STEP_GEMM[gemm]
        q_rows = (M + rows - 1) // rows * rows if gemm.startswith("hq_") else M
        q = torch.empty(q_rows, K, dtype=torch.float8_e4m3fnuz, device=x.device)
        xs = torch.empty(M, K // 128, dtype=torch.float32, device=x.device)
        qargs = QuantArgs(x.data_ptr(), q.data_ptr(), xs.data_ptr(), M)
        fn[0].launch((K // 128, (M + 15) // 16), qargs, stream, block=64)
        gargs = GemmArgs(
            q.data_ptr(),
            xs.data_ptr(),
            K // 128,
            1,
            WQ.data_ptr(),
            w_scale.data_ptr(),
            out.data_ptr(),
            M,
            N,
        )
        grid = (N // cols, (M + rows - 1) // rows)
        fn[1].launch(grid, gargs, stream, block=threads)
        return out
    args = Args(
        x.data_ptr(),
        None,
        0,
        0,
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        N,
        None,
    )
    grid = (N // (16 * t), (M + 15) // 16)
    fn[0].launch(grid, args, stream, block=KERNELS[K, t][2])
    return out
