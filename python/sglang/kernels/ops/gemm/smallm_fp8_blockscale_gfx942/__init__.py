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
        (103, 103, "hq_e4QDVP"),
        (106, 109, "hq_e4QDVP"),
        (113, 114, "hq_e4QDVP"),
        (116, 119, "hq_e4QDVP"),
        (121, 122, "hq_e4QDVP"),
        (125, 125, "hq_e4QDVP"),
        (127, 127, "hq_e4QDVP"),
        (129, 185, "hq_e4RQDVP"),
        (187, 188, "hq_e4RQDVP"),
        (190, 191, "hq_e4RQDVP"),
        (193, 193, "hq_e4RQDVP"),
        (195, 195, "hq_e4RQDVP"),
        (205, 205, "hq_e4RQDVP"),
        (207, 207, "hq_e4RQDVP"),
        (209, 211, "hq_e4RQDVP"),
        (213, 217, "hq_e4RQDVP"),
        (221, 221, "hq_e4RQDVP"),
        (223, 223, "hq_e4RQDVP"),
        (65, 102, "hq_e5QDV"),
        (110, 110, "hq_e5QDV"),
        (112, 112, "hq_e5QDV"),
        (120, 120, "hq_e5QDV"),
        (123, 124, "hq_e5QDV"),
        (126, 126, "hq_e5QDV"),
        (128, 128, "hq_e5QDV"),
        (186, 186, "hq_e4RQDV"),
        (189, 189, "hq_e4RQDV"),
        (192, 192, "hq_e4RQDV"),
        (194, 194, "hq_e4RQDV"),
        (196, 204, "hq_e4RQDV"),
        (206, 206, "hq_e4RQDV"),
        (208, 208, "hq_e4RQDV"),
        (212, 212, "hq_e4RQDV"),
        (218, 218, "hq_e4RQDV"),
        (220, 220, "hq_e4RQDV"),
        (222, 222, "hq_e4RQDV"),
        (224, 224, "hq_e4RQDV"),
        (226, 227, "hq_e4RQDV"),
        (235, 235, "hq_e4RQDV"),
        (249, 249, "hq_e4RQDV"),
        (225, 225, "hq_e3RQD"),
        (228, 234, "hq_e3RQD"),
        (236, 248, "hq_e3RQD"),
        (250, 256, "hq_e3RQD"),
        (65, 128, "p32hq4"),
        (129, 255, "p32h2q4"),
    ),
    (2048, 4096): (
        (143, 144, "hq_e4QDVP"),
        (170, 170, "hq_e4QDVP"),
        (65, 65, "hq_e6QDVJ"),
        (67, 67, "hq_e6QDVJ"),
        (71, 71, "hq_e6QDVJ"),
        (74, 81, "hq_e6QDVJ"),
        (92, 96, "hq_e6QDVJ"),
        (108, 112, "hq_e6QDVJ"),
        (124, 124, "hq_e6QDVJ"),
        (126, 128, "hq_e6QDVJ"),
        (145, 169, "hq_e5QDV"),
        (171, 256, "hq_e5QDV"),
        (145, 256, "p32hq4"),
    ),
    (4096, 1536): (
        (150, 150, "hq_e4RQDVP"),
        (151, 151, "hq_e4RQDV"),
        (153, 153, "hq_e4RQDVP"),
        (155, 155, "hq_e4RQDVP"),
        (156, 156, "hq_e4RQDV"),
        (159, 159, "hq_e4RQDVP"),
        (174, 174, "hq_e4RQDVP"),
        (216, 216, "hq_e4RQDV"),
        (221, 221, "hq_e4RQDVP"),
        (68, 68, "hq_e5QDV"),
        (145, 149, "hq_e4RQDV"),
        (152, 152, "hq_e4RQDV"),
        (154, 154, "hq_e4RQDV"),
        (157, 158, "hq_e4RQDV"),
        (160, 173, "hq_e4RQDV"),
        (175, 191, "hq_e4RQDV"),
        (193, 196, "hq_e4RQDV"),
        (198, 204, "hq_e4RQDV"),
        (206, 215, "hq_e4RQDV"),
        (217, 220, "hq_e4RQDV"),
        (222, 224, "hq_e4RQDV"),
        (226, 230, "hq_e4RQDV"),
        (232, 234, "hq_e4RQDV"),
        (236, 237, "hq_e4RQDV"),
        (240, 240, "hq_e4RQDV"),
        (242, 248, "hq_e4RQDV"),
        (250, 255, "hq_e4RQDV"),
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
        (129, 150, "hq_e4RQDVP"),
        (152, 173, "hq_e4RQDVP"),
        (175, 175, "hq_e4RQDVP"),
        (177, 177, "hq_e4RQDVP"),
        (180, 180, "hq_e4RQDVP"),
        (184, 185, "hq_e4RQDVP"),
        (188, 189, "hq_e4RQDVP"),
        (192, 199, "hq_e4RQDVP"),
        (200, 200, "hq_e4RQDV"),
        (201, 201, "hq_e4RQDVP"),
        (203, 203, "hq_e4RQDVP"),
        (208, 209, "hq_e4RQDVP"),
        (211, 211, "hq_e4RQDV"),
        (214, 214, "hq_e4RQDVP"),
        (216, 216, "hq_e4RQDVP"),
        (217, 217, "hq_e4RQDV"),
        (219, 220, "hq_e4RQDVP"),
        (253, 253, "hq_e4RQDVP"),
        (72, 73, "hq_e5QDV"),
        (75, 76, "hq_e5QDV"),
        (80, 81, "hq_e5QDV"),
        (89, 90, "hq_e5QDV"),
        (97, 98, "hq_e5QDV"),
        (102, 102, "hq_e5QDV"),
        (104, 105, "hq_e5QDV"),
        (107, 109, "hq_e5QDV"),
        (111, 114, "hq_e5QDV"),
        (118, 118, "hq_e5QDV"),
        (120, 122, "hq_e5QDV"),
        (124, 125, "hq_e5QDV"),
        (174, 174, "hq_e4RQDV"),
        (176, 176, "hq_e4RQDV"),
        (178, 178, "hq_e4RQDV"),
        (181, 183, "hq_e4RQDV"),
        (186, 187, "hq_e4RQDV"),
        (190, 191, "hq_e4RQDV"),
        (204, 207, "hq_e4RQDV"),
        (210, 210, "hq_e4RQDV"),
        (212, 213, "hq_e4RQDV"),
        (215, 215, "hq_e4RQDV"),
        (218, 218, "hq_e4RQDV"),
        (221, 224, "hq_e4RQDV"),
        (226, 245, "hq_e4RQDV"),
        (247, 249, "hq_e4RQDV"),
        (251, 252, "hq_e4RQDV"),
        (254, 255, "hq_e4RQDV"),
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
        (95, 95, "hq_e4QDVP"),
        (97, 97, "hq_e4RQDVP"),
        (99, 101, "hq_e4RQDVP"),
        (112, 112, "hq_e4RQDVP"),
        (129, 136, "hq_e4RQDVP"),
        (138, 160, "hq_e4RQDVP"),
        (192, 192, "hq_e4RQDVP"),
        (65, 65, "hq_e5QDV"),
        (67, 67, "hq_e5QDV"),
        (69, 72, "hq_e5QDV"),
        (74, 75, "hq_e5QDV"),
        (77, 81, "hq_e5QDV"),
        (83, 83, "hq_e5QDV"),
        (85, 86, "hq_e5QDV"),
        (89, 89, "hq_e5QDV"),
        (92, 93, "hq_e5QDV"),
        (96, 96, "hq_e5QDV"),
        (98, 98, "hq_e4RQDV"),
        (102, 111, "hq_e4RQDV"),
        (113, 128, "hq_e4RQDV"),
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
    "hq_e5QDV": (32, 64, 256),
    "hq_e4RQDV": (64, 64, 256),
    "hq_e4RQDVP": (64, 64, 512),
    "hq_e4QDVP": (32, 64, 512),
    "hq_e6QDVJ": (32, 32, 256),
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
