"""gfx942 FP8 block-scale GEMMs from prebuilt code objects."""

import collections
import ctypes
import functools
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
KERNELS = {
    (k, t): (
        f"k{k}" + (f"_t{t}" if t > 1 else ""),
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
_TWO_STEP_CO = "two_step"
_TWO_STEP_HB_CO = "two_step_hb"
_TWO_STEP_QKP_CO = "two_step_qkp"
_PACK_CO = "n7168_k2048_qpk"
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
Tile = collections.namedtuple(
    "Tile",
    "min_m max_m co block_n threads d quant_in_kernel per_m symbol block_m packed qz any_scale",
    defaults=(None, 16, False, None, False),
)
SHAPES_TILED = {
    (7168, 2048): (
        Tile(1, 16, "n7168_k2048_q", 32, 512, 2, True, True),
        Tile(
            17,
            32,
            "n7168_k2048_dx32",
            32,
            128,
            0,
            False,
            False,
            "m3l_hb_d612hLbiKU_k2048",
            32,
            True,
        ),
        Tile(
            33,
            64,
            "n7168_k2048_dx64",
            32,
            256,
            0,
            False,
            False,
            "m3l_hb_d612LbisK_k2048",
            64,
            True,
        ),
        Tile(
            65, 80, "n7168_k2048_m80", 128, 256, 0, False, False, "fmu_dsr1_o_x16k2", 16
        ),
        Tile(
            81,
            160,
            "n7168_k2048_m160",
            128,
            256,
            0,
            False,
            False,
            "fmu_dsr1_o_x128",
            32,
        ),
        Tile(
            161,
            256,
            "n7168_k2048_m256",
            256,
            512,
            0,
            True,
            False,
            "fmu_dsr1_o_f256",
            32,
        ),
    ),
    (3072, 1536): (
        Tile(1, 16, "n3072_k1536_q", 16, 768, 1, True, True),
        Tile(17, 32, "n3072_k1536_q_m32", 32, 768, 1, True, False),
        Tile(33, 64, "n3072_k1536", 16, 256, 2, False, False),
        Tile(
            65, 256, "n3072_k1536_m256", 128, 256, 0, True, False, "fmu_dsr1_b_f16", 16
        ),
    ),
    (2112, 7168): (
        Tile(1, 4, "n2112_k7168_q_m8", 16, 576, 2, True, True),
        Tile(5, 8, "n2112_k7168_q_m8", 16, 640, 2, True, True),
        Tile(9, 16, "n2112_k7168_m16", 16, 768, 2, False, True),
        Tile(17, 32, "n2112_k7168_m32", 16, 512, 2, False, False),
        Tile(33, 64, "n2112_k7168_m128", 32, 512, 2, False, False),
        Tile(
            65,
            144,
            "n2112_k7168_m144",
            64,
            256,
            0,
            False,
            False,
            "fmu_dsr1_a_x16k2",
            16,
        ),
        Tile(
            145,
            256,
            "n2112_k7168_m256",
            64,
            256,
            0,
            False,
            False,
            "fmu_dsr1_a_x64k4",
            32,
        ),
    ),
    (2560, 4096): (
        Tile(1, 8, "n2560_k4096_q", 16, 512, 4, True, True),
        Tile(9, 16, "n2560_k4096_q_m16", 16, 512, 2, True, False),
        Tile(17, 32, "n2560_k4096_m32", 32, 512, 2, False, False),
        Tile(
            33,
            112,
            "n2560_k4096_m112",
            64,
            128,
            0,
            False,
            False,
            "fmu_x16",
            16,
            qz="n2560_k4096",
        ),
        Tile(
            113,
            224,
            "n2560_k4096_m224",
            64,
            128,
            0,
            False,
            False,
            "fmu_x16",
            32,
            qz="n2560_k4096",
        ),
        Tile(
            225,
            256,
            "n2560_k4096_m256",
            128,
            256,
            0,
            False,
            False,
            "fmu_x16",
            32,
            qz="n2560_k4096",
        ),
    ),
    (4096, 1024): (
        Tile(1, 4, "n4096_k1024_q", 32, 512, 1, True, True),
        Tile(5, 16, "n4096_k1024_q_m16", 16, 512, 1, True, True),
        Tile(17, 32, "n4096_k1024_q", 32, 512, 1, True, False),
        Tile(33, 64, "n4096_k1024_q_m64", 64, 256, 2, True, False),
        Tile(65, 240, "n4096_k1024_m240", 128, 256, 0, True, False, "fmu_x16", 16),
        Tile(241, 256, "n4096_k1024_m256", 128, 256, 0, True, False, "fmu_x16", 32),
    ),
    (512, 4096): (
        Tile(1, 1, "glm_shexp_gu_qp1", 16, 512, 2, True, True),
        Tile(2, 4, "glm_shexp_gu_n512", 16, 576, 2, True, True),
        Tile(5, 8, "glm_shexp_gu_n512", 16, 640, 2, True, True),
        Tile(9, 64, "glm_shexp_gu_n512", 16, 768, 2, True, False),
    ),
    (1024, 4096): (
        Tile(1, 1, "glm_shexp_gu_n1024_m1", 16, 512, 2, True, True),
        Tile(2, 4, "glm_shexp_gu_n1024", 16, 576, 2, True, True),
        Tile(5, 8, "glm_shexp_gu_n1024", 16, 640, 2, True, True),
        Tile(9, 64, "glm_shexp_gu_n1024", 16, 768, 2, True, False),
    ),
}
SHAPES_TILED_QUANTIZED = {
    (2112, 7168): (
        Tile(1, 4, "n2112_k7168_m16", 16, 576, 2, False, True),
        Tile(5, 8, "n2112_k7168_m16", 16, 640, 2, False, True),
    )
    + SHAPES_TILED[2112, 7168][2:5]
    + (
        Tile(
            65,
            144,
            "n2112_k7168_m144_xcm",
            64,
            256,
            0,
            False,
            False,
            "fmu_dsr1_a_x16k2c",
            16,
        ),
        Tile(
            145,
            256,
            "n2112_k7168_m256_xcm",
            64,
            256,
            0,
            False,
            False,
            "fmu_dsr1_a_x64k4c",
            32,
        ),
    ),
    (4096, 256): (
        Tile(1, 4, "glm_shexp_dn_k256", 16, 192, 2, False, True, any_scale=True),
        Tile(5, 8, "glm_shexp_dn_k256", 16, 256, 2, False, True, any_scale=True),
        Tile(9, 64, "glm_shexp_dn_k256", 16, 384, 2, False, False, any_scale=True),
    ),
    (4096, 512): (
        Tile(1, 4, "glm_shexp_dn_k512", 16, 320, 2, False, True, any_scale=True),
        Tile(5, 8, "glm_shexp_dn_k512", 16, 384, 2, False, True, any_scale=True),
        Tile(9, 48, "glm_shexp_dn_k512", 16, 512, 2, False, False, any_scale=True),
        Tile(49, 64, "glm_shexp_dn_k512_m64", 16, 256, 1, False, False, any_scale=True),
    ),
}
_mods = {}
_fns = {}
logger = logging.getLogger(__name__)


def _struct(name, **types):
    return type(name, (ctypes.Structure,), {"_fields_": list(types.items())})


_P, _I, _L = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
FusedArgs = _struct(
    "FusedArgs",
    x=_P,
    unused_xs=_P,
    unused_xs_row=_L,
    unused_xs_col=_L,
    w=_P,
    ws=_P,
    out=_P,
    M=_I,
    N=_I,
    unused=_P,
)
GemmArgs = _struct(
    "GemmArgs", q=_P, xs=_P, xs_row=_L, xs_col=_L, w=_P, ws=_P, out=_P, M=_I, N=_I
)
TiledArgs = _struct(
    "TiledArgs", x=_P, xs=_P, xs_row=_I, xs_col=_I, w=_P, ws=_P, out=_P, M=_I, unused=_P
)
QuantArgs = _struct("QuantArgs", x=_P, q=_P, xs=_P, M=_I, rows=_I)


@functools.cache
def _per1x128_quant():
    import aiter

    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    return functools.partial(quant, quant_dtype=aiter.dtypes.fp8, transpose_scale=False)


def _kernels(device, *names):
    key = (device, *names)
    fns = _fns.get(key)
    if fns is None:
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                _fns[key] = False
                return None
            for co, _ in names:
                if (device, co) not in _mods:
                    mod = ctypes.c_void_p()
                    path = os.path.join(_DIR, f"smallm_fp8_bs_gfx942_{co}.co").encode()
                    check_hip(
                        hip_lib().hipModuleLoad(ctypes.byref(mod), path),
                        "hipModuleLoad",
                    )
                    _mods[device, co] = mod
            fns = _fns[key] = [HipKernel(_mods[device, co], name) for co, name in names]
        except (OSError, RuntimeError) as e:
            _fns[key] = False
            logger.warning("smallm_fp8_bs_gfx942 %s disabled: %s", names, e)
            return None
    return fns or None


def _find(rows, M):
    return next((r for r in rows if r[0] <= M <= r[1]), None)


def _fused(x, WQ, w_scale, out, M, N, K, t, stream):
    co, name, block = KERNELS[K, t]
    fns = _kernels(x.device, (co, name))
    if fns is None:
        return None
    args = FusedArgs(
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
    fns[0].launch((N // (16 * t), (M + 15) // 16), args, stream, block=block)
    return out


def _two_step(x, WQ, w_scale, out, M, N, K, gemm, stream):
    rows, cols, threads = _TWO_STEP_GEMM[gemm]
    if gemm.startswith("hq_"):
        names = (
            (_TWO_STEP_QKP_CO, f"m3l_qkp_m{rows}_k{K}"),
            (_TWO_STEP_HB_CO, f"m3l_hb_{gemm[3:]}_k{K}"),
        )
    elif gemm.startswith("hb_"):
        names = (
            (_TWO_STEP_CO, f"m3l_tk_qk_k{K}"),
            (_TWO_STEP_HB_CO, f"m3l_{gemm}_k{K}"),
        )
    else:
        names = (
            (_TWO_STEP_CO, f"m3l_tk_qk_k{K}"),
            (_TWO_STEP_CO, f"m3l_tk_{gemm}_k{K}"),
        )
    fns = _kernels(x.device, *names)
    if fns is None:
        return None
    q_rows = (M + rows - 1) // rows * rows if gemm.startswith("hq_") else M
    q = torch.empty(q_rows, K, dtype=torch.float8_e4m3fnuz, device=x.device)
    xs = torch.empty(M, K // 128, dtype=torch.float32, device=x.device)
    args = QuantArgs(x.data_ptr(), q.data_ptr(), xs.data_ptr(), M, 0)
    fns[0].launch((K // 128, (M + 15) // 16), args, stream, block=64)
    args = GemmArgs(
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
    fns[1].launch((N // cols, (M + rows - 1) // rows), args, stream, block=threads)
    return out


def _packed(x, WQ, w_scale, out, M, N, K, tile, stream):
    fns = _kernels(x.device, (_PACK_CO, "fmu_dsr1_o_qpk"), (tile.co, tile.symbol))
    if fns is None:
        return None
    rows = (M + tile.block_m - 1) // tile.block_m * tile.block_m
    q = torch.empty(rows, K, dtype=torch.uint8, device=x.device)
    xs = torch.empty(K // 128, rows, dtype=torch.float32, device=x.device)
    args = QuantArgs(x.data_ptr(), q.data_ptr(), xs.data_ptr(), M, rows)
    fns[0].launch((rows + 3) // 4, args, stream, block=512)
    args = GemmArgs(
        q.data_ptr(),
        xs.data_ptr(),
        1,
        rows,
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        N,
    )
    fns[1].launch(
        (N // tile.block_n, rows // tile.block_m), args, stream, block=tile.threads
    )
    return out


def _tiled(x, WQ, w_scale, x_scale, out, M, N, K, tile, stream):
    rq = next(r for r in (1, 2, 4, 8, 16) if r >= M) if tile.per_m else 16
    name = (
        tile.symbol
        or f"_Z2kpILi16ELi{tile.block_n}ELi{tile.threads // 64}ELi{tile.d}ELi{rq}EEvPKhPKfiiS1_S3_PtiPf"
    )
    names = ((tile.co, name),) + (((tile.qz, "_Z6fmu_qzPKtPhPfii"),) if tile.qz else ())
    fns = _kernels(x.device, *names)
    if fns is None:
        return None
    if tile.qz:
        q = torch.empty(M, K, dtype=torch.uint8, device=x.device)
        x_scale = torch.empty(M, K // 128, dtype=torch.float32, device=x.device)
        args = QuantArgs(x.data_ptr(), q.data_ptr(), x_scale.data_ptr(), M, 0)
        fns[1].launch((M * K // 128 + 3) // 4, args, stream, block=256)
        x = q
    elif x_scale is None and not tile.quant_in_kernel:
        x, x_scale = _per1x128_quant()(x)
    scale = (None, 0, 0) if x_scale is None else (x_scale.data_ptr(), *x_scale.stride())
    args = TiledArgs(
        x.data_ptr(), *scale, WQ.data_ptr(), w_scale.data_ptr(), out.data_ptr(), M, None
    )
    tiles = (N // tile.block_n) * ((M + tile.block_m - 1) // tile.block_m)
    fns[0].launch(8 * ((tiles + 7) // 8), args, stream, block=tile.threads)
    return out


MAX_M = {nk: rows[-1][0] for nk, rows in SHAPES.items()}
for _rows in (SHAPES_TWO_STEP, SHAPES_TILED, SHAPES_TILED_QUANTIZED):
    for _nk, _r in _rows.items():
        MAX_M[_nk] = max(MAX_M.get(_nk, 0), max(r[1] for r in _r))


def try_prebuilt(x, WQ, w_scale, x_scale=None):
    """Return None for fallback; ``x_scale`` marks an ``x`` quantized per 1x128. gfx942
    only, weight and scale as in ``try_smallm_fp8_bs_linear``. Bit-identical for finite
    ``x``; a row that holds a NaN or an Inf may come out all NaN."""
    if not (x.dim() == 2 and WQ.dim() == 2 and x.is_cuda):
        return None
    (M, K), N = x.shape, WQ.shape[0]
    if M > MAX_M.get((N, K), 0):
        return None
    quantized = x_scale is not None
    tile = _find(
        (SHAPES_TILED_QUANTIZED if quantized else SHAPES_TILED).get((N, K), ()), M
    )
    gemm = None if quantized else _find(SHAPES_TWO_STEP.get((N, K), ()), M)
    tiers = () if quantized or gemm else SHAPES.get((N, K), ())
    t = next((t for max_m, t in tiers if 0 < M <= max_m), None)
    if not (
        (tile or gemm or t)
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == (torch.float8_e4m3fnuz if quantized else torch.bfloat16)
        and (
            not quantized
            or (
                x_scale.dtype == torch.float32
                and x_scale.shape == (M, K // 128)
                and (tile.any_scale or x_scale.stride() == (1, M))
                and x_scale.device == x.device
            )
        )
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.shape[1] == K
        and WQ.is_contiguous()
        and WQ.device == x.device
        and w_scale.dtype == torch.float32
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.is_contiguous()
        and w_scale.device == x.device
        and x.device.index == torch.cuda.current_device()
        and not torch.compiler.is_compiling()
    ):
        return None
    stream = torch.cuda.current_stream().cuda_stream
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    if gemm:
        return _two_step(x, WQ, w_scale, out, M, N, K, gemm[2], stream)
    if t:
        return _fused(x, WQ, w_scale, out, M, N, K, t, stream)
    if tile.packed:
        return _packed(x, WQ, w_scale, out, M, N, K, tile, stream)
    return _tiled(x, WQ, w_scale, x_scale, out, M, N, K, tile, stream)
