"""gfx942 small-M FP8 block-scale GEMM with fused activation quant."""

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
    (4096, 1): ("smallm_fp8_bs_gfx942_k4096.co", "m3l_fx_o16_sh", 1024),
    (4096, 2): ("smallm_fp8_bs_gfx942_k4096_t2.co", "m3l_fx_o16_t2_sh", 1024),
    (3072, 1): ("smallm_fp8_bs_gfx942_k3072.co", "m3l_fx_k3072_sh", 768),
    (1536, 1): ("smallm_fp8_bs_gfx942_k1536.co", "m3l_fx_k1536_sh", 768),
}
# (N, K) -> (max M, tiles per workgroup); bit-identical and faster on MI300X
SHAPES = {
    (4096, 4096): (16, 1),
    (2048, 4096): (16, 1),
    (4096, 1536): (16, 1),
    (4096, 3072): (16, 1),
    (6144, 4096): (16, 2),
}
Tile = collections.namedtuple(
    "Tile",
    "min_m max_m co block_n threads d quant_in_kernel per_m symbol block_m qz",
    defaults=(None, 16, None),
)
SHAPES_TILED = {
    (7168, 2048): (
        Tile(1, 16, "smallm_fp8_bs_gfx942_n7168_k2048_q.co", 32, 512, 2, True, True),
        Tile(17, 64, "smallm_fp8_bs_gfx942_n7168_k2048.co", 16, 256, 2, False, False),
    ),
    (3072, 1536): (
        Tile(1, 16, "smallm_fp8_bs_gfx942_n3072_k1536_q.co", 16, 768, 1, True, True),
        Tile(
            17, 32, "smallm_fp8_bs_gfx942_n3072_k1536_q_m32.co", 32, 768, 1, True, False
        ),
        Tile(33, 128, "smallm_fp8_bs_gfx942_n3072_k1536.co", 16, 256, 2, False, False),
    ),
    (2112, 7168): (
        Tile(
            17, 32, "smallm_fp8_bs_gfx942_n2112_k7168_m32.co", 16, 512, 2, False, False
        ),
        Tile(
            33,
            128,
            "smallm_fp8_bs_gfx942_n2112_k7168_m128.co",
            32,
            512,
            2,
            False,
            False,
        ),
        Tile(
            129,
            256,
            "smallm_fp8_bs_gfx942_n2112_k7168_m256.co",
            16,
            256,
            2,
            False,
            False,
        ),
    ),
    (2560, 4096): (
        Tile(1, 8, "smallm_fp8_bs_gfx942_n2560_k4096_q.co", 16, 512, 4, True, True),
        Tile(
            9, 16, "smallm_fp8_bs_gfx942_n2560_k4096_q_m16.co", 16, 512, 2, True, False
        ),
        Tile(
            17, 32, "smallm_fp8_bs_gfx942_n2560_k4096_m32.co", 32, 512, 2, False, False
        ),
        Tile(
            33,
            112,
            "smallm_fp8_bs_gfx942_n2560_k4096_m112.co",
            64,
            128,
            0,
            False,
            False,
            "fmu_x16",
            16,
            "smallm_fp8_bs_gfx942_n2560_k4096.co",
        ),
        Tile(
            113,
            224,
            "smallm_fp8_bs_gfx942_n2560_k4096_m224.co",
            64,
            128,
            0,
            False,
            False,
            "fmu_x16",
            32,
            "smallm_fp8_bs_gfx942_n2560_k4096.co",
        ),
        Tile(
            225,
            256,
            "smallm_fp8_bs_gfx942_n2560_k4096_m256.co",
            128,
            256,
            0,
            False,
            False,
            "fmu_x16",
            32,
            "smallm_fp8_bs_gfx942_n2560_k4096.co",
        ),
    ),
    (4096, 1024): (
        Tile(1, 4, "smallm_fp8_bs_gfx942_n4096_k1024_q.co", 32, 512, 1, True, True),
        Tile(
            5, 16, "smallm_fp8_bs_gfx942_n4096_k1024_q_m16.co", 16, 512, 1, True, True
        ),
        Tile(17, 32, "smallm_fp8_bs_gfx942_n4096_k1024_q.co", 32, 512, 1, True, False),
        Tile(
            33, 64, "smallm_fp8_bs_gfx942_n4096_k1024_q_m64.co", 64, 256, 2, True, False
        ),
        Tile(
            65,
            240,
            "smallm_fp8_bs_gfx942_n4096_k1024_m240.co",
            128,
            256,
            0,
            True,
            False,
            "fmu_x16",
            16,
        ),
        Tile(
            241,
            256,
            "smallm_fp8_bs_gfx942_n4096_k1024_m256.co",
            128,
            256,
            0,
            True,
            False,
            "fmu_x16",
            32,
        ),
    ),
}
MAX_M = 256
_mods = {}
_fns = {}
_slots = {}
_slot_next = {}
logger = logging.getLogger(__name__)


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


class QuantArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("xs", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("unused", ctypes.c_int32),
    ]


class TiledArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("xs", ctypes.c_void_p),
        ("xs_row", ctypes.c_int32),
        ("xs_col", ctypes.c_int32),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("unused", ctypes.c_void_p),
    ]


@functools.cache
def _per1x128_quant():
    import aiter

    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    return functools.partial(quant, quant_dtype=aiter.dtypes.fp8, transpose_scale=False)


def _quant_slot(K, device):
    slots = _slots.get((K, device))
    if slots is None:
        slots = _slots[K, device] = [
            (
                torch.empty(MAX_M, K, dtype=torch.uint8, device=device),
                torch.empty(MAX_M, K // 128, dtype=torch.float32, device=device),
            )
            for _ in range(4)
        ]
        _slot_next[K, device] = 0
    i = _slot_next[K, device]
    _slot_next[K, device] = (i + 1) % 4
    return slots[i]


def _kernel(key, co, name, device):
    fn = _fns.get(key)
    if fn is None:
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                _fns[key] = False
                return None
            mod = _mods.get(co)
            if mod is None:
                mod = ctypes.c_void_p()
                path = os.path.join(_DIR, co).encode()
                check_hip(
                    hip_lib().hipModuleLoad(ctypes.byref(mod), path), "hipModuleLoad"
                )
                _mods[co] = mod
            fn = _fns[key] = HipKernel(mod, name)
        except (OSError, RuntimeError) as e:
            _fns[key] = False
            logger.warning("smallm_fp8_bs_gfx942 %s disabled: %s", key, e)
            return None
    return fn or None


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel on a preshuffled weight, or return None for fallback."""
    if not (x.dim() == 2 and WQ.dim() == 2 and x.is_cuda):
        return None
    (M, K), N = x.shape, WQ.shape[0]
    max_m, t = SHAPES.get((N, K), (0, 1))
    tiles = SHAPES_TILED.get((N, K), ())
    tile = next((e for e in tiles if e.min_m <= M <= e.max_m), None)
    if not (
        0 < M
        and (M <= max_m or tile is not None)
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) == K
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.is_contiguous()
        and WQ.shape[1] == K
        and WQ.device == x.device
        and w_scale.device == x.device
        and w_scale.dtype == torch.float32
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    stream = torch.cuda.current_stream().cuda_stream
    if tile is None:
        co, name, block = KERNELS[K, t]
        fn = _kernel((K, t), co, name, x.device)
        if fn is None:
            return None
        out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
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
        fn.launch(N // (16 * t), args, stream, block=block)
        return out
    rq = next(r for r in (1, 2, 4, 8, 16) if r >= M) if tile.per_m else 16
    p = tile.threads // 64
    name = (
        tile.symbol
        or f"_Z2kpILi16ELi{tile.block_n}ELi{p}ELi{tile.d}ELi{rq}EEvPKhPKfiiS1_S3_PtiPf"
    )
    fn = _kernel((tile.co, rq), tile.co, name, x.device)
    qz = tile.qz and _kernel((tile.qz, "qz"), tile.qz, "_Z6fmu_qzPKtPhPfii", x.device)
    if fn is None or (tile.qz and qz is None):
        return None
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    if tile.quant_in_kernel:
        a, xs, xs_row, xs_col = x, None, 0, 0
    elif tile.qz:
        a, xs = _quant_slot(K, x.device)
        qargs = QuantArgs(x.data_ptr(), a.data_ptr(), xs.data_ptr(), M, 0)
        qz.launch((M * K // 128 + 3) // 4, qargs, stream, block=256)
        xs_row, xs_col = xs.stride(0), xs.stride(1)
        xs = xs.data_ptr()
    else:
        a, xs = _per1x128_quant()(x)
        xs_row, xs_col = xs.stride(0), xs.stride(1)
        xs = xs.data_ptr()
    args = TiledArgs(
        a.data_ptr(),
        xs,
        xs_row,
        xs_col,
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        None,
    )
    nt = (N // tile.block_n) * ((M + tile.block_m - 1) // tile.block_m)
    fn.launch(8 * ((nt + 7) // 8), args, stream, block=tile.threads)
    return out
