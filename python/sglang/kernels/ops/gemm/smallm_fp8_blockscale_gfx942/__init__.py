# Modeled on smallm_fp8_blockscale_gfx950.
# The package path, entry name, switch and dtype guards are, on purpose,
# those of https://github.com/sgl-project/sglang/pull/59216.
"""gfx942 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_hip_module,
    check_hip,
    hip_lib,
)
from sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx942.prebuilt import try_prebuilt
from sglang.srt.environ import envs

_SRC = os.path.join(os.path.dirname(__file__), "smallm_fp8_blockscale_gemm.hip")
# (N, K) -> (max M, N tiles/block, waves) for one rank's linears: GLM-5.3 at TP8, then
# MiniMax-M3.1-Flash at TP4 and TP8. Measured on MI300X, the last four rows on MI325X:
# the fastest tiling, and the largest of M = 16, 24, 32, 48, 64 where it is still 1.4x
# the quant + CK GEMM pair; re-measure when either changes.
SHAPES = {
    (2624, 6144): (24, 1, 16),  # fused_qkv_a_proj_with_mqa
    (2048, 2048): (64, 1, 16),  # q_b_proj
    (6144, 2048): (16, 2, 16),  # o_proj
    (4096, 2048): (32, 2, 16),  # DSA indexer wq_b
    (128, 6144): (64, 1, 16),  # DSA indexer wk
    (3072, 6144): (24, 1, 16),  # dense MLP gate_up_proj
    (6144, 1536): (24, 2, 12),  # dense MLP down_proj
    # MiniMax-M3.1-Flash, one TP4 rank; its o_proj is the (6144, 2048) row above
    (2560, 6144): (24, 1, 16),  # fused_qkv_index_proj
    (1536, 6144): (48, 1, 16),  # shared expert gate_up_proj
    (6144, 768): (32, 2, 6),  # shared expert down_proj
    (6144, 3072): (16, 2, 12),  # dense MLP and DSpark draft down_proj
    (2304, 6144): (32, 1, 16),  # DSpark draft qkv_proj
    # MiniMax-M3.1-Flash, one TP8 rank; its fused_qkv_index_proj is the (1536, 6144) row
    # above, its dense and DSpark draft MLPs the (3072, 6144) and (6144, 1536) ones
    (1280, 6144): (64, 1, 16),  # DSpark draft qkv_proj
    (768, 6144): (64, 1, 16),  # shared expert gate_up_proj
    (6144, 1024): (48, 2, 8),  # o_proj; fastest up to M = 16, 4 tiles from M = 24
    (6144, 384): (64, 2, 3),  # shared expert down_proj
}
_mod = None
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "lda")
    ]


def _config(M, N, K):
    max_m, *cfg = SHAPES.get((N, K), (0,))
    return cfg if 0 < M <= max_m else None


def _disable(reason):
    global _mod
    _mod = False
    logger.warning("smallm_fp8_bs disabled: %s", reason)


def try_smallm_fp8_bs_linear(x, WQ, w_scale, x_scale=None):
    """Run the fused kernel, or return None for fallback.

    Covers gfx942 only, the (N, K) of SHAPES up to their max M rows: a bf16 ``x``, an
    e4m3fnuz weight in aiter's ``shuffle_weight(W, (16, 16))`` layout and fp32 128x128
    block scales of ceil(N / 128) rows. The output has the bits of
    ``aiter_per1x128_quant`` + ``gemm_a8w8_blockscale_bpreshuffle``, NaN and Inf in
    ``x`` included; a signaling NaN is skipped in the amax as AITER d02f9d058 and
    later do (older AITER restarts the amax there). Rejects every other dtype
    and scale layout, a strided or unaligned operand, and torch.compile tracing.
    Other shapes, and an ``x`` quantized with its ``x_scale``, go to ``try_prebuilt``,
    which promises these bits for finite ``x`` only.
    """
    global _mod
    (M, K), N = x.shape, WQ.shape[0]
    if x_scale is not None or (N, K) not in SHAPES:
        return try_prebuilt(x, WQ, w_scale, x_scale)
    cfg = _config(M, N, K)
    if not (
        _mod is not False
        and cfg is not None
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.shape[1] == K
        and WQ.is_contiguous()
        and WQ.data_ptr() % 16 == 0
        and w_scale.dtype == torch.float32
        # ceil: a layer fused from two checkpoint matrices can end on a partial block
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    # x layout of 4, 8 or 16 rows per block; M > 16 takes one block row per 16 rows
    key = (4 if M <= 4 else 8 if M <= 8 else 16, cfg[0], K, cfg[1])
    fn = _fns.get(key)
    if fn is None:
        try:
            if _mod is None:
                hip = current_arch().hip
                if hip is None or hip.gcn_arch != "gfx942":
                    _disable("not a gfx942 device")
                    return None
                _mod = build_hip_module(_SRC, "sglang_smallm_fp8_bs_", "gfx942")
            name = "smallm_fp8_bs_r{}_n{}_k{}_w{}".format(*key)
            fn = _fns[key] = HipKernel(_mod, name).fn
        except subprocess.CalledProcessError as e:
            _disable(f"hipcc failed: {e.stderr}")
            return None
        except (OSError, RuntimeError) as e:
            _disable(e)
            return None
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(*(t.data_ptr() for t in (x, WQ, w_scale, out)), M, N, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid_x, grid_y, block = N // (16 * key[1]), (M + 15) // 16, 64 * key[3]
    rc = hip_lib().hipModuleLaunchKernel(
        fn, grid_x, grid_y, 1, block, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "launch")
    return out
