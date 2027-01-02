"""gfx942 fused MoE for GLM-5.3-Flash fp8 experts at decode batch sizes; same tensors as aiter.fused_moe."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(__file__), "smallm_moe_gfx942.co")
HIDDEN, INTER, TOPK, LIMIT = 4096, 2048, 8, 10.0
EXPERTS = (72,)
# Between 9 and 32 tokens the gain is under 10%, so those stay with aiter.
TOKENS = (*range(1, 9), *range(33, 129))
SPLIT = 8
_NAMES = ("glm_moe_k1", "glm_moe_k2", "glm_moe_p0", "glm_moe_p1", "glm_moe_p2")
_kernels = {}
logger = logging.getLogger(__name__)


def _args(ptrs, ints):
    class Args(ctypes.Structure):
        _fields_ = [(f"p{i}", ctypes.c_void_p) for i in range(len(ptrs))] + [
            (f"i{i}", ctypes.c_int32) for i in range(len(ints))
        ]

    return Args(*ptrs, *ints)


def _get(device):
    if device.index not in _kernels:
        _kernels[device.index] = None
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName
            if arch.split(":")[0] == "gfx942":
                mod = ctypes.c_void_p()
                check_hip(
                    hip_lib().hipModuleLoad(ctypes.byref(mod), _CO.encode()),
                    "hipModuleLoad",
                )
                _kernels[device.index] = tuple(HipKernel(mod, n) for n in _NAMES)
        except (OSError, RuntimeError) as e:
            logger.warning("smallm_moe_gfx942 disabled: %s", e)
    return _kernels[device.index]


def _is(t, shape, dtype):
    return tuple(t.shape) == shape and t.dtype == dtype and t.is_contiguous()


def try_smallm_moe_gfx942(
    x, w13, w2, topk_weights, topk_ids, w13_scale, w2_scale, first_expert, limit
):
    T, E = x.shape[0], w13.shape[0]
    fp8, f32 = torch.float8_e4m3fnuz, torch.float32
    if not (
        envs.SGLANG_ROCM_SMALLM_MOE_GFX942.get()
        and T in TOKENS
        and E in EXPERTS
        and limit == LIMIT
        and _is(x, (T, HIDDEN), torch.bfloat16)
        and _is(topk_ids, (T, TOPK), torch.int32)
        and _is(topk_weights, (T, TOPK), f32)
        and _is(w13, (E, 2 * INTER, HIDDEN), fp8)
        and _is(w2, (E, HIDDEN, INTER), fp8)
        and w13_scale is not None
        and w2_scale is not None
        and _is(w13_scale, (E, 2 * INTER // 128, HIDDEN // 128), f32)
        and _is(w2_scale, (E, HIDDEN // 128, INTER // 128), f32)
        and getattr(w13, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False)
        and not torch.compiler.is_compiling()
    ):
        return None
    kernels = _get(x.device)
    if kernels is None:
        return None
    out = x.new_empty(T, HIDDEN)
    stream, ints = torch.cuda.current_stream().cuda_stream, (T, first_expert, E)
    px, pids, ptw, pw13, ps13, pw2, ps2, pout = (
        t.data_ptr()
        for t in (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, out)
    )
    if T <= SPLIT:
        act = x.new_empty(T * TOPK, INTER)
        k1, k2 = kernels[:2]
        k1.launch(304, _args((px, pids, pw13, ps13, act.data_ptr()), ints), stream)
        k2.launch(256, _args((act.data_ptr(), pids, ptw, pw2, ps2, pout), ints), stream)
        return out
    # An expert with more than 16 tokens takes several rows of the table.
    rows = min(E, T * TOPK) + T * TOPK // 16
    sizes = (
        T * TOPK * INTER * 2,
        T * HIDDEN,
        T * 128,
        64,
        rows * 32,
        T * TOPK * 8,
    )
    work = torch.empty(sum(sizes), dtype=torch.uint8, device=x.device)
    ptrs, p = [], work.data_ptr()
    for size in sizes:
        ptrs.append(p)
        p += size
    act, xq, xs, num, table, pairs = ptrs
    p0, p1, p2 = kernels[2:]
    p0.launch(T + 1, _args((px, pids, ptw, xq, xs, num, table, pairs), ints), stream)
    p1.launch(304, _args((xq, xs, num, table, pw13, ps13, act), ()), stream)
    p2.launch(256, _args((act, num, table, pairs, pw2, ps2, pout), (T,)), stream)
    return out
