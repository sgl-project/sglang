# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B SM90 small-row HC: FP32 down/SiLU and warp-MMA up/mix."""

from functools import lru_cache

import torch

# H20 cold-cache complete-chain measurements; M16 loses to persistent HC.
_PLANS = {
    1: (2, 2),
    2: (1, 2),
    4: (2, 2),
    8: (2, 1),
}


def _stream():
    from cuda.bindings.driver import CUstream

    return CUstream(torch.cuda.current_stream().cuda_stream)


def hc_small_supported(x, down, up):
    if (
        x.ndim != 2
        or x.shape[1] != 8192
        or x.shape[0] not in _PLANS
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or down.shape != (256, 8192)
        or up.shape != (8192, 256)
        or not all(
            t.is_contiguous()
            and t.data_ptr() % 16 == 0
            and t.device == x.device
            and t.dtype == x.dtype
            for t in (x, down, up)
        )
    ):
        return False
    from sglang.kernels.arch import current_arch

    return current_arch().is_sm(9)


@lru_cache(maxsize=None)
def _down(rows):
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_tensor

    from sglang.kernels.ops.gemm._hopper_hc_small_down import HcDownSmallM

    opb, unroll = _PLANS[rows]
    x = make_fake_tensor(cutlass.BFloat16, (rows, 8192), divisibility=8)
    w = make_fake_tensor(cutlass.BFloat16, (256, 8192), divisibility=8)
    out = make_fake_tensor(cutlass.BFloat16, (rows, 256), divisibility=8)
    kernel = HcDownSmallM(rows, opb, unroll)
    return cute.compile(
        kernel,
        x,
        w,
        out,
        _stream(),
        options="--enable-tvm-ffi --ptxas-options -maxrregcount=64",
    )


@lru_cache(maxsize=None)
def _up():
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_tensor

    from sglang.kernels.ops.gemm._hopper_hc_small_up import HcUpGateMixSmallM

    rows = cute.sym_int()
    low = make_fake_tensor(cutlass.BFloat16, (rows, 256), divisibility=8)
    x = make_fake_tensor(cutlass.BFloat16, (rows, 8192), divisibility=1)
    w = make_fake_tensor(cutlass.BFloat16, (8192, 256), divisibility=8)
    out = make_fake_tensor(cutlass.BFloat16, (rows, 2048), divisibility=8)
    kernel = HcUpGateMixSmallM(2048, 256, 1, use_pdl=False)
    return cute.compile(kernel, low, x, w, out, _stream(), options="--enable-tvm-ffi")


def hc_small_mix(x, down, up):
    if not hc_small_supported(x, down, up):
        raise ValueError("Unsupported Qwen4 SM90 HC tensors")
    rows = x.shape[0]
    low = torch.empty((rows, 256), device=x.device, dtype=x.dtype)
    out = torch.empty((rows, 2048), device=x.device, dtype=x.dtype)
    _down(rows)(x, down, low, _stream())
    _up()(low, x, up, out, _stream())
    return out
