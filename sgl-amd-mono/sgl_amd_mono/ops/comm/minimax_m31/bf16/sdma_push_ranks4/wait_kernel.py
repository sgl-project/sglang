# SPDX-License-Identifier: Apache-2.0
"""Single-wave FlyDSL 3-peer 64-bit flag wait replacing 3 sequential hipStreamWaitValue64 CP packets."""

import functools
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T


def _gptr64(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8),
        fx.Int64(addr),
    )


def _load_u64_sys(addr):
    return fx.Int64(
        _llvm.LoadOp(
            T.i64,
            _gptr64(addr).llvm_ptr,
            alignment=8,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="",
        ).result
    )


@functools.cache
def compile_wait3_u64_gte():
    """1-wave (64-thread) kernel: lanes 0, 1, 2 spin on f0, f1, f2 >= seq (non-RMW system load) + acquire fence."""

    @flyc.kernel(name="sdma_wait3_u64_gte_v36", known_block_size=[64, 1, 1])
    def kernel(
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
    ):
        lane = fx.thread_idx.x
        if lane < 3:
            fa = (lane == 0).select(arg_f0, (lane == 1).select(arg_f1, arg_f2))
            v = _load_u64_sys(fa)
            while v < i64_seq:
                fx.rocdl.s_sleep(1)
                v = _load_u64_sys(fa)
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="")

    @flyc.jit
    def launch_wait3_u64_gte(
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(arg_f0, arg_f1, arg_f2, i64_seq).launch(
            grid=(1, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    return launch_wait3_u64_gte
