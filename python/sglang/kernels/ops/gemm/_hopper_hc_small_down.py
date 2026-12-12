# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 HC down/SiLU, derived from vLLM's Hopper skinny GEMM."""

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream


class HcDownSmallM:
    """BF16(8192→256) with FP32 reduction and SiLU before BF16 rounding."""

    def __init__(self, rows: int, outputs_per_block: int, k_unroll: int):
        self.rows = rows
        self.outputs_per_block = outputs_per_block
        self.k_unroll = k_unroll

    @cute.jit
    def __call__(
        self, x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, stream: CUstream
    ):
        copy_x = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_w = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.hc_down_small_kernel(x, w, out, copy_x, copy_w).launch(
            grid=[256 // self.outputs_per_block, 1, 1],
            block=[256, 1, 1],
            smem=self.rows * self.outputs_per_block * 8 * 4,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def hc_down_small_kernel(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        out: cute.Tensor,
        copy_x: cute.CopyAtom,
        copy_w: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        rows: cutlass.Constexpr = self.rows
        opb: cutlass.Constexpr = self.outputs_per_block
        acc = cute.make_rmem_tensor(
            cute.make_layout((rows, opb), stride=(opb, 1)), cutlass.Float32
        )
        acc.fill(0.0)
        x_vec = cute.logical_divide(x, (None, 8))
        w_vec = cute.logical_divide(w, (None, 8))
        tx = cute.logical_divide(x_vec, (None, (None, 256)))[None, (None, (tid, None))]
        tw = cute.logical_divide(w_vec, (None, (None, 256)))
        xr = cute.make_rmem_tensor(
            cute.make_layout((rows, 8), stride=(8, 1)), cutlass.BFloat16
        )
        wr = cute.make_rmem_tensor(
            cute.make_layout((opb, 8), stride=(8, 1)), cutlass.BFloat16
        )
        for tile in cutlass.range(4, unroll=self.k_unroll):
            for mi in cutlass.range_constexpr(rows):
                cute.copy(copy_x, tx[mi, None, tile], xr[mi, None])
            for ni in cutlass.range_constexpr(opb):
                cute.copy(
                    copy_w,
                    tw[block * opb + ni, (None, (tid, None))][None, tile],
                    wr[ni, None],
                )
            for vi in cutlass.range_constexpr(8):
                for mi in cutlass.range_constexpr(rows):
                    for ni in cutlass.range_constexpr(opb):
                        acc[mi, ni] += xr[mi, vi].to(cutlass.Float32) * wr[ni, vi].to(
                            cutlass.Float32
                        )
        for mi in cutlass.range_constexpr(rows):
            for ni in cutlass.range_constexpr(opb):
                acc[mi, ni] = cute.arch.warp_reduction_sum(acc[mi, ni])
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((rows, opb, 8), stride=(opb * 8, 8, 1)),
            byte_alignment=16,
        )
        with cute.arch.elect_one():
            for mi in cutlass.range_constexpr(rows):
                for ni in cutlass.range_constexpr(opb):
                    partials[mi, ni, warp] = acc[mi, ni]
        cute.arch.sync_threads()
        if tid == 0:
            for mi in cutlass.range_constexpr(rows):
                for ni in cutlass.range_constexpr(opb):
                    total = (
                        partials[mi, ni, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            init_val=cutlass.Float32(0.0),
                            reduction_profile=0,
                        )
                    )
                    value = cutlass.Float32(total) * 0.25
                    activated = value * cute.math.rcp(
                        1.0 + cute.math.exp(-value), approx=True
                    )
                    out[mi, block * opb + ni] = activated.to(cutlass.BFloat16)
