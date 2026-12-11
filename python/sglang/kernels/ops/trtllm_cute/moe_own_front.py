"""L44: pre-dispatch front over a rank's own rows (DEP8 a2a path), from TRT's MoeRouteFrontKernel (lean form).
One launch: top-k + renormalize from BF16 router logits (route warps, same bits as TRT), ids / FP32 weights out
(rows at or past *ntnp: id -1, weight 0), and NVFP4 quantization of the rows (quant CTAs, bitwise our
fp4_quantize with a linear scale layout). No window tables, no cluster exchange.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, const_expr

from .moe_decode_front import _gdc_launch, _gdc_wait, _SmemAllocator, _smem_addr
from .moe_route_front import MoeRouteFrontKernel, _ld_b32
from .moe_decode_front import _sel_lt, _st_b32


class OwnRowsFront(MoeRouteFrontKernel):
    def __init__(self, *, num_rows, k_extent, num_experts, top_k, a_stride, use_pdl=True, quant_clusters=7,
                 threads=1024, cluster=8):
        super().__init__(num_rows=num_rows, k_extent=k_extent, num_experts=num_experts, top_k=top_k, num_local=64,
                         tile=8, a_stride=a_stride, use_pdl=use_pdl, quant_clusters=quant_clusters, threads=threads,
                         cluster=cluster, lean=True)

    @cute.jit
    def __call__(self, logits_ptr: Int64, x_ptr: Int64, gs_ptr: Int64, xq_ptr: Int64, xsf_ptr: Int64,
                 ids_ptr: Int64, wf_ptr: Int64, ntnp_ptr: Int64, stream) -> None:
        self.kernel(logits_ptr, x_ptr, gs_ptr, xq_ptr, xsf_ptr, ids_ptr, wf_ptr, ntnp_ptr).launch(
            grid=[self.ctas, 1, 1], block=[self.threads, 1, 1], smem=self.smem_words * 4, stream=stream,
            use_pdl=self.use_pdl, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, logits_ptr: Int64, x_ptr: Int64, gs_ptr: Int64, xq_ptr: Int64, xsf_ptr: Int64,
               ids_ptr: Int64, wf_ptr: Int64, ntnp_ptr: Int64) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            _gdc_launch()
        smem = _SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout((self.smem_words,)), byte_alignment=16)
        base = _smem_addr(buf.iterator)
        if bidx < self.cluster:
            self._own_route_cta(logits_ptr, ids_ptr, wf_ptr, ntnp_ptr, base, bidx, tidx)
        else:
            self._quant_cta(x_ptr, gs_ptr, xq_ptr, xsf_ptr, bidx - self.cluster, tidx)

    @cute.jit
    def _own_route_cta(self, logits_ptr: Int64, ids_ptr: Int64, wf_ptr: Int64, ntnp_ptr: Int64, base: Int32, c,
                       tidx) -> None:
        top_k: cutlass.Constexpr = self.top_k
        tpc: cutlass.Constexpr = self.tpc
        warp = tidx // 32
        lane = tidx % 32
        smask = base + Int32(self.o_mask * 4)
        spick = base + Int32(self.o_pick * 4)
        t_first = c * tpc
        n_tok = cutlass.min(Int32(tpc), Int32(self.num_rows) - t_first)
        if const_expr(self.use_pdl):
            _gdc_wait()
        if warp < n_tok:
            # window [0, 64) bookkeeping in shared memory is unused here
            sel, w = self._route_warp_fast(logits_ptr, Int32(0), smask, spick, t_first, warp, lane)
            nv = _ld_b32(ntnp_ptr)
            if lane < top_k:
                tok = t_first + warp
                o = Int64(tok) * Int64(top_k) + Int64(lane)
                _st_b32(ids_ptr + o * Int64(4), _sel_lt(tok, nv, sel, Int32(-1)))
                _st_b32(wf_ptr + o * Int64(4), _sel_lt(tok, nv, (w & Int32(0xFFFF)) << Int32(16), Int32(0)))
