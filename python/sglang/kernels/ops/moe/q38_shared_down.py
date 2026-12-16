"""Shared-expert act_and_mul + down projection in one kernel (decode, 1-16 rows; default off).

SGLANG_Q38_SHARED_DOWN_ACT=1: ``Qwen2MoeMLP.forward`` runs gate_up as before, then this kernel instead of the stock
pair act_and_mul (JIT, one CTA at TEP4) + down GEMM (cuBLAS sm80 tensor-op kernel, no PDL). At TEP4 B1 the pair
takes ~5.8 us after gate_up ends (act 1.8, launch gap 0.3, down 3.7) and becomes the critical path once the routed
FC chain gets PDL (MOEC1 / TOPX1 pdlep).

* PDL: each warp loads its 16 weight rows (A fragments) before ``griddepcontrol.wait``; the kernel triggers its
  dependents at its start (they still wait for its completion before reading).
* Act: every CTA computes silu(gate) * up for all rows with act_and_mul's fast-math instruction sequence
  (sm107_shared_expert_act.SILU_MUL_PTX) and one RN rounding to BF16, into shared memory (rows padded to 8).
* Down: per warp 16 output columns x 8 rows per ``mma.sync.m16n8k16`` (BF16 in, FP32 accumulate), K in 16-wide
  steps in order, then one RN rounding to BF16: the instruction and K order of cuBLAS's sm80 tensor-op kernel.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

_WARPS = int(os.environ.get("SGLANG_Q38_SHARED_DOWN_WARPS", "4"))
_PAD = 8  # smem row pad (elements): row stride 168 BF16 = 84 words, conflict-free B-fragment loads
_compiled: dict = {}
_logged: set = set()


def _build():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, const_expr
    from cutlass.cutlass_dsl import T, dsl_user_op

    from sglang.kernels.ops.trtllm_cute.moe_decode_front import (
        _SmemAllocator,
        _asm,
        _gdc_launch,
        _gdc_wait,
        _i32,
        _i64,
        _ld_shared,
        _smem_addr,
        _struct,
        _unpack,
    )
    from cutlass._mlir.dialects import llvm

    def _f(x, loc=None, ip=None):
        return Float32(x).ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def ldg_nc(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.nc.b32 $0, [$1];", "=r,l", loc=loc, ip=ip))

    @dsl_user_op
    def ldg_v4(addr: Int64, *, loc=None, ip=None):
        out = _asm(_struct(4), [_i64(addr, loc, ip)], "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                   "=r,=r,=r,=r,l,~{memory}", loc=loc, ip=ip)
        return _unpack(out, 4, loc, ip)

    @dsl_user_op
    def sts_v4(addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> None:
        _asm(None, [_i32(addr, loc, ip), _i32(w0, loc, ip), _i32(w1, loc, ip), _i32(w2, loc, ip), _i32(w3, loc, ip)],
             "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def silu_mul2(g: Int32, u: Int32, *, loc=None, ip=None) -> Int32:
        # act_and_mul under --use_fast_math per element (sm107_shared_expert_act.SILU_MUL_PTX), RN to BF16.
        one = (
            "mul.ftz.f32 t, {g}, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, t;\n\tadd.ftz.f32 d, e, 0f3F800000;\n\t"
            "div.approx.ftz.f32 s, {g}, d;\n\tmul.ftz.f32 {r}, s, {u};\n\t"
        )
        text = (
            "{\n\t.reg .f32 g0, g1, u0, u1, t, e, d, s, r0, r1;\n\t.reg .b32 x;\n\t"
            "shl.b32 x, $1, 16;\n\tmov.b32 g0, x;\n\tand.b32 x, $1, 0xFFFF0000;\n\tmov.b32 g1, x;\n\t"
            "shl.b32 x, $2, 16;\n\tmov.b32 u0, x;\n\tand.b32 x, $2, 0xFFFF0000;\n\tmov.b32 u1, x;\n\t"
            + one.format(g="g0", u="u0", r="r0")
            + one.format(g="g1", u="u1", r="r1")
            + "cvt.rn.bf16x2.f32 $0, r1, r0;\n\t}"
        )
        return Int32(_asm(T.i32(), [_i32(g, loc, ip), _i32(u, loc, ip)], text, "=r,r,r", loc=loc, ip=ip))

    @dsl_user_op
    def mma(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
        out = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [_i32(a0, loc, ip), _i32(a1, loc, ip), _i32(a2, loc, ip), _i32(a3, loc, ip), _i32(b0, loc, ip),
             _i32(b1, loc, ip), _f(c0, loc, ip), _f(c1, loc, ip), _f(c2, loc, ip), _f(c3, loc, ip)],
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
            "{$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", side_effects=False, loc=loc, ip=ip)
        return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def stg_bf16(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
        _asm(None, [_i64(addr, loc, ip), _f(v, loc, ip)],
             "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}", "l,f,~{memory}",
             loc=loc, ip=ip)

    class SharedDownActKernel:
        """out[M, H] = act(gu[M, 2I]) @ w[H, I]^T, act = silu(gate) * up (BF16), M <= 16."""

        def __init__(self, *, rows: int, inter: int, hidden: int, warps: int, use_pdl: bool) -> None:
            if not 1 <= rows <= 16 or inter % 16 or hidden % (16 * warps):
                raise ValueError((rows, inter, hidden, warps))
            self.rows, self.inter, self.hidden, self.warps, self.use_pdl = rows, inter, hidden, warps, use_pdl
            self.ntiles = (rows + 7) // 8
            self.np = 8 * self.ntiles
            self.ks = inter // 16
            self.stride = inter + _PAD
            self.vpr = inter // 8
            self.threads = 32 * warps
            self.ctas = hidden // (16 * warps)
            self.smem_words = self.np * self.stride // 2

        @cute.jit
        def __call__(self, gu: Int64, w: Int64, out: Int64, stream) -> None:
            self.kernel(gu, w, out).launch(grid=[self.ctas, 1, 1], block=[self.threads, 1, 1],
                                           smem=self.smem_words * 4 + 64, stream=stream, use_pdl=self.use_pdl)

        @cute.kernel
        def kernel(self, gu: Int64, w: Int64, out: Int64) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            rows: cutlass.Constexpr = self.rows
            inter: cutlass.Constexpr = self.inter
            hidden: cutlass.Constexpr = self.hidden
            stride: cutlass.Constexpr = self.stride
            vpr: cutlass.Constexpr = self.vpr
            ks: cutlass.Constexpr = self.ks
            smem = _SmemAllocator()
            s_act = smem.allocate_tensor(Int32, cute.make_layout((self.smem_words,)), byte_alignment=16)
            base = _smem_addr(s_act.iterator)
            warp = tidx // 32
            lane = tidx % 32
            g = lane // 4
            t = lane % 4
            n0 = (bidx * self.warps + warp) * 16

            # (1) A fragments of this warp's 16 weight rows (static): before the wait.
            a = cute.make_rmem_tensor(cute.make_layout((4 * ks,)), Int32)
            r0 = w + Int64(n0 + g) * Int64(inter * 2) + Int64(t * 4)
            r1 = r0 + Int64(8 * inter * 2)
            for s in cutlass.range_constexpr(ks):
                a[4 * s] = ldg_nc(r0 + Int64(s * 32))
                a[4 * s + 1] = ldg_nc(r1 + Int64(s * 32))
                a[4 * s + 2] = ldg_nc(r0 + Int64(s * 32 + 16))
                a[4 * s + 3] = ldg_nc(r1 + Int64(s * 32 + 16))
            if const_expr(rows < self.np):  # padded B rows are zero
                zero = Int32(0)
                for idx in cutlass.range(tidx, (self.np - rows) * vpr, self.threads):
                    m = Int32(rows) + idx // vpr
                    j = idx % vpr
                    sts_v4(base + (m * stride + j * 8) * 2, zero, zero, zero, zero)
            if const_expr(self.use_pdl):
                _gdc_launch()
                _gdc_wait()

            # (2) act rows into shared memory
            for idx in cutlass.range(tidx, rows * vpr, self.threads):
                m = idx // vpr
                j = idx % vpr
                src = gu + (Int64(m) * Int64(2 * inter) + Int64(j * 8)) * Int64(2)
                g0, g1, g2, g3 = ldg_v4(src)
                u0, u1, u2, u3 = ldg_v4(src + Int64(inter * 2))
                sts_v4(base + (m * stride + j * 8) * 2, silu_mul2(g0, u0), silu_mul2(g1, u1), silu_mul2(g2, u2),
                       silu_mul2(g3, u3))
            cute.arch.sync_threads()

            # (3) per 8-row tile: K steps in order, then RN to BF16
            for nt in cutlass.range_constexpr(self.ntiles):
                brow = base + ((nt * 8 + g) * stride + t * 2) * 2
                c0 = Float32(0.0)
                c1 = Float32(0.0)
                c2 = Float32(0.0)
                c3 = Float32(0.0)
                for s in cutlass.range_constexpr(ks):
                    b0 = _ld_shared(brow + s * 32)
                    b1 = _ld_shared(brow + s * 32 + 16)
                    c0, c1, c2, c3 = mma(c0, c1, c2, c3, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], b0, b1)
                m0 = nt * 8 + t * 2
                o0 = out + (Int64(m0) * Int64(hidden) + Int64(n0 + g)) * Int64(2)
                if m0 < rows:
                    stg_bf16(o0, c0)
                    stg_bf16(o0 + Int64(16), c2)
                if m0 + 1 < rows:
                    stg_bf16(o0 + Int64(hidden * 2), c1)
                    stg_bf16(o0 + Int64(hidden * 2 + 16), c3)

    return SharedDownActKernel


_KERNEL = None


def _compile(rows: int, inter: int, hidden: int, warps: int, device: torch.device):
    global _KERNEL
    key = (device.index, rows, inter, hidden, warps)
    fn = _compiled.get(key)
    if fn is not None or key in _compiled:
        return fn
    if torch.cuda.is_current_stream_capturing():
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    if _KERNEL is None:
        _KERNEL = _build()
    kern = _KERNEL(rows=rows, inter=inter, hidden=hidden, warps=warps, use_pdl=True)
    z = cutlass.Int64(0)
    with torch.cuda.device(device):
        fn = cute.compile(kern, z, z, z, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    _compiled[key] = fn
    return fn


def shared_down_act(gate_up: torch.Tensor, weight: torch.Tensor, warps: int = 0) -> Optional[torch.Tensor]:
    """act_and_mul(gate_up) @ weight.T, or None when this call cannot take the kernel (the caller runs the stock pair)."""
    import cuda.bindings.driver as cuda
    import cutlass

    rows, two_i = gate_up.shape
    hidden, inter = weight.shape
    warps = warps or _WARPS
    if not (
        1 <= rows <= 16 and two_i == 2 * inter and inter % 16 == 0 and hidden % (16 * warps) == 0
        and gate_up.dtype == weight.dtype == torch.bfloat16 and gate_up.is_contiguous() and weight.is_contiguous()
        and gate_up.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0
    ):
        return None
    fn = _compile(rows, inter, hidden, warps, gate_up.device)
    if fn is None:
        return None
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=gate_up.device)
    fn(cutlass.Int64(gate_up.data_ptr()), cutlass.Int64(weight.data_ptr()), cutlass.Int64(out.data_ptr()),
       cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out


def forward_mlp(mlp, x: torch.Tensor) -> Optional[torch.Tensor]:
    """Qwen2MoeMLP.forward with the kernel, or None (stock path) when the layer or call is not eligible."""
    down = mlp.down_proj
    if not (
        x.dim() == 2 and 1 <= x.shape[0] <= 16 and x.dtype == torch.bfloat16
        and type(down.quant_method).__name__ == "UnquantizedLinearMethod" and down.bias is None
        and not down.reduce_results and not getattr(down, "use_decode_attn_tp", False) and down.input_is_parallel
        and not mlp._enable_silu_fp4_quant_fusion
        and not torch.compiler.is_compiling()
    ):
        return None
    from sglang.srt.runtime_context import get_forward

    if get_forward().sp_active:
        return None
    gate_up, _ = mlp.gate_up_proj(x)
    out = shared_down_act(gate_up, down.weight) if isinstance(gate_up, torch.Tensor) else None
    if out is None:
        out, _ = down(mlp.act_fn(gate_up))
    else:
        tag = ("cap" if torch.cuda.is_current_stream_capturing() else "eager", x.shape[0])
        if tag not in _logged:
            _logged.add(tag)
            import logging

            logging.getLogger(__name__).info("Q38_SHARED_DOWN_ACT engaged (%s): rows=%d down %s warps=%d", tag[0],
                                             x.shape[0], tuple(down.weight.shape), _WARPS)
    return out
