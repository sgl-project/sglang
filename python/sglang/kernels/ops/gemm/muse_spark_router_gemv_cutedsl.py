"""CuTe DSL skinny FP32 router GEMV for MuseSpark decode: ``logits[T, E] = x[T, K] @ w[E, K]^T``.

cuBLAS runs this as a split-K GEMV plus a separate reduction kernel on the router side
stream, which then finishes after the main-stream expert input and stalls the MoE.
Here one CTA owns one (T = 1) or two weight rows over the whole K range: each thread
issues all of its 16-byte weight loads before the first FMA, streams the T token rows
of x against them, and the partial sums are reduced by a butterfly shuffle within each
warp and then across warps in a fixed order through shared memory. There is no split-K
workspace or second launch, and the summation order is fixed, so results are
deterministic (they differ from cuBLAS only by FP32 summation order).
"""

from functools import cache
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl

MAX_TOKENS = 8
MAX_TOKENS_SM90 = 32
MAX_TOKENS_SM90_FP32 = 16
# GB300 sweep (cold weight, side stream): 512 threads; one expert per CTA at T = 1
# (more CTAs in flight), two above (x rows are re-read from L2 once per CTA).
# On H200 (SM90), BF16 direct input wins through T = 32 (epc=1 for T in 2..4, else 2).
_THREADS = 512
_VEC = 4  # elements per vector load (128-bit FP32 or 64-bit BF16)


def _experts_per_cta(tokens: int, sm_major: int = 10) -> int:
    if sm_major == 9:
        return 1 if 2 <= tokens <= 4 else 2
    return 1 if tokens == 1 else 2


def router_gemv_cute_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Decode-sized FP32/BF16 (SM90) or FP32 (SM100) inputs -> FP32 logits.

    On SM100, when TF32 matmuls are allowed (``float32_matmul_precision != "highest"``),
    cuBLAS runs multi-row logits as a TF32 GEMM so only T = 1 moves here.
    On SM90 Hopper, both BF16 direct (M <= 32) and FP32 (M <= 16) beat cuBLAS/split2
    without the TF32 guard.
    """
    if not (
        x.is_cuda
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and x.shape[1] == w.shape[1]
        and x.device == w.device
        and x.stride(1) == 1
        and x.stride(0) % _VEC == 0
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and w.shape[1] % (_THREADS * _VEC) == 0
        and w.shape[0] % 2 == 0
    ):
        return False
    arch = current_arch()
    if arch.is_sm(10):
        return (
            x.dtype == torch.float32
            and 1 <= x.shape[0] <= MAX_TOKENS
            and (x.shape[0] == 1 or torch.get_float32_matmul_precision() == "highest")
            and x.data_ptr() % 16 == 0
        )
    if arch.is_sm(9):
        if x.dtype == torch.bfloat16:
            return 1 <= x.shape[0] <= MAX_TOKENS_SM90 and x.data_ptr() % 8 == 0
        if x.dtype == torch.float32:
            return 1 <= x.shape[0] <= MAX_TOKENS_SM90_FP32 and x.data_ptr() % 16 == 0
    return False


def router_gemv_cute(
    x: torch.Tensor, w: torch.Tensor, use_pdl: Optional[bool] = None
) -> torch.Tensor:
    """``x @ w.T`` as a contiguous FP32 ``[T, E]`` tensor."""
    if use_pdl is None:
        use_pdl = is_arch_support_pdl()
    arch = current_arch()
    sm_major = 9 if arch.is_sm(9) else 10
    in_bf16 = x.dtype == torch.bfloat16
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    _compile(x.shape[0], w.shape[1], bool(use_pdl), sm_major, in_bf16)(x, w, out)
    return out


@cache
def _compile(tokens, hidden, use_pdl, sm_major=10, in_bf16=False):
    import cutlass
    import cutlass.cute as cute

    epc = _experts_per_cta(tokens, sm_major)
    kernel = _kernel_type()(tokens, hidden, use_pdl, epc, in_bf16)
    in_ty = cutlass.BFloat16 if in_bf16 else cutlass.Float32
    x = cute.runtime.make_fake_tensor(
        in_ty,
        (tokens, hidden),
        (cute.sym_int64(divisibility=_VEC), 1),
        assumed_align=8 if in_bf16 else 16,
    )
    w = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (cute.sym_int(), hidden),
        stride_order=(1, 0),
        assumed_align=16,
    )
    out = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (tokens, cute.sym_int()), stride_order=(1, 0), assumed_align=4
    )
    return cute.compile(
        kernel,
        x,
        w,
        out,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32

    class RouterGemv:
        def __init__(self, tokens, hidden, use_pdl, experts_per_cta, in_bf16=False):
            self.tokens = tokens
            self.experts = experts_per_cta
            self.warps = _THREADS // 32
            self.iters = hidden // (_THREADS * _VEC)
            self.outputs = tokens * self.experts
            self.use_pdl = use_pdl
            self.in_bf16 = in_bf16
            self.bits_x = 64 if in_bf16 else 128

        @cute.jit
        def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor, stream):
            red = cute.make_layout((self.warps, self.outputs))
            self.kernel(mX, mW, mOut).launch(
                grid=[mW.shape[0] // self.experts, 1, 1],
                block=[_THREADS, 1, 1],
                smem=cute.size_in_bytes(Float32, red),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = tidx // 32
            lane = tidx % 32
            n0 = bidx * self.experts
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            atom_w = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            in_ty = BFloat16 if cutlass.const_expr(self.in_bf16) else Float32
            atom_x = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), in_ty, num_bits_per_copy=self.bits_x
            )
            tiled_layout = cute.make_layout(
                ((_THREADS, 1), (_VEC, 1)),
                stride=((_VEC, 1), (1, _THREADS * _VEC)),
            )
            # Partition a complete CTA tile so the copy carries an explicit
            # contiguous four-value layout. A per-thread local_tile(1, 4)
            # loses vectorization and lowers to four strided scalar loads.
            copy_slice_w = cute.make_tiled_copy(
                atom_w, tiled_layout, (1, _THREADS * _VEC)
            ).get_slice(tidx)
            copy_slice_x = cute.make_tiled_copy(
                atom_x, tiled_layout, (1, _THREADS * _VEC)
            ).get_slice(tidx)
            # Every weight load of this thread goes out before the first FMA.
            ws = []
            for e in cutlass.range_constexpr(self.experts):
                for i in cutlass.range_constexpr(self.iters):
                    src = copy_slice_w.partition_S(
                        cute.local_tile(mW, (1, _THREADS * _VEC), (n0 + e, i))
                    )
                    frag = cute.make_fragment_like(src)
                    cute.copy(atom_w, src, frag)
                    ws.append(frag)
            acc = []  # index t * experts + e
            for t in cutlass.range_constexpr(self.tokens):
                xs = []
                for i in cutlass.range_constexpr(self.iters):
                    src = copy_slice_x.partition_S(
                        cute.local_tile(mX, (1, _THREADS * _VEC), (t, i))
                    )
                    frag = cute.make_fragment_like(src)
                    cute.copy(atom_x, src, frag)
                    xs.append(frag)
                for e in cutlass.range_constexpr(self.experts):
                    s = Float32(0.0)
                    for i in cutlass.range_constexpr(self.iters):
                        for j in cutlass.range_constexpr(_VEC):
                            x_val = (
                                Float32(xs[i][j])
                                if cutlass.const_expr(self.in_bf16)
                                else xs[i][j]
                            )
                            s = s + x_val * ws[e * self.iters + i][j]
                    acc.append(s)
            for v in cutlass.range_constexpr(self.outputs):
                for step in cutlass.range_constexpr(5):
                    acc[v] = acc[v] + cute.arch.shuffle_sync_bfly(
                        acc[v], offset=1 << step
                    )
            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(
                Float32, cute.make_layout((self.warps, self.outputs)), 16
            )
            if lane == 0:
                for v in cutlass.range_constexpr(self.outputs):
                    red[warp, v] = acc[v]
            cute.arch.sync_threads()
            # Fixed cross-warp order keeps the result deterministic.
            if tidx < self.outputs:
                total = red[0, tidx]
                for wi in cutlass.range_constexpr(1, self.warps):
                    total = total + red[wi, tidx]
                t = tidx // self.experts
                mOut[t, n0 + tidx - t * self.experts] = total

    return RouterGemv
