"""Qwen3.8 NVFP4 prefill routed experts on the Rubin CuTe-DSL MoE, reading the trtllm-gen weight bytes in place
(SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM, default off).

nvfp4_cute_prefill runs the same CuTe-DSL kernels but converts every layer to their own weight layout, which costs
decode its trtllm-gen kernels. Here the weights stay in trtllm-gen's layout and decode keeps trtllm-gen; calls with at
least SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM_MIN_ROWS rows take the CuTe-DSL kernels on the same bytes:

  - trtllm-gen's FP4 weights are the checkpoint rows in another order, and its block scales are the same rows in the
    same order under the standard 128x4 swizzle, which is the CuTe-DSL scale layout. The mainloops read them as is.
  - GEMM1 (W13): gated rows interleaved (up_j, gate_j) and shuffled in blocks of 32 (shuffle_matrix_a,
    epilogue_tile_m 128). In each 32 accumulator columns, columns m and 8 + m are up and gate of output 2m, columns
    16 + m and 24 + m those of output 2m + 1 (m < 8). The SwiGLU epilogue pairs them so; its 64-column output
    subtile comes from the two 64-column accumulator subtiles the stock epilogue loads for it.
  - GEMM2 (W2): shuffled in blocks of 32; the epilogue restores the column order (b_rows_shuffled_blk32).

Routing, sort, finalize and the arithmetic are those of nvfp4_cute_prefill; the outputs equal its outputs bit for bit.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import NamedTuple, Optional

import torch

from sglang.srt.utils.common import get_bool_env_var, get_int_env_var

logger = logging.getLogger(__name__)

ENV = "SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM"
ENABLED = get_bool_env_var(ENV, "false")
# Decode / verify calls stay on trtllm-gen.
MIN_ROWS = get_int_env_var("SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM_MIN_ROWS", 2048)


# SGLANG_Q38_MOE_PREFILL_BF16_COMBINE (default off, read per call; ROOFP M1, Q11 BF16 combine): the model writes
# bf16(sigmoid(x . w_gate) * shared) into the layer output on its stream and hands (output, event) over through
# arm_bf16_combine; GEMM2 then BF16-reduces each routed row times its router weight into that output (no expanded
# rows, no finalize kernel). Lossy vs the FP32 finalize: BF16 rounding at each add, in atomic order.
_BF16_COMBINE: list = []


def bf16_combine_wanted(num_tokens: int) -> str:
    """"" (off), "1" (separate init pass) or "2" (the gate folded into the shared expert's SwiGLU, no init pass)."""
    v = os.environ.get("SGLANG_Q38_MOE_PREFILL_BF16_COMBINE", "0")
    if v not in ("1", "2") or num_tokens < int(os.environ.get("SGLANG_Q38_MOE_PREFILL_BF16_COMBINE_MIN", "16384")):
        return ""
    return v


@functools.lru_cache(maxsize=1)
def _gated_silu_mul_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _q38_gated_silu_mul(gu, x, wg, out, T, H: tl.constexpr, I: tl.constexpr, BH: tl.constexpr,
                            BI: tl.constexpr, R: tl.constexpr):
        rows = tl.program_id(0) * R + tl.arange(0, R)
        mr = rows < T
        r64 = rows.to(tl.int64)
        acc = tl.zeros((R,), tl.float32)
        for h0 in tl.static_range(0, H, BH):
            oh = h0 + tl.arange(0, BH)
            xv = tl.load(x + r64[:, None] * H + oh[None, :], mask=mr[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(xv * tl.load(wg + oh).to(tl.float32)[None, :], 1)
        g = tl.sigmoid(acc)
        for i0 in tl.static_range(0, I, BI):
            oi = i0 + tl.arange(0, BI)
            a = tl.load(gu + r64[:, None] * (2 * I) + oi[None, :], mask=mr[:, None], other=0.0).to(tl.float32)
            u = tl.load(gu + r64[:, None] * (2 * I) + I + oi[None, :], mask=mr[:, None], other=0.0).to(tl.float32)
            tl.store(out + r64[:, None] * I + oi[None, :], (a * tl.sigmoid(a) * u * g[:, None]).to(tl.bfloat16),
                     mask=mr[:, None])

    return _q38_gated_silu_mul


def gated_silu_mul(gate_up: torch.Tensor, x: torch.Tensor, gate_w: torch.Tensor) -> torch.Tensor:
    """bf16(silu(gate) * up * sigmoid(x . gate_w)) per row, FP32 math, one rounding. Row scaling commutes with the
    down projection, so down(this) is the gated shared-expert output (BF16_COMBINE=2's reduce target).
    H must be a multiple of 512 and I of 128 (Qwen3.8-FN: 2560, 640)."""
    t, i2 = gate_up.shape
    rows = 8
    out = torch.empty(t, i2 // 2, dtype=torch.bfloat16, device=gate_up.device)
    _gated_silu_mul_kernel()[((t + rows - 1) // rows,)](
        gate_up, x, gate_w, out, t, H=x.shape[1], I=i2 // 2, BH=512, BI=128, R=rows, num_warps=4
    )
    return out


def _fc2_store_warps(nb: bool) -> int:
    v = int(os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_SW", "0"))
    on = nb and all(os.environ.get(f"SGLANG_Q38_MOE_PREFILL_FC2_{k}", "0") == "1" for k in ("EIDX", "C2"))
    return v if on and v in (1, 2, 4) else 0


def arm_bf16_combine(out: torch.Tensor, ready: torch.cuda.Event) -> None:
    _BF16_COMBINE[:] = [out, ready]


def disarm_bf16_combine() -> bool:
    """True if run_routed_experts consumed the armed output (the caller then skips its finalize)."""
    used = not _BF16_COMBINE
    _BF16_COMBINE.clear()
    return used


class TrtllmLayoutPrefillWeights(NamedTuple):
    w13: torch.Tensor  # [E, 2I, H/2] uint8, trtllm-gen layout (the served tensor)
    w13_sf: torch.Tensor  # trtllm-gen GEMM1 block scales (128x4 swizzle)
    w2: torch.Tensor  # [E, H, I/2] uint8, trtllm-gen layout
    w2_sf: torch.Tensor
    w1_alpha: torch.Tensor  # [E] fp32
    fc2_input_scale: torch.Tensor  # [1] fp32: GEMM1 output quant scale
    w2_alpha: torch.Tensor  # [E] fp32


def attach(layer, *, use_per_token_activation: bool) -> None:
    """After the trtllm-gen weight prep: record this layer's prefill view (no copies), or log why not."""
    from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill as ncp
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
        resolve_cutedsl_standard_scales,
    )

    reason = ncp._ineligible_reason(layer, use_per_token_activation)
    if reason is None and layer.trtllm_padded_hidden_size is not None:
        reason = "the trtllm-gen weights are hidden-padded"
    if reason is not None:
        ncp._log_once("trtllm-not-taken", logging.WARNING, "%s set but not taken: %s", ENV, reason)
        return
    w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = resolve_cutedsl_standard_scales(layer)
    if not torch.equal(used_input_scale.reshape(()), layer.w13_input_scale_quant.reshape(()).float()):
        raise RuntimeError(f"{ENV}: GEMM1 activation scale differs from the served routed-input quant")
    layer._nvfp4_cute_prefill_trtllm = TrtllmLayoutPrefillWeights(
        w13=layer.w13_weight.data,
        w13_sf=layer.w13_weight_scale.data,
        w2=layer.w2_weight.data,
        w2_sf=layer.w2_weight_scale.data,
        w1_alpha=w1_alpha.contiguous(),
        fc2_input_scale=fc2_input_scale.reshape(1).contiguous(),
        w2_alpha=w2_alpha.contiguous(),
    )
    ncp._log_once(
        "trtllm-attached",
        logging.INFO,
        "%s: calls of >= %d rows run the Rubin CuTe-DSL GEMMs on the trtllm-gen weight bytes (layer %s and later)",
        ENV,
        MIN_ROWS,
        layer.layer_id,
    )


def wants(weights: Optional[TrtllmLayoutPrefillWeights], dispatch_output) -> bool:
    if weights is None or dispatch_output.hidden_states.shape[0] < MIN_ROWS:
        return False
    from sglang.kernels.ops.moe import q38_prefill_routing
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    topk_output = dispatch_output.topk_output
    ok = (
        TopKOutputChecker.format_is_bypassed(topk_output)
        and dispatch_output.hidden_states_scale is None
        and topk_output.topk_config.correction_bias is None
        and q38_prefill_routing.covered(topk_output.router_logits)
    )
    if not ok:
        from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill as ncp

        ncp._log_once(
            "trtllm-call-not-taken",
            logging.WARNING,
            "%s: a %d-row call stays on trtllm-gen (needs bf16 activations and bypassed [M, 512] bf16 logits)",
            ENV,
            dispatch_output.hidden_states.shape[0],
        )
    return ok


@functools.cache
def _fc1_kernel_cls():
    import cutlass
    import cutlass.cute as cute
    from flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion import (
        Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel as Base,
    )
    from flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion import (
        silu_f32,
    )

    def up_gate(acc_lo, acc_hi, j):
        # Output j of a 64-column output subtile; acc_lo / acc_hi are its accumulator columns [0, 64) / [64, 128).
        acc = acc_lo if j < 32 else acc_hi
        c = 32 * ((j % 32) // 16) + 16 * (j % 2) + (j % 16) // 2
        return acc[c], acc[c + 8]

    class Fc1OnTrtllmLayout(Base):
        """GEMM1 + SwiGLU + NVFP4 quant on trtllm-gen's W13 rows; only the SwiGLU operand pairing differs."""

        @cute.jit
        def _apply_swiglu_epilogue(self, acc_lo, acc_hi, alpha_val, tCompute):
            # The stock epilogue loads accumulator subtiles 2t and 2t + 1 (64 columns each) for output subtile t.
            assert self.epi_tile_n == 64 and cute.size(acc_lo.shape) == 64
            assert not self.has_swiglu_limit
            if cutlass.const_expr(self.vectorized_f32):
                LOG2_E = cutlass.Float32(1.4426950408889634)
                for i in cutlass.range_constexpr(0, 64, 2):
                    u0, g0 = up_gate(acc_lo, acc_hi, i)
                    u1, g1 = up_gate(acc_lo, acc_hi, i + 1)
                    up_alpha = cute.arch.mul_packed_f32x2(
                        (u0, u1), (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val))
                    )
                    gate_alpha = cute.arch.mul_packed_f32x2(
                        (g0, g1), (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val))
                    )
                    t_log2e = cute.arch.mul_packed_f32x2((gate_alpha[0], gate_alpha[1]), (-LOG2_E, -LOG2_E))
                    tCompute[i], tCompute[i + 1] = cute.arch.add_packed_f32x2(
                        (cute.math.exp2(t_log2e[0], fastmath=True), cute.math.exp2(t_log2e[1], fastmath=True)),
                        (1.0, 1.0),
                    )
                    tCompute[i] = cute.arch.rcp_approx(tCompute[i])
                    tCompute[i + 1] = cute.arch.rcp_approx(tCompute[i + 1])
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]), (gate_alpha[0], gate_alpha[1])
                    )
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]), (up_alpha[0], up_alpha[1])
                    )
            else:
                for i in cutlass.range_constexpr(64):
                    u, g = up_gate(acc_lo, acc_hi, i)
                    tCompute[i] = (u * cutlass.Float32(alpha_val)) * silu_f32(
                        g * cutlass.Float32(alpha_val), fastmath=True
                    )

    return Fc1OnTrtllmLayout


@functools.cache
def acc2_kernel_cls(base):
    """`base` (a Rubin FC1 kernel class) with a true two-stage TMEM accumulator (2 x 256 columns) instead of the
    N=256 "overlap" mode, so a tile's MMAs need not wait for the previous tile's epilogue drain."""

    class Acc2(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.use_overlap_accum = False

        # _setup_attributes assigns 4 SFA TMEM stages; 2 is what fits next to 512 accumulator columns.
        @property
        def num_sfa_tmem_stage(self):
            return 1 if self.enable_breuse else 2

        @num_sfa_tmem_stage.setter
        def num_sfa_tmem_stage(self, value):
            pass

    Acc2.__name__ = Acc2.__qualname__ = base.__name__ + "Acc2"
    return Acc2


# GEMM1 tactic for SGLANG_Q38_MOE_PREFILL_T256: 2-CTA M 256 tiles on the 256-row sort.
T256_TACTIC = dict(tile=256, mma_tiler=(256, 256, 256), mma_inst=(256, 256, 128), cluster=(2, 1))

# Compiled kernels by tactic (problem sizes are runtime arguments).
_FC1_KERNELS: dict = {}
_FC2_KERNELS: dict = {}
# GEMM2's early router-scale load pays off only on wide calls (PKERN10 f64; pk9-es2 at 64K: -0.024 us/new).
_FC2_EARLY_SCALE_MIN_ROWS = 40960


def fc1(
    *,
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weights: TrtllmLayoutPrefillWeights,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    top_k: int,
    enable_pdl: bool,
    tile: int,
    mma_tiler: tuple,
    mma_inst: tuple,
    cluster: tuple,
    acc2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather GEMM1 + SwiGLU + NVFP4 quant: ([permuted_m, I/2] uint8 FP4, its scales in the MMA layout).

    acc2: two-stage TMEM accumulator (acc2_kernel_cls); same MMAs and epilogue math, bit-identical output.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from flashinfer.cute_dsl.utils import get_cutlass_dtype, get_max_active_clusters, make_ptr
    from flashinfer.tllm_enums import ActivationType

    orig_m = a.shape[0]
    permuted_m = permuted_idx_to_expanded_idx.shape[0]
    num_experts, n, k_half = weights.w13.shape
    k = k_half * 2
    inter = n // 2
    sf_vec = 16
    out = torch.empty((permuted_m, inter // 2), dtype=torch.uint8, device=a.device)
    out_scale = torch.empty(
        (32, 4, permuted_m // 128, 4, -(-inter // (sf_vec * 4)), 1), dtype=torch.uint8, device=a.device
    )
    fp4 = get_cutlass_dtype("float4_e2m1fn")
    sf = get_cutlass_dtype("float8_e4m3fn")
    gmem = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(fp4, a.data_ptr(), gmem, assumed_align=32),
        make_ptr(fp4, weights.w13.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, a_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(sf, weights.w13_sf.data_ptr(), gmem, assumed_align=16),
        make_ptr(fp4, out.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, out_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Float32, weights.w1_alpha.data_ptr(), gmem),
        make_ptr(cutlass.Int32, tile_idx_to_expert_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), gmem),
        make_ptr(cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, num_non_exiting_tiles.data_ptr(), gmem),
        make_ptr(cutlass.Float32, weights.fc2_input_scale.data_ptr(), gmem),
    )
    sizes = (orig_m, permuted_m, n, k, num_experts)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (tile, mma_tiler, mma_inst, cluster, top_k, enable_pdl, acc2)
    compiled = _FC1_KERNELS.get(key)
    if compiled is None:
        cls = acc2_kernel_cls(_fc1_kernel_cls()) if acc2 else _fc1_kernel_cls()
        if (n // 2) % 64 or not cls.can_implement(
            a_dtype=fp4, b_dtype=fp4, sf_dtype=sf, sf_vec_size=sf_vec, c_dtype=fp4,
            mma_inst_shape=mma_inst, mma_tiler=mma_tiler, cluster_shape_mn=cluster,
            m=permuted_m, n=n, k=k, l=num_experts, a_major="k", b_major="k", c_major="n",
        ):
            raise RuntimeError(f"{ENV}: the Rubin GEMM1 cannot run n={n} k={k} at tactic {mma_tiler}")
        kernel = cls(
            sf_vec_size=sf_vec,
            mma_inst_shape=mma_inst,
            mma_tiler=mma_tiler,
            cluster_shape_mn=cluster,
            vectorized_f32=True,
            topk=top_k,
            raster_along_m=False,
            enable_pdl=enable_pdl,
            activation_type=ActivationType.Swiglu.value,
        )
        compiled = cute.compile(
            kernel.wrapper,
            *ptrs,
            *sizes,
            tile_size=tile,
            scaling_vector_size=sf_vec,
            max_active_clusters=get_max_active_clusters(cluster[0] * cluster[1]),
            stream=stream,
        )
        _FC1_KERNELS[key] = compiled
    compiled(*ptrs, *sizes, stream=stream)
    return out, out_scale


def fc2(
    *,
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weights: TrtllmLayoutPrefillWeights,
    tile_idx_to_expert_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: torch.Tensor,
    tile: int,
    mma_tiler: tuple,
    mma_inst: tuple,
    cluster: tuple,
    fused_finalize: bool = False,
    row_local_sync: bool = False,
    tile256_meta: bool = False,
    early_idx: bool = False,
    c_stages: int = 1,
    store_warp: int = 0,
    early_scale: bool = False,
) -> None:
    """GEMM2 storing each permuted row, alpha-scaled, to its expanded (token, slot) row of `out` (non-PDL).

    fused_finalize: BF16 reduce-add of each row times its router weight into token row `out[token]` instead
    (order-dependent BF16 accumulation; `out` must be zeroed or hold the addend).
    row_local_sync: unfused store without the per-tile 4-warp epilogue barrier (each thread waits on its own
    row's copy); bit-identical rows (KPF2).
    tile256_meta: the metadata comes from moe_sort(tile_tokens_dim=256) while the tiles stay 128 rows (tile=128);
    each tile reads its 256-row unit's expert and limit, and empty halves are skipped. Same rows as the 128 sort.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from flashinfer.cute_dsl.utils import get_cutlass_dtype, get_max_active_clusters, make_ptr

    from sglang.kernels.ops.moe.rubin_cutedsl_finalize_fusion import (
        Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel as Fc2Kernel,
    )

    permuted_m = a.shape[0]
    num_experts, n, k_half = weights.w2.shape
    k = k_half * 2
    num_tokens, top_k = token_final_scales.shape
    fp4 = get_cutlass_dtype("float4_e2m1fn")
    sf = get_cutlass_dtype("float8_e4m3fn")
    bf16 = get_cutlass_dtype("bfloat16")
    gmem = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(fp4, a.data_ptr(), gmem, assumed_align=32),
        make_ptr(fp4, weights.w2.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, a_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(sf, weights.w2_sf.data_ptr(), gmem, assumed_align=16),
        make_ptr(bf16, out.data_ptr(), gmem, assumed_align=32),
        make_ptr(cutlass.Float32, weights.w2_alpha.data_ptr(), gmem),
        make_ptr(cutlass.Int32, tile_idx_to_expert_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), gmem),
        make_ptr(cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, num_non_exiting_tiles.data_ptr(), gmem),
        make_ptr(cutlass.Float32, token_final_scales.data_ptr(), gmem, assumed_align=16),
    )
    sizes = (permuted_m, n, k, num_experts, num_tokens, top_k)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (tile, mma_tiler, mma_inst, cluster, top_k, fused_finalize, row_local_sync, tile256_meta, early_idx, c_stages,
           store_warp, early_scale)
    compiled = _FC2_KERNELS.get(key)
    if compiled is None:
        # The vendored epilogue copies whole N tiles; the unshuffle works on whole 32-column blocks.
        if n % mma_tiler[1] or not Fc2Kernel.can_implement(
            a_dtype=fp4, b_dtype=fp4, sf_dtype=sf, sf_vec_size=16, c_dtype=bf16,
            mma_inst_shape=mma_inst, mma_tiler=mma_tiler, cluster_shape_mn=cluster,
            m=permuted_m, n=n, k=k, l=num_experts, a_major="k", b_major="k", c_major="n",
        ):
            raise RuntimeError(f"{ENV}: the Rubin GEMM2 cannot run n={n} k={k} at tactic {mma_tiler}")
        kernel = Fc2Kernel(
            sf_vec_size=16,
            mma_inst_shape=mma_inst,
            mma_tiler=mma_tiler,
            cluster_shape_mn=cluster,
            raster_along_m=False,
            topK=top_k,
            use_fused_finalize=fused_finalize,
            b_rows_shuffled_blk32=True,
            row_local_sync=row_local_sync,
            tile256_meta=tile256_meta,
            early_idx=early_idx,
            c_stages=c_stages,
            store_warp=store_warp,
            early_scale=early_scale,
        )
        compiled = cute.compile(
            kernel.wrapper,
            *ptrs,
            *sizes,
            tile_size=tile,
            scaling_vector_size=16,
            max_active_clusters=get_max_active_clusters(cluster[0] * cluster[1]),
            stream=stream,
        )
        _FC2_KERNELS[key] = compiled
    compiled(*ptrs, *sizes, stream=stream)


def run_routed_experts(dispatch_output, quant_info, weights: TrtllmLayoutPrefillWeights):
    """nvfp4_cute_prefill.run_routed_experts on the trtllm-gen weight bytes."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort

    from sglang.kernels.ops.moe import q38_prefill_routing
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
    from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill as ncp
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
        is_deferred_finalize_enabled,
        trtllm_moe_enable_pdl,
    )

    router_logits = dispatch_output.topk_output.router_logits
    m = router_logits.shape[0]
    top_k = ncp.TOP_K
    pdl = trtllm_moe_enable_pdl(m)
    tactic = dict(tile=ncp._TILE, mma_tiler=ncp._MMA_TILER, mma_inst=ncp._MMA_INST, cluster=ncp._CLUSTER)
    # SGLANG_Q38_MOE_PREFILL_T256 (default 0, read per call for the same-server A/B rig): 1 = sort into 256-row
    # units, GEMM1 2-CTA (M 256) with the two-stage accumulator, GEMM2 128-row tiles on the 256-unit metadata;
    # 2 = the same with GEMM2 2-CTA too (pair it with SGLANG_Q38_MOE_PREFILL_FC2_NB=1: without it GEMM2 is slower).
    # Each output row is the same products in the same order as the 128-row path, so the rows are bit-identical.
    t256 = os.environ.get("SGLANG_Q38_MOE_PREFILL_T256", "0")
    # Below SGLANG_Q38_MOE_PREFILL_T256_MIN tokens (default 16384) the 256-row units cost more padding than they
    # save (8K: +9 µs per layer), so the call keeps the 128-row path.
    if m < int(os.environ.get("SGLANG_Q38_MOE_PREFILL_T256_MIN", "16384")):
        t256 = "0"
    fc1_tactic = dict(T256_TACTIC, acc2=True) if t256 in ("1", "2") else tactic
    # SGLANG_Q38_MOE_PREFILL_FC2_NB (default off), read per call so the same-server A/B rig can flip it
    nb = os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_NB", "0") == "1"

    # Before the first kernel of the call: a lazily built index or buffer must precede the non-PDL GEMM2.
    identity = ncp._identity_index(m * top_k, router_logits.device)
    expanded = ncp._expanded_rows(m * top_k, router_logits.device)
    x_fp4, x_sf = ncp._routed_input(dispatch_output, quant_info.w13_input_scale_quant)
    ids, expert_weights = q38_prefill_routing.route(router_logits)
    scales_f32 = expert_weights.float()
    from sglang.srt.layers.moe.moe_runner import k39_die_local

    interleave = k39_die_local.ENABLED and k39_die_local.PF_INTERLEAVE and k39_die_local.is_placed(weights.w13)
    tile_to_expert, tile_to_limit, _, permuted_to_expanded, _, num_tiles = moe_sort(
        token_selected_experts=k39_die_local.interleave_ids(ids) if interleave else ids,
        token_final_scales=scales_f32,
        num_experts=ncp.NUM_EXPERTS,
        top_k=top_k,
        local_expert_offset=0,
        num_local_experts=ncp.NUM_EXPERTS,
        tile_tokens_dim=T256_TACTIC["tile"] if t256 in ("1", "2") else ncp._TILE,
        enable_pdl=pdl,
    )
    if interleave:
        k39_die_local.deinterleave_(tile_to_expert)
    inter, inter_sf = fc1(
        a=x_fp4,
        a_scale=x_sf,
        weights=weights,
        tile_idx_to_expert_idx=tile_to_expert,
        tile_idx_to_mn_limit=tile_to_limit,
        permuted_idx_to_expanded_idx=permuted_to_expanded,
        num_non_exiting_tiles=num_tiles,
        top_k=top_k,
        enable_pdl=pdl,
        **fc1_tactic,
    )
    if _BF16_COMBINE:
        combined, ready = _BF16_COMBINE
        _BF16_COMBINE.clear()
        torch.cuda.current_stream().wait_event(ready)
        fc2(
            a=inter,
            a_scale=inter_sf,
            weights=weights,
            tile_idx_to_expert_idx=tile_to_expert,
            num_non_exiting_tiles=num_tiles,
            tile_idx_to_mn_limit=tile_to_limit,
            permuted_idx_to_expanded_idx=permuted_to_expanded,
            token_final_scales=scales_f32,
            out=combined,
            fused_finalize=True,
            tile256_meta=t256 in ("1", "2"),
            # SGLANG_Q38_MOE_PREFILL_BF16_SW (default off, read per call; PKERN5): the BF16 reduce takes the unfused
            # store's row-local / early-index / 2-stage path (same FC2_NB/EIDX/C2 keys); 1 = with the FC2_SW store
            # warps, 2 = without (faster for the reduce: 326.8 vs 337.5 us/call at 32K, pk5b microbench).
            **(dict(row_local_sync=nb, early_idx=(eidx := os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_EIDX", "0") == "1"),
                    c_stages=2 if os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_C2", "0") == "1" and nb else 1,
                    store_warp=_fc2_store_warps(nb) if bsw == "1" else 0,
                    # The next tile's index / router scale load during this tile's reduce issue (bitwise per row),
                    # from _FC2_EARLY_SCALE_MIN_ROWS rows: +4.4 us/call at 32K, -4.5 at 40K, -29.5 at 64K.
                    early_scale=bsw == "2" and nb and eidx and m >= _FC2_EARLY_SCALE_MIN_ROWS)
               if (bsw := os.environ.get("SGLANG_Q38_MOE_PREFILL_BF16_SW", "0")) in ("1", "2") else {}),
            **tactic,
        )
        ncp._log_once("trtllm-bf16-combine", logging.INFO, "%s BF16 combine engaged: first call rows=%d", ENV, m)
        return combined
    fc2(
        a=inter,
        a_scale=inter_sf,
        weights=weights,
        tile_idx_to_expert_idx=tile_to_expert,
        num_non_exiting_tiles=num_tiles,
        tile_idx_to_mn_limit=tile_to_limit,
        permuted_idx_to_expanded_idx=permuted_to_expanded,
        token_final_scales=scales_f32,
        out=expanded,
        row_local_sync=nb,
        tile256_meta=t256 == "1",
        # SGLANG_Q38_MOE_PREFILL_FC2_EIDX (default off, read per call): expanded-row index loaded before the
        # accumulator wait instead of after the smem fill (same values and copies).
        early_idx=os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_EIDX", "0") == "1",
        # SGLANG_Q38_MOE_PREFILL_FC2_C2 (default off, read per call; needs FC2_NB=1): two C staging buffers.
        c_stages=2 if os.environ.get("SGLANG_Q38_MOE_PREFILL_FC2_C2", "0") == "1" and nb else 1,
        # SGLANG_Q38_MOE_PREFILL_FC2_SW (default 0, read per call): number of store warps (4) that issue the row copies
        # while the epilogue fills the other C stage; needs FC2_NB=1 FC2_EIDX=1 FC2_C2=1 (same values and copies).
        store_warp=_fc2_store_warps(nb),
        **(T256_TACTIC if t256 == "2" else tactic),
    )
    ncp._log_once("trtllm-engaged", logging.INFO, "%s engaged: first call rows=%d pdl=%s", ENV, m, pdl)
    if is_deferred_finalize_enabled():
        return FlashInferTrtllmDeferredFinalizeOutput(
            gemm2_out=expanded,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=identity,
            top_k=top_k,
        )
    return moe_finalize_fuse_shared(expanded, identity, expert_weights, None, top_k, enable_pdl=pdl)
