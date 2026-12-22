"""AMD/ROCm absorbed multi-latent attention forward path for DeepSeek models.

`AttnForwardMethod.MLA_ROCM` routes here, which keeps every AITER/gfx95 kernel
choice out of the shared `forward_mla.py` and lets non-AMD builds avoid
importing `aiter` altogether.

The BMM absorb steps stay module level to keep ROCm kernel selection localized.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.attention.triton_rope_hip import (
    try_triton_rotary_embedding_module_hip,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    per_token_group_quant_mla_deep_gemm_masked_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dcp import (
    all_gather_kv_cache_for_mla_extend,
    all_gather_q_for_mla_decode,
    cp_lse_ag_out_rs_mla,
    dcp_a2a_lse_reduce,
    dcp_ll_push_combine_covers,
)
from sglang.srt.layers.dcp.layout import (
    dcp_projects_before_merge,
    dsa_shards_index_k,
    is_mla_dcp_lse_base_on_e,
)
from sglang.srt.layers.dcp.prefill_route import DcpOwnedRoute
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.layers.quantization.fp8_utils import (
    emit_transposed_bpreshuffle_scale,
    materialize_bpreshuffle_fp8_scale_tuple,
    view_aiter_fused_rms_transposed_fp8_scale_tuple,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.unquant_hip import a16w16_linear
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.lora.deepseek_mla_correction import (
    apply_q_correction as apply_kv_b_lora_q_correction,
)
from sglang.srt.lora.deepseek_mla_correction import (
    apply_v_correction as apply_kv_b_lora_v_correction,
)
from sglang.srt.lora.deepseek_mla_correction import (
    is_kv_b_lora_active,
)
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, defer_dsa_kv_store
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_kv_layers,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    _select_local_dcp_heads_for_autotune,
)
from sglang.srt.models.deepseek_common.utils import (
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS,
    _is_block_scale_fp8,
    _is_gfx95_supported,
    _is_gfx1250_supported,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import (
    BumpAllocator,
    cdiv,
    get_bool_env_var,
    get_device_core_count,
    print_warning_once,
)
from sglang.srt.utils.aiter import (
    use_aiter,
    use_aiter_bpreshuffle_gfx95,
    use_aiter_gfx95,
)

_use_aiter = use_aiter()
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
_use_aiter_gfx95 = use_aiter_gfx95()
_use_gfx95_qrep_bmm_triton = _use_aiter_gfx95 and get_bool_env_var(
    "SGLANG_ROCM_MLA_ABSORB_BMM_TRITON", "true"
)
logger = logging.getLogger(__name__)
_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()
# One per owned attention kernel (asm or Triton), whose costs differ.

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

if _use_aiter:
    # On gfx1250 the aiter `module_fused_qk_norm_rope_cache_quant_shuffle` kernel
    # fails to JIT-build (its `rope_common.h` / `ck_tile/vec_convert.h` are
    # incompatible with this image's composable_kernel), which crashes the very
    # first MLA forward. This path is a pure RMSNorm (quant_type=No), so on gfx1250
    # substitute a self-contained Triton RMSNorm that never touches the aiter fp4
    # kernel build.
    if _is_gfx1250_supported:
        if get_bool_env_var("SGLANG_QK_RMSNORM_TORCH", "false"):
            from sglang.srt.models.deepseek_common.attention_forward_methods.triton_qk_rmsnorm import (
                fused_qk_rmsnorm_torch as fused_qk_rmsnorm_bf16,
            )
        else:
            from sglang.srt.models.deepseek_common.attention_forward_methods.triton_qk_rmsnorm import (
                fused_qk_rmsnorm_triton as fused_qk_rmsnorm_bf16,
            )
    else:
        # aiter ROCm/aiter#2958 renamed the public `fused_qk_rmsnorm` in
        # `aiter.ops.fused_qk_norm_rope_cache_quant` to a private `_fused_qk_rmsnorm`
        # and introduced a unified entry point in `aiter.ops.fused_qk_rmsnorm_group_quant`
        # with a different (in-place, kwarg-only, no-return) signature. Probe for the
        # new symbol first so SGLang works with both pre- and post-#2958 aiter without
        # requiring the docker pin to be bumped atomically.
        try:
            from aiter.ops.enum import QuantType as _AiterQuantType
            from aiter.ops.fused_qk_rmsnorm_group_quant import (
                fused_qk_rmsnorm as _aiter_fused_qk_rmsnorm_unified,
            )

            def fused_qk_rmsnorm_bf16(q, q_weight, q_eps, k, k_weight, k_eps):
                q_out = torch.empty_like(q)
                k_out = torch.empty_like(k)
                _aiter_fused_qk_rmsnorm_unified(
                    q_out_quantized=q_out,
                    k_out=k_out,
                    q=q,
                    q_weight=q_weight,
                    q_epsilon=q_eps,
                    k=k,
                    k_weight=k_weight,
                    k_epsilon=k_eps,
                    quant_type=_AiterQuantType.No,
                )
                return q_out, k_out

        except ImportError:
            from aiter.ops.fused_qk_norm_rope_cache_quant import (
                fused_qk_rmsnorm as fused_qk_rmsnorm_bf16,
            )

    from aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
        batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant,
    )

if _use_aiter_gfx95:
    from aiter.ops.triton.fused_fp8_quant import (
        fused_flatten_fp8_group_quant,
        fused_rms_fp8_group_quant,
    )

    from sglang.srt.layers.quantization.rocm_mxfp4_utils import (
        batched_gemm_afp4wfp4_pre_quant,
        fused_flatten_mxfp4_quant,
        fused_rms_mxfp4_quant,
    )
    from sglang.srt.layers.rocm_linear_utils import (
        fused_fp8_bmm_rope_cat_and_cache_mla,
        fused_qk_rope_cat_and_cache_mla,
    )

# The gfx1250 launch of this kernel needs aiter with ROCm/aiter#5501.
_use_gfx1250_fused_mla_rope = _use_aiter and _is_gfx1250_supported
if _use_gfx1250_fused_mla_rope:
    from aiter.ops.triton.fusions.fused_kv_cache import (
        fused_qk_rope_cat_and_cache_mla,
    )

_GFX1250_FUSED_ROPE_BACKENDS = ("aiter", "triton")


_ABSORB_BMM_DECODE_MAX_M = 256
_absorb_bmm_num_cu = 0


def _absorb_bmm_config(heads: int, m: int, n: int) -> Optional[dict]:
    """Return decode tile settings, or None outside the decode row limit."""
    global _absorb_bmm_num_cu
    if m <= 0 or m > _ABSORB_BMM_DECODE_MAX_M:
        return None
    if not _absorb_bmm_num_cu:
        _absorb_bmm_num_cu = get_device_core_count()
    num_cu = _absorb_bmm_num_cu
    m_tiles_16 = cdiv(m, 16)
    block_n = 128
    while block_n > 32 and 4 * heads * m_tiles_16 * cdiv(n, block_n) < 3 * num_cu:
        block_n //= 2
    n_tiles = cdiv(n, block_n)
    block_m = 16
    while block_m < 64 and heads * cdiv(m, block_m) * n_tiles > 2 * num_cu:
        block_m *= 2
    workgroups = heads * cdiv(m, block_m) * n_tiles
    # Four waves per EU aborts LLVM on gfx950 (#46829);
    # more than two is also slower for most shapes on MI355X.
    waves_per_eu = min(2, max(1, cdiv(workgroups, num_cu)))
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": waves_per_eu,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": ".cg",
    }


_use_gfx1250_absorb_bmm = _use_aiter and _is_gfx1250_supported
if _use_gfx1250_absorb_bmm:
    try:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16
    except ImportError:
        logger.warning(
            "aiter has no batched_gemm_bf16; the gfx1250 MLA absorb BMMs keep torch.bmm"
        )
        _use_gfx1250_absorb_bmm = False


def _gfx1250_absorb_bmm_ok(*, x: torch.Tensor, w: torch.Tensor, w_scale) -> bool:
    """aiter's bf16 batched GEMM beats torch.bmm on gfx1250 at decode rows only;
    prefill rows stay on torch.bmm. Piecewise CUDA graphs also keep torch.bmm,
    since dynamo does not trace the aiter launch."""
    return (
        x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and isinstance(w_scale, (int, float))
        and w_scale == 1.0
        and x.shape[0] <= _ABSORB_BMM_DECODE_MAX_M
        and not is_in_tc_piecewise_cuda_graph()
    )


def _absorb_weight_bf16(w: torch.Tensor, w_scale) -> torch.Tensor:
    """Dequantize an absorbed MLA weight, skipping the pass when it is a no-op."""
    if (
        w.dtype == torch.bfloat16
        and isinstance(w_scale, (int, float))
        and w_scale == 1.0
    ):
        return w
    return w.to(torch.bfloat16) * w_scale


def rocm_absorb_q_bmm(
    attn: DeepseekV2AttentionMLA,
    q_nope: torch.Tensor,
    *,
    is_capture_mode: bool,
) -> torch.Tensor:
    """Absorb ``q_nope @ w_kc`` on HIP/AITER (pre-transpose layout)."""
    # TODO(haishaw): add bmm_fp8 to ROCm
    if _use_aiter_gfx95 and attn.w_kc.dtype == torch.uint8:
        x = q_nope.transpose(0, 1)
        q_nope_out = torch.empty(
            x.shape[0],
            x.shape[1],
            attn.w_kc.shape[2],
            device=x.device,
            dtype=torch.bfloat16,
        )
        batched_gemm_afp4wfp4_pre_quant(
            x,
            attn.w_kc.transpose(-2, -1),
            attn.w_scale_k.transpose(-2, -1),
            torch.bfloat16,
            q_nope_out,
        )
    else:
        if (_use_aiter_gfx95 and attn.w_kc.dtype == torch.float8_e4m3fn) or (
            is_capture_mode and attn.w_kc.dtype == torch.float8_e4m3fnuz
        ):
            # fp8 Triton kernel: always on gfx950,
            # cudagraph-only on gfx942 (hides launch overhead)
            q_nope_out = (
                batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
                    X=q_nope,
                    WQ=attn.w_kc.transpose(-1, -2),
                    w_scale=attn.w_scale,
                    group_size=128,
                    YQ=None,  # allocate (B, M, N)
                    transpose_bm=False,  # (B, M, N)
                    transpose_bm_in=True,  # (M, B, K)
                    dtype=torch.bfloat16,
                    config=_absorb_bmm_config(
                        q_nope.shape[1], q_nope.shape[0], attn.w_kc.shape[2]
                    ),
                )
            )
        elif _use_gfx1250_absorb_bmm and _gfx1250_absorb_bmm_ok(
            x=q_nope, w=attn.w_kc, w_scale=attn.w_scale
        ):
            q_nope_out = batched_gemm_bf16(
                XQ=q_nope.transpose(0, 1),
                WQ=attn.w_kc.transpose(1, 2),
                backend="gluon" if q_nope.shape[0] <= 4 else "triton",
            )
        else:
            q_nope_out = torch.bmm(
                q_nope.to(torch.bfloat16).transpose(0, 1),
                _absorb_weight_bf16(attn.w_kc, attn.w_scale),
            )
    return q_nope_out


def rocm_absorb_v_bmm(
    attn: DeepseekV2AttentionMLA,
    attn_output: torch.Tensor,
) -> torch.Tensor:
    """Absorb ``attn_output @ w_vc`` (+ optional fused flatten quant) on HIP."""
    # TODO(haishaw): add bmm_fp8 to ROCm
    if _use_aiter_gfx95 and attn.w_vc.dtype == torch.uint8:
        x = attn_output.transpose(0, 1)
        B_heads, M_batch = x.shape[0], x.shape[1]
        N_vdim = attn.w_vc.shape[2]
        # Allocate in (batch, heads, dim) so the post-GEMM
        # transpose+flatten is a free view instead of a copy.
        _bmm_buf = torch.empty(
            M_batch,
            B_heads,
            N_vdim,
            device=x.device,
            dtype=torch.bfloat16,
        )
        attn_bmm_output = _bmm_buf.transpose(0, 1)
        batched_gemm_afp4wfp4_pre_quant(
            x,
            attn.w_vc.transpose(-2, -1),
            attn.w_scale_v.transpose(-2, -1),
            torch.bfloat16,
            attn_bmm_output,
        )
    else:
        _bmm_buf = None
        if _use_aiter_gfx95 and attn.w_kc.dtype == torch.float8_e4m3fn:
            # As in the mxfp4 path above, write (batch, heads, dim) so the
            # post-GEMM flatten is a free view instead of a copy.
            _bmm_buf = torch.empty(
                attn_output.shape[0],
                attn.num_local_heads,
                attn.w_vc.shape[-1],
                device=attn_output.device,
                dtype=torch.bfloat16,
            )
            batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
                X=attn_output,
                WQ=attn.w_vc.transpose(-1, -2),
                w_scale=attn.w_scale,
                group_size=128,
                YQ=_bmm_buf,
                transpose_bm=True,
                transpose_bm_in=True,
                dtype=torch.bfloat16,
                config=_absorb_bmm_config(
                    attn.num_local_heads, attn_output.shape[0], attn.w_vc.shape[-1]
                ),
            )
        elif not is_in_tc_piecewise_cuda_graph():
            # Same (batch, heads, dim) layout as the quantized paths above, so the
            # post-GEMM flatten is a view. Skipped under piecewise: torch dynamo
            # rejects out= with a non-contiguous output tensor.
            _bmm_buf = torch.empty(
                attn_output.shape[0],
                attn.num_local_heads,
                attn.w_vc.shape[2],
                device=attn_output.device,
                dtype=torch.bfloat16,
            )
            from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab

            if (
                get_exec().kernel.enable_amd_monokernel
                and isinstance(attn.w_scale, (int, float))
                and attn.w_scale == 1.0
                and _vab.covered(attn_output, attn.w_vc)
            ):
                # the monokernel's decode-sized batch: one launch, what the bmm writes
                _gate = attn.take_output_gate_for_v_absorb(
                    attn_output.shape[0], attn.num_local_heads * attn.w_vc.shape[2]
                )
                _vab.mla_v_absorb(attn_output, attn.w_vc, _bmm_buf, gate=_gate)
            elif _use_gfx1250_absorb_bmm and _gfx1250_absorb_bmm_ok(
                x=attn_output, w=attn.w_vc, w_scale=attn.w_scale
            ):
                batched_gemm_bf16(
                    XQ=attn_output.transpose(0, 1),
                    WQ=attn.w_vc.transpose(1, 2),
                    YQ=_bmm_buf.transpose(0, 1),
                    backend="gluon",
                )
            else:
                torch.bmm(
                    attn_output.to(torch.bfloat16).transpose(0, 1),
                    _absorb_weight_bf16(attn.w_vc, attn.w_scale),
                    out=_bmm_buf.transpose(0, 1),
                )
        else:
            attn_bmm_output = torch.bmm(
                attn_output.to(torch.bfloat16).transpose(0, 1),
                _absorb_weight_bf16(attn.w_vc, attn.w_scale),
            )

    if _bmm_buf is not None:
        # _bmm_buf is already (batch, heads, dim) contiguous
        if attn.o_proj.weight.dtype == torch.uint8:
            attn_bmm_output = fused_flatten_mxfp4_quant(_bmm_buf)
        elif _is_block_scale_fp8(attn.o_proj):
            # No-copy fp8 scale: emit the bpreshuffle scale already transposed and
            # reinterpret it with a stride swap, instead of relaying out a copy.
            # Falls back to the materialize (copy) path at M == 1 / non-gfx95.
            _emit_bpre = emit_transposed_bpreshuffle_scale(
                _bmm_buf.shape[0],
                on_bpreshuffle_gfx95=_use_aiter_bpreshuffle_gfx95,
            )
            attn_bmm_output = fused_flatten_fp8_group_quant(
                _bmm_buf,
                group_size=128,
                dtype_quant=torch.float8_e4m3fn,
                transpose_scale=_emit_bpre,
            )
            if _emit_bpre:
                attn_bmm_output = view_aiter_fused_rms_transposed_fp8_scale_tuple(
                    attn_bmm_output
                )
            elif _use_aiter_bpreshuffle_gfx95:
                attn_bmm_output = materialize_bpreshuffle_fp8_scale_tuple(
                    attn_bmm_output
                )
        else:
            attn_bmm_output = _bmm_buf.flatten(1, 2)
    elif attn.o_proj.weight.dtype == torch.uint8:
        attn_bmm_output = attn_bmm_output.transpose(0, 1)
        attn_bmm_output = fused_flatten_mxfp4_quant(attn_bmm_output)
    elif _is_block_scale_fp8(attn.o_proj):
        attn_bmm_output = attn_bmm_output.transpose(0, 1)
        # No-copy fp8 scale: emit the bpreshuffle scale already transposed and
        # reinterpret it with a stride swap, instead of relaying out a copy.
        # Falls back to the materialize (copy) path at M == 1 / non-gfx95.
        _emit_bpre = emit_transposed_bpreshuffle_scale(
            attn_bmm_output.shape[0],
            on_bpreshuffle_gfx95=_use_aiter_bpreshuffle_gfx95,
        )
        attn_bmm_output = fused_flatten_fp8_group_quant(
            attn_bmm_output,
            group_size=128,
            dtype_quant=torch.float8_e4m3fn,
            transpose_scale=_emit_bpre,
        )
        if _emit_bpre:
            attn_bmm_output = view_aiter_fused_rms_transposed_fp8_scale_tuple(
                attn_bmm_output
            )
        elif _use_aiter_bpreshuffle_gfx95:
            attn_bmm_output = materialize_bpreshuffle_fp8_scale_tuple(attn_bmm_output)
    else:
        attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)

    return attn_bmm_output


def _fused_rope_cat_and_cache(
    attn: DeepseekV2AttentionMLA,
    q_nope_out: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """RoPE + concat + KV-cache write via the AITER fused kernel on gfx95 or gfx1250."""
    kv_cache_dtype = (
        fp8_dtype if attn.kv_cache_dtype == "fp8_e4m3" else q_nope_out.dtype
    )
    # Gluon MLA decode (bh16bn128) requires bf16 Q; vLLM #50563.
    # gfx1250 MLA decode (aiter ASM, paged Gluon, triton) takes an unquantized Q;
    # q_nope_out is bf16 there, since rocm_absorb_q_bmm computes in bf16.
    q_out_dtype = (
        q_nope_out.dtype
        if (
            attn.kv_cache_dtype == "fp8_e4m3"
            and attn.current_attention_backend == "aiter"
            and q_nope_out.shape[-2] == 12
        )
        or _use_gfx1250_fused_mla_rope
        else kv_cache_dtype
    )
    if _use_gfx1250_fused_mla_rope:
        # sglang's rope keeps [cos | sin] in one cache; the kernel takes strided
        # cos/sin, so the two halves go in as views.
        cos, sin = attn.rotary_emb.cos_sin_cache.chunk(2, dim=-1)
    else:
        cos, sin = attn.rotary_emb.cos_cache, attn.rotary_emb.sin_cache
    kv_pool = get_token_to_kv_pool()
    if isinstance(kv_pool, HiSparseDSATokenToKVPool):
        # The fused write bypasses set_mla_kv_buffer()'s logical-to-device mapping.
        out_cache_loc = kv_pool.translate_loc_to_hisparse_device(out_cache_loc)
    # AITER reads slot_mapping with stride 1, including on the resident path.
    out_cache_loc = out_cache_loc.contiguous()
    return fused_qk_rope_cat_and_cache_mla(
        q_nope_out,
        q_pe,
        k_nope,
        k_pe,
        kv_pool.layer_router.read(attn.attn_mqa.layer_id).key(),
        out_cache_loc,
        positions,
        cos,
        sin,
        attn.attn_mqa.k_scale,
        attn.rotary_emb.is_neox_style,
        q_out_dtype=q_out_dtype,
    )


def _front_kv_store_ok(attn, forward_batch) -> bool:
    """Whether prepare may write the MLA KV with the indexer front's launch:
    core would store exactly (k_nope, latent's rope part) through the absorb
    path's plain attn_mqa / attn_mqa_for_dcp_decode call -- no RoPE or fused
    rope-and-cache write."""
    mode = forward_batch.forward_mode
    return (
        attn.save_kv_cache
        and (mode.is_decode_or_idle() or mode.is_target_verify())
        and attn.rotary_emb is None
        and attn.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and not attn.use_deep_gemm_bmm
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
    )


def _overlap_dsa_topk_ag_enabled() -> bool:
    return get_bool_env_var("SGLANG_ROCM_K3_OVERLAP_DSA_TOPK_AG", "true")


def _dcp_kv_prefetch_setup(attn, forward_batch, num_q_tokens: int, q_dtype: torch.dtype):
    """If eager extend will run dsa_backend_hip.dcp_gather_kv_cache_raw, return
    (backend, metadata, kv_cache, side_stream) so prepare can store MLA KV early
    and overlap the 656-B DCP KV all-gather with filter_topk / q_b_proj / bmm."""
    if not (
        _is_gfx95_supported
        and attn.use_dsa
        and attn.save_kv_cache
        and attn.rotary_emb is None
        and attn.dcp_size > 1
        and (attn.dcp_size & (attn.dcp_size - 1)) == 0
        and attn.kv_lora_rank == 512
        and attn.qk_rope_head_dim == 64
        and attn.num_local_heads <= 16
        and q_dtype == torch.bfloat16
        and attn.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and not attn.use_deep_gemm_bmm
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and not is_kv_b_lora_active(attn)
        and forward_batch.forward_mode.is_extend_without_speculative()
        and not attn.is_dcp_mla_decode_phase(forward_batch)
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    side_stream = _eager_side_stream()
    if side_stream is None:
        return None
    backend = get_attn_backend()
    if backend is not None and hasattr(backend, "resolve"):
        backend = backend.resolve(forward_batch.forward_mode)
    if backend is None:
        return None
    metadata = getattr(backend, "forward_metadata", None)
    if metadata is None or getattr(metadata, "dcp_gathered_prefill", True):
        return None
    if not (
        getattr(backend, "dsa_shards_index_k", False)
        and getattr(backend, "dsa_prefill_impl", None) == "triton"
        and getattr(backend, "use_fused_topk", False)
        and getattr(backend, "hisparse_coordinator", None) is None
        and not getattr(backend, "use_mha", False)
        and getattr(backend, "kv_cache_dim", None) == 656
        and getattr(backend, "attn_dcp_size", 1) == attn.dcp_size
        and metadata.dcp_local_kv_rows is not None
        and forward_batch.seq_lens_cpu is not None
        and metadata.dsa_extend_seq_lens_list is not None
        and len(forward_batch.seq_lens_cpu) == len(metadata.dsa_extend_seq_lens_list)
        and sum(metadata.dsa_extend_seq_lens_list) <= num_q_tokens
    ):
        return None
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    if (
        backend.get_topk_transform_method(forward_batch.forward_mode)
        != TopkTransformMethod.RAGGED
    ):
        return None
    kv_cache = get_kv_layers().read(attn.attn_mqa.layer_id).key()
    if kv_cache.element_size() != 1:
        return None
    kv_2d = kv_cache.view(torch.uint8).view(-1, backend.kv_cache_dim)
    if kv_2d.shape[-1] != 656 or kv_2d.stride(0) != 656:
        return None
    return backend, metadata, kv_cache, side_stream


def _dcp_fused_kv_write_matches_pool() -> bool:
    """Whether the fused kernel's KV write is the pool's own: fp8 DSA rows."""
    pool = get_token_to_kv_pool()
    return (
        pool.use_dsa and pool.supports_external_mla_kv_write and pool.dtype == fp8_dtype
    )


def _dcp_owned_cache_loc(forward_batch: ForwardBatch) -> torch.Tensor:
    """``out_cache_loc`` as this rank's KV rows, by the pool's own mapping.

    Computed once per batch. A memo from a warmup run is not reused under graph
    capture, where it would be a constant in the graph.
    """
    loc = forward_batch.out_cache_loc
    capturing = torch.cuda.is_current_stream_capturing()
    memo = getattr(forward_batch, "_dcp_owned_cache_loc", None)
    if memo is None or memo[0] is not loc or memo[1] != capturing:
        memo = (loc, capturing, get_token_to_kv_pool().owned_write_rows(loc))
        forward_batch._dcp_owned_cache_loc = memo
    return memo[2]


def _dcp_fused_rope_cat_and_cache(
    attn: DeepseekV2AttentionMLA,
    q_nope_out: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    """RoPE, the fp8 ``[q_nope | q_pe]`` row the asm attention reads, and this
    rank's share of the KV write, in one AITER kernel."""
    q8, _, _, _ = fused_qk_rope_cat_and_cache_mla(
        q_nope_out,
        q_pe,
        k_nope,
        k_pe,
        get_token_to_kv_pool().get_key_buffer(attn.attn_mqa.layer_id),
        _dcp_owned_cache_loc(forward_batch),
        positions,
        attn.rotary_emb.cos_cache,
        attn.rotary_emb.sin_cache,
        attn.attn_mqa.k_scale,
        attn.rotary_emb.is_neox_style,
        # set_mla_kv_buffer casts the fp8 DSA rows without a scale.
        apply_scale=False,
        q_out_dtype=fp8_dtype,
    )
    return q8


def _can_fuse_bmm_rope_cat_and_cache(attn: DeepseekV2AttentionMLA) -> bool:
    """Whether one AITER kernel can do the q absorb, the RoPE and the KV write.

    Those are otherwise two launches -- ``rocm_absorb_q_bmm`` in prepare and
    ``_fused_rope_cat_and_cache`` in core -- and at decode shapes each fills
    well under half the CUs, so a fused grid runs them side by side instead of
    back to back. Every term below mirrors a branch one of those two would
    otherwise have taken, so the fused path is only chosen where it is exactly
    equivalent.

    The caller adds one more term it alone can see: DCP q replication splits the
    absorb across a different weight, which this kernel does not carry.

    DCP is excluded outright: its decode phase all-gathers q_nope_out and q_pe
    before core runs, and this path has no q_nope_out to hand it -- the absorb
    has not happened yet.
    """
    return (
        _use_aiter_gfx95
        and attn.dcp_size == 1
        and attn.w_kc.dtype == torch.float8_e4m3fn
        and attn.rotary_emb is not None
        and attn._skip_rope_for_dsa_tilelang_fused()
        and attn.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and not attn.use_deep_gemm_bmm
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and not is_kv_b_lora_active(attn)
    )


def _fused_bmm_rope_cat_and_cache(
    attn: DeepseekV2AttentionMLA,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """q absorb + RoPE + concat + KV-cache write in one AITER kernel.

    Takes q_nope un-absorbed: the BMM ``rocm_absorb_q_bmm`` would have done is
    the first half of this kernel's grid.
    """
    kv_cache_dtype = fp8_dtype if attn.kv_cache_dtype == "fp8_e4m3" else q_nope.dtype
    # Same weights and group size the fp8 branch of rocm_absorb_q_bmm passes to
    # batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant;
    # that call takes q_nope as (B, QH, P) and transposes internally, while this
    # kernel wants (QH, B, P) up front.
    return fused_fp8_bmm_rope_cat_and_cache_mla(
        q_nope.transpose(0, 1),
        attn.w_kc.transpose(-1, -2),
        attn.w_scale,
        q_pe,
        k_nope,
        k_pe,
        get_kv_layers().read(attn.attn_mqa.layer_id).key(),
        out_cache_loc,
        positions,
        attn.rotary_emb.cos_cache,
        attn.rotary_emb.sin_cache,
        group_size=128,
        k_scale=attn.attn_mqa.k_scale,
        is_neox=attn.rotary_emb.is_neox_style,
        q_out_dtype=kv_cache_dtype,
    )


class DeepseekMLARocmForwardMixin:
    """ROCm absorbed MLA with separate arithmetic and kernel selection.

    This path does not dispatch ``run_mla_indexer``, ``prepare_mla_qkv``, or
    ``project_mla_values``, and does not consult ``needs_unfused_mla_qkv``.
    Subclasses that customize those shared-path hooks must also customize this
    mixin's forward methods to support MLA_ROCM. ROCm dense MHA preparation
    does dispatch ``run_mla_indexer``.
    """

    save_kv_cache: bool = True

    def take_output_gate_for_v_absorb(
        self, rows: int, width: int
    ) -> Optional[torch.Tensor]:
        """A [rows, width] output gate for the v absorb to apply in its epilogue,
        or None (the default: this attention has no such gate)."""
        return None

    def take_output_gate_for_dcp_combine(
        self, rows: int, width: int
    ) -> Optional[torch.Tensor]:
        """A [rows, width] output gate for dcp_ll_push_combine to apply in its
        epilogue, or None (the default: this attention has no such gate)."""
        return None
    def _dcp_asm_mla_eligible(self: DeepseekV2AttentionMLA, q_nope) -> bool:
        from sglang.kernels.ops.attention.dsa.asm_sparse_mla_dcp import (
            ASM_KV_LORA_RANK,
            ASM_MAX_ROWS,
            ASM_NUM_HEADS,
            ASM_ROPE_DIM,
            asm_sparse_mla_dcp_available,
        )

        if q_nope.shape[0] > ASM_MAX_ROWS:
            return False
        eligible = getattr(self, "_dcp_asm_mla_ok", None)
        if eligible is None:
            eligible = (
                _use_aiter_gfx95
                and self.dcp_size > 1
                and self.save_kv_cache
                and self.rotary_emb is not None
                and _dcp_fused_kv_write_matches_pool()
                and self._dcp_q_gather_dtype() == torch.float8_e4m3fn
                and self.num_local_heads * self.dcp_size == ASM_NUM_HEADS
                and self.kv_lora_rank == ASM_KV_LORA_RANK
                and self.qk_rope_head_dim == ASM_ROPE_DIM
                and self.w_kc_qrep is not None
            )
            if eligible and not asm_sparse_mla_dcp_available():
                print_warning_once(
                    "DCP owned sparse MLA: aiter has no non-persistent fp8 qh64 "
                    "MLA asm kernel, so the owned route runs the Triton kernel."
                )
                eligible = False
            self._dcp_asm_mla_ok = eligible
        return eligible

    def forward_absorb_rocm_prepare(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.model_executor.runner import get_is_capture_mode

        q_replicate_active = (
            self.is_dcp_q_replicate_phase(forward_batch) and self._dcp_q_replicated()
        )
        q_lora = None
        topk_indices = None
        q_nope_out_pre = None
        _topk_ag_slot: list = []
        # A monokernel plugin that already ran the projection front (fused_qkv_a,
        # the q / kv norms, q_b: ``_mono_pre``) hands its outputs in.
        pre = self.__dict__.get("_mono_pre")
        if self.q_lora_rank is not None and pre is not None:
            q = pre["q"].view(-1, self.num_local_heads, self.qk_head_dim)
            latent_cache = pre["latent"]
            k_nope = pre["k_nope"].unsqueeze(1)
            q_lora = pre["q_lora"]
            # a forward that stopped between prepare and core must not make this
            # one skip its KV write
            self.__dict__.pop("_mla_kv_saved", None)
            if self.should_run_indexer(prev_topk_indices):
                front_kv_store = _front_kv_store_ok(self, forward_batch)
                with defer_dsa_kv_store() if front_kv_store else nullcontext():
                    if front_kv_store:
                        # the indexer reads no MLA KV, so the write rides its front
                        # launch and core skips its store
                        get_kv_layers().layer(self.attn_mqa.layer_id).store_mla(
                            self.attn_mqa,
                            KVWriteLoc.for_layer(forward_batch, self.attn_mqa),
                            k_nope,
                            latent_cache[..., self.kv_lora_rank :].unsqueeze(1),
                        )
                    topk_indices = self.indexer(
                        x=hidden_states,
                        q_lora=q_lora,
                        positions=positions,
                        forward_batch=forward_batch,
                        layer_id=self.layer_id,
                    )
                if front_kv_store:
                    self.__dict__["_mla_kv_saved"] = True
            else:
                topk_indices = maybe_capture_indexer_topk(
                    self.layer_id, prev_topk_indices
                )
        elif self.q_lora_rank is not None:
            self.__dict__.pop("_mla_kv_saved", None)
            self.attn_mqa.__dict__.pop("_dcp_prefetched_kv", None)
            q, latent_cache = (
                get_attn_tp_context()
                .fetch_qkv_latent()
                .split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            )
            k_nope = latent_cache[..., : self.kv_lora_rank]

            # Prefer single-launch fused_qk_rmsnorm_bf16 over alt_stream fork/join
            # on ROCm BF16 layers (cuts 2 graph barriers + 1 launch per DSA layer).
            if _use_aiter_gfx95 and self.q_b_proj.weight.dtype == torch.uint8:
                q, _, k_nope, *_ = fused_rms_mxfp4_quant(
                    q,
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                    k_nope,
                    self.kv_a_layernorm.weight,
                    self.kv_a_layernorm.variance_epsilon,
                )
            elif _use_aiter_gfx95 and _is_block_scale_fp8(self.q_b_proj):
                emit_transposed_scale = emit_transposed_bpreshuffle_scale(
                    q.shape[0],
                    on_bpreshuffle_gfx95=_use_aiter_bpreshuffle_gfx95,
                )
                if self.use_dsa:
                    q_quanted, q_lora, k_nope, _ = fused_rms_fp8_group_quant(
                        q,
                        self.q_a_layernorm.weight,
                        self.q_a_layernorm.variance_epsilon,
                        k_nope,
                        self.kv_a_layernorm.weight,
                        self.kv_a_layernorm.variance_epsilon,
                        group_size=128,
                        dtype_quant=torch.float8_e4m3fn,
                        res1=None,
                        output_unquantized_inp1=True,
                        transpose_scale=emit_transposed_scale,
                    )
                    if emit_transposed_scale:
                        q_quanted = view_aiter_fused_rms_transposed_fp8_scale_tuple(
                            q_quanted
                        )
                    elif _use_aiter_bpreshuffle_gfx95:
                        q_quanted = materialize_bpreshuffle_fp8_scale_tuple(q_quanted)
                    q = q_quanted
                else:
                    q, _, k_nope, _ = fused_rms_fp8_group_quant(
                        q,
                        self.q_a_layernorm.weight,
                        self.q_a_layernorm.variance_epsilon,
                        k_nope,
                        self.kv_a_layernorm.weight,
                        self.kv_a_layernorm.variance_epsilon,
                        group_size=128,
                        dtype_quant=torch.float8_e4m3fn,
                        res1=None,
                        output_unquantized_inp1=False,
                        transpose_scale=emit_transposed_scale,
                    )
                    if emit_transposed_scale:
                        q = view_aiter_fused_rms_transposed_fp8_scale_tuple(q)
                    elif _use_aiter_bpreshuffle_gfx95:
                        q = materialize_bpreshuffle_fp8_scale_tuple(q)
            elif _use_aiter:
                q, k_nope = fused_qk_rmsnorm_bf16(
                    q,
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                    k_nope,
                    self.kv_a_layernorm.weight,
                    self.kv_a_layernorm.variance_epsilon,
                )
            elif self.alt_stream is not None and get_is_capture_mode():
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                q = self.q_a_layernorm(q)
                with torch.cuda.stream(self.alt_stream):
                    k_nope = self.kv_a_layernorm(k_nope)
                current_stream.wait_stream(self.alt_stream)
            else:
                q = self.q_a_layernorm(q)
                k_nope = self.kv_a_layernorm(k_nope)

            # q_lora needed by indexer
            if self.use_dsa:
                if q_lora is None:
                    q_lora = q

            # overlap q_b_proj and indexer during decode
            if (
                self.alt_stream is not None
                and get_is_capture_mode()
                and forward_batch.forward_mode.is_decode_or_idle()
                and q_lora is not None
                and not q_replicate_active
            ):
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                with torch.cuda.stream(self.alt_stream):
                    k_nope = k_nope.unsqueeze(1)
                    q = self.q_b_proj_forward(q)
                if self.should_run_indexer(prev_topk_indices):
                    topk_indices = self.indexer(
                        x=hidden_states,
                        q_lora=q_lora,
                        positions=positions,
                        forward_batch=forward_batch,
                        layer_id=self.layer_id,
                    )
                else:
                    # skip_topk reuses prev layer's indices; mirror into this
                    # layer's slot so the captured buffer matches what's used.
                    topk_indices = maybe_capture_indexer_topk(
                        self.layer_id, prev_topk_indices
                    )
                current_stream.wait_stream(self.alt_stream)
            else:
                k_nope = k_nope.unsqueeze(1)
                run_idx = q_lora is not None and self.should_run_indexer(
                    prev_topk_indices
                )
                merged_qb_w = (
                    getattr(self, "q_b_wq_b_qrep_weight", None)
                    if q_replicate_active
                    and run_idx
                    and envs.SGLANG_ROCM_K3_MERGED_MLA_FRONT.get()
                    and getattr(self.indexer, "rocm_nope_prologue", None) is not None
                    and self.indexer.rocm_nope_prologue.applies(
                        hidden_states,
                        forward_batch,
                        False,
                        getattr(self.indexer, "weights_proj_lora", None),
                    )
                    else None
                )
                dcp_prefetch_ctx = (
                    _dcp_kv_prefetch_setup(self, forward_batch, q.shape[0], q.dtype)
                    if not q_replicate_active
                    and merged_qb_w is None
                    and not get_is_capture_mode()
                    else None
                )
                if dcp_prefetch_ctx is not None:
                    from sglang.srt.layers.attention.dsa import dsa_backend_hip

                    _pf_backend, _pf_meta, _pf_kv, _pf_stream = dcp_prefetch_ctx
                    _pf_num_q = q.shape[0]
                    # Write this layer's MLA KV up front so the side stream can
                    # all-gather 656-B KV rows during filter_topk / q_b_proj / bmm.
                    get_kv_layers().layer(self.attn_mqa.layer_id).store_mla(
                        self.attn_mqa,
                        KVWriteLoc.for_layer(forward_batch, self.attn_mqa),
                        k_nope,
                        latent_cache[..., self.kv_lora_rank :].unsqueeze(1),
                    )
                    self.__dict__["_mla_kv_saved"] = True
                    _pf_slot = None

                    def _launch_dcp_kv_prefetch():
                        nonlocal _pf_slot
                        if _pf_slot is not None:
                            return _pf_slot
                        main_s = torch.cuda.current_stream(_pf_kv.device)
                        ev_in = torch.cuda.Event()
                        ev_in.record(main_s)
                        with torch.cuda.stream(_pf_stream):
                            _pf_stream.wait_event(ev_in)
                            g_kv, g_remap = dsa_backend_hip.dcp_gather_kv_cache_raw(
                                _pf_backend, _pf_kv, forward_batch, _pf_meta, _pf_num_q
                            )
                            ev_done = torch.cuda.Event()
                            ev_done.record(_pf_stream)
                        _pf_slot = [g_kv, g_remap, ev_done]
                        self.attn_mqa.__dict__["_dcp_prefetched_kv"] = _pf_slot
                        return _pf_slot

                    if q_lora is not None:
                        if run_idx:
                            self.indexer.__dict__["_on_post_index_gather"] = (
                                _launch_dcp_kv_prefetch
                            )
                            if _overlap_dsa_topk_ag_enabled():
                                self.indexer.__dict__["_async_dcp_topk_ag_ctx"] = (
                                    _pf_stream,
                                    _topk_ag_slot,
                                )
                            try:
                                topk_indices = self.indexer(
                                    x=hidden_states,
                                    q_lora=q_lora,
                                    positions=positions,
                                    forward_batch=forward_batch,
                                    layer_id=self.layer_id,
                                )
                            finally:
                                self.indexer.__dict__.pop("_on_post_index_gather", None)
                                self.indexer.__dict__.pop(
                                    "_async_dcp_topk_ag_ctx", None
                                )
                        else:
                            topk_indices = maybe_capture_indexer_topk(
                                self.layer_id, prev_topk_indices
                            )
                    # If the indexer took a non-filter path (e.g. short context),
                    # still launch the KV gather now to overlap q_b_proj + bmm.
                    try:
                        _launch_dcp_kv_prefetch()
                        q = self.q_b_proj_forward(q)
                    except BaseException:
                        if _topk_ag_slot:
                            _, _topk_dst_keepalive, _ag_stream = _topk_ag_slot.pop()
                            torch.cuda.current_stream(_ag_stream.device).wait_stream(
                                _ag_stream
                            )
                            del _topk_dst_keepalive
                        raise
                else:
                    if merged_qb_w is not None:
                        qb_rows = self.q_b_proj_qrep_weight.shape[0]
                        qb_all = a16w16_linear(q, merged_qb_w)
                        q = qb_all[..., :qb_rows].view(
                            -1,
                            self.num_local_heads * self.dcp_size,
                            self.qk_head_dim,
                        )
                        self.indexer.__dict__["_merged_stage2_q"] = qb_all[..., qb_rows:]
                    elif q_replicate_active:
                        q = a16w16_linear(q, self.q_b_proj_qrep_weight).view(
                            -1,
                            self.num_local_heads * self.dcp_size,
                            self.qk_head_dim,
                        )
                    else:
                        q = self.q_b_proj_forward(q)

                    overlap_qrep_bmm = (
                        q_replicate_active
                        and run_idx
                        and q_lora is not None
                        and (pre is None or "q_nope_out" not in pre)
                        and self.alt_stream is not None
                        and get_is_capture_mode()
                        and not is_in_tc_piecewise_cuda_graph()
                        and (
                            forward_batch.forward_mode.is_decode_or_idle()
                            or forward_batch.forward_mode.is_target_verify()
                        )
                    )
                    if overlap_qrep_bmm:
                        current_stream = torch.cuda.current_stream()
                        self.alt_stream.wait_stream(current_stream)
                        with torch.cuda.stream(self.alt_stream):
                            q_nope_alt = q[..., : self.qk_nope_head_dim]
                            q_nope_out_pre = q_nope_alt.new_empty(
                                q_nope_alt.shape[0],
                                q_nope_alt.shape[1],
                                self.kv_lora_rank,
                            )
                            if _use_gfx95_qrep_bmm_triton:
                                from sglang.kernels.ops.attention.dsa import (
                                    mla_v_absorb as _vab,
                                )

                                if _vab.qrep_bmm_covered(q_nope_alt, self.w_kc_qrep):
                                    _vab.mla_qrep_bmm(
                                        q_nope_alt, self.w_kc_qrep, q_nope_out_pre
                                    )
                                else:
                                    torch.bmm(
                                        q_nope_alt.transpose(0, 1),
                                        self.w_kc_qrep,
                                        out=q_nope_out_pre.transpose(0, 1),
                                    )
                            else:
                                torch.bmm(
                                    q_nope_alt.transpose(0, 1),
                                    self.w_kc_qrep,
                                    out=q_nope_out_pre.transpose(0, 1),
                                )

                    if q_lora is not None:
                        if run_idx:
                            front_kv_store = _front_kv_store_ok(self, forward_batch)
                            try:
                                with (
                                    defer_dsa_kv_store()
                                    if front_kv_store
                                    else nullcontext()
                                ):
                                    if front_kv_store:
                                        get_kv_layers().layer(
                                            self.attn_mqa.layer_id
                                        ).store_mla(
                                            self.attn_mqa,
                                            KVWriteLoc.for_layer(
                                                forward_batch, self.attn_mqa
                                            ),
                                            k_nope,
                                            latent_cache[
                                                ..., self.kv_lora_rank :
                                            ].unsqueeze(1),
                                        )
                                    topk_indices = self.indexer(
                                        x=hidden_states,
                                        q_lora=q_lora,
                                        positions=positions,
                                        forward_batch=forward_batch,
                                        layer_id=self.layer_id,
                                    )
                            finally:
                                self.indexer.__dict__.pop("_merged_stage2_q", None)
                            if front_kv_store:
                                self.__dict__["_mla_kv_saved"] = True
                        else:
                            topk_indices = maybe_capture_indexer_topk(
                                self.layer_id, prev_topk_indices
                            )
                    if overlap_qrep_bmm:
                        current_stream.wait_stream(self.alt_stream)
        else:
            if q_replicate_active:
                q = a16w16_linear(hidden_states, self.q_b_proj_qrep_weight).view(
                    -1,
                    self.num_local_heads * self.dcp_size,
                    self.qk_head_dim,
                )
            else:
                q = self.q_proj(hidden_states)[0].view(
                    -1, self.num_local_heads, self.qk_head_dim
                )
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            k_nope = latent_cache[..., : self.kv_lora_rank]
            k_nope = self.kv_a_layernorm(k_nope).unsqueeze(1)

        try:
            q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)

            # The fused kernel wins at decode-sized batches (decode, target verify,
            # draft extend); prefill shapes run faster as the two separate launches.
            # a monokernel plugin that ran q_nope @ w_kc hands q_nope_out in
            pre_qn = pre.get("q_nope_out") if pre is not None else None
            fuse_bmm_rope_cache = (
                pre_qn is None
                and not q_replicate_active
                and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
                and _can_fuse_bmm_rope_cat_and_cache(self)
            )

            pack_q8_for_asm = (
                q_replicate_active
                and not is_in_tc_piecewise_cuda_graph()
                and self._dcp_asm_mla_eligible(q_nope)
            )
            if pre_qn is not None:
                # the plugin's q_nope @ w_kc, already token-major
                q_nope_out = pre_qn
            elif q_nope_out_pre is not None:
                # overlapped on alt_stream while the indexer ran
                q_nope_out = q_nope_out_pre
            elif q_replicate_active and not is_in_tc_piecewise_cuda_graph():
                # Write token-major directly; a head-major result would need a full
                # [T, H, kv_lora_rank] transpose copy before attention.
                q_nope_out = q_nope.new_empty(
                    q_nope.shape[0], q_nope.shape[1], self.kv_lora_rank
                )
                if _use_gfx95_qrep_bmm_triton:
                    from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab

                    if _vab.qrep_bmm_covered(q_nope, self.w_kc_qrep):
                        _vab.mla_qrep_bmm(q_nope, self.w_kc_qrep, q_nope_out)
                    else:
                        torch.bmm(
                            q_nope.transpose(0, 1),
                            self.w_kc_qrep,
                            out=q_nope_out.transpose(0, 1),
                        )
                else:
                    torch.bmm(
                        q_nope.transpose(0, 1),
                        self.w_kc_qrep,
                        out=q_nope_out.transpose(0, 1),
                    )
            elif q_replicate_active:
                q_nope_out = (
                    torch.bmm(q_nope.transpose(0, 1), self.w_kc_qrep)
                    .transpose(0, 1)
                    .contiguous()
                )
            else:
                _kvb_q = None
                if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                    # Fork the kv_b q-correction A-step onto the LoRA side stream to overlap the bmm.
                    from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                        kv_b_lora_q_prepare,
                    )

                    _kvb_q = kv_b_lora_q_prepare(self, q_nope)

                if self.use_deep_gemm_bmm:
                    (
                        q_nope_val,
                        q_nope_scale,
                        masked_m,
                        expected_m,
                        aligned_m,
                    ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                        q_nope.transpose(0, 1)
                    )
                    q_nope_out = q_nope.new_empty(
                        (self.num_local_heads, aligned_m, self.kv_lora_rank)
                    )
                    deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                        (q_nope_val, q_nope_scale),
                        (self.w_kc, self.w_scale_k),
                        q_nope_out,
                        masked_m,
                        expected_m,
                    )
                    q_nope_out = q_nope_out[:, :expected_m, :]
                elif fuse_bmm_rope_cache:
                    # The absorb is the first half of the kernel core will run, and
                    # that kernel wants q_nope un-absorbed. Nothing to do here.
                    q_nope_out = None
                else:
                    q_nope_out = rocm_absorb_q_bmm(
                        self, q_nope, is_capture_mode=get_is_capture_mode()
                    )

                if q_nope_out is not None:
                    q_nope_out = q_nope_out.transpose(0, 1)
                    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                        from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                            kv_b_lora_q_apply,
                        )

                        q_nope_out = kv_b_lora_q_apply(self, q_nope, q_nope_out, _kvb_q)
                    elif is_kv_b_lora_active(self):
                        q_nope_out = apply_kv_b_lora_q_correction(
                            self, q_nope, q_nope_out
                        )

            if pack_q8_for_asm:
                # The fp8 asm attention reads one [T, H, kv_lora_rank + rope] row;
                # the KV write is done here, so core skips it.
                q8 = _dcp_fused_rope_cat_and_cache(
                    self, q_nope_out, q_pe, k_nope, k_pe, positions, forward_batch
                )
                q_nope_out, q_pe = q8.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            elif self._applies_rope_in_prepare(forward_batch):
                if not try_triton_rotary_embedding_module_hip(
                    self.rotary_emb, positions, q_pe, k_pe
                ):
                    q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
        except BaseException:
            if _topk_ag_slot:
                _, _topk_dst_keepalive, _ag_stream = _topk_ag_slot.pop()
                torch.cuda.current_stream(_ag_stream.device).wait_stream(_ag_stream)
                del _topk_dst_keepalive
            raise

        # Join any async DCP topk all-gather (+ cyclic unshuffle) launched on
        # the high-priority side stream before returning topk_indices or
        # issuing any downstream dcp_group collective.
        if _topk_ag_slot:
            ev_ag_done, _topk_dst_keepalive, _ag_stream = _topk_ag_slot.pop()
            torch.cuda.current_stream(q_pe.device).wait_event(ev_ag_done)
            del _topk_dst_keepalive

        # all_gather q_pe, q_nope_out,take tp8 as an example， q_pe [B, H, ROPE_DIM], q_nope_out [B, H, NOPE_DIM] gathered to [B, H * dcp_world_size, ROPE_DIM] [B, H * dcp_world_size, NOPE_DIM] for decode batch, and all gather k_pe, k_nope for extend batch.
        if self.dcp_size > 1:
            if self.is_dcp_mla_decode_phase(forward_batch):
                if not q_replicate_active:
                    q_nope_out, q_pe = all_gather_q_for_mla_decode(
                        q_nope_out=q_nope_out,
                        q_pe=q_pe,
                        dtype=self._dcp_q_gather_dtype(),
                    )
            elif forward_batch.forward_mode.is_extend():
                # Assemble the full sequence into dcp_kv_buffer, which the
                # backend attends over instead of the sharded local cache
                # (on gfx950, K3.1's sharded index-K backend gathers its own
                # cache; a gathered DSA prefill still reads this buffer).
                if (
                    not (_is_gfx95_supported and dsa_shards_index_k())
                    and forward_batch.attn_dcp_metadata is not None
                    and forward_batch.attn_dcp_metadata.dcp_kv_buffer is not None
                ):
                    all_gather_kv_cache_for_mla_extend(
                        get_token_to_kv_pool(),
                        self.attn_mqa,
                        forward_batch.extend_prefix_lens_cpu,
                        forward_batch.attn_dcp_metadata.dcp_local_prefix_kv_indices,
                        forward_batch.attn_dcp_metadata.dcp_extend_prefix_lens_sum,
                        forward_batch.attn_dcp_metadata.dcp_kv_buffer,
                        self.kv_lora_rank,
                        k_nope,
                        k_pe,
                    )
            else:
                logger.warning(
                    f"not supported forward_mode {forward_batch.forward_mode}"
                )

        return (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            forward_batch,
            zero_allocator,
            positions,
            topk_indices,
            llama_4_scaling,
            q_nope if fuse_bmm_rope_cache else None,
            pack_q8_for_asm,
        )

    def _applies_rope_in_prepare(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """Whether prepare applies rope; otherwise core or the backend fuses it."""
        force_rope_for_aiter_dcp_decode = (
            self.dcp_size > 1
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            and _use_aiter_gfx95
            and self.current_attention_backend
            not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        )
        return self.rotary_emb is not None and (
            force_rope_for_aiter_dcp_decode
            or (
                (not self._fuse_rope_for_trtllm_mla(forward_batch))
                and (not self._skip_rope_for_dsa_tilelang_fused())
                and (not self._skip_rope_for_aiter_fused_mla())
                and (not self._fuse_rope_for_gfx1250_mla(forward_batch))
                and (
                    not _use_aiter
                    or not _is_gfx95_supported
                    or self.use_dsa
                    or (
                        self.current_attention_backend
                        not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
                        and self.current_attention_backend != "aiter"
                    )
                )
            )
        )

    def forward_absorb_rocm_core(
        self: DeepseekV2AttentionMLA,
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        llama_4_scaling,
        q_nope_unabsorbed=None,
        asm_q8: bool = False,
    ):
        save_kv_cache = self.save_kv_cache
        # prepare already wrote this layer's MLA KV (_front_kv_store_ok)
        kv_saved = self.__dict__.pop("_mla_kv_saved", False)

        if self.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            if self._skip_rope_for_dsa_tilelang_fused() and self.rotary_emb is not None:
                if q_nope_unabsorbed is not None:
                    # prepare left the absorb to us: one kernel for the BMM,
                    # the RoPE and the KV write instead of two launches that
                    # each leave most of the machine idle.
                    q_cat, _, k_pe_fused, _ = _fused_bmm_rope_cat_and_cache(
                        self,
                        q_nope_unabsorbed,
                        q_pe,
                        k_nope,
                        k_pe,
                        positions,
                        forward_batch.out_cache_loc,
                    )
                else:
                    q_cat, _, k_pe_fused, _ = _fused_rope_cat_and_cache(
                        self,
                        q_nope_out,
                        q_pe,
                        k_nope,
                        k_pe,
                        positions,
                        forward_batch.out_cache_loc,
                    )
                save_kv_cache = False
                # Pass q_cat straight to attn_mqa with q_rope=None so the backend
                # reuses it as a zero-copy view instead of rebuilding a tensor
                # byte-identical to it -- one `CatArrayBatchedCopy` per layer per
                # step. Target-verify is the same absorbed shape as decode, just
                # more rows; real prefill keeps the split form because the Triton
                # sparse-MLA kernel reads q_nope/q_rope separately.
                if (
                    forward_batch.forward_mode.is_decode_or_idle()
                    or forward_batch.forward_mode.is_target_verify()
                ):
                    if llama_4_scaling is not None:
                        # llama_4_scaling applies only to the q_nope portion;
                        # mutate in place via the slice view of q_cat.
                        q_cat[..., : self.kv_lora_rank] *= llama_4_scaling
                    attn_output = self.attn_mqa(
                        q_cat,
                        None,
                        None,
                        forward_batch,
                        q_rope=None,
                        k_rope=k_pe_fused,
                        save_kv_cache=save_kv_cache,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
                else:
                    q_nope_fused = q_cat[..., : self.kv_lora_rank]
                    q_pe_fused = q_cat[..., self.kv_lora_rank :]
                    if llama_4_scaling is not None:
                        q_nope_fused *= llama_4_scaling
                    attn_output = self.attn_mqa(
                        q_nope_fused,
                        None,
                        None,
                        forward_batch,
                        q_rope=q_pe_fused,
                        k_rope=k_pe_fused,
                        save_kv_cache=save_kv_cache,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
            else:
                extra_args = {}
                if self._fuse_rope_for_trtllm_mla(forward_batch):
                    extra_args = {
                        "cos_sin_cache": self.rotary_emb.cos_sin_cache,
                        "is_neox": self.rotary_emb.is_neox_style,
                        "llama_4_scaling": llama_4_scaling,
                    }
                if self.is_dcp_mla_decode_phase(forward_batch):
                    # set return_lse=True to correct attn_output
                    attn_output, lse = self.attn_mqa_for_dcp_decode(
                        q_nope_out,
                        k_nope,
                        k_nope,
                        forward_batch,
                        q_rope=q_pe,
                        k_rope=k_pe,
                        # Prepare wrote the KV with the asm query or deferred indexer front.
                        save_kv_cache=save_kv_cache and not asm_q8 and not kv_saved,
                        asm_q8=asm_q8,
                        **extra_args,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
                else:
                    attn_output = self.attn_mqa(
                        q_nope_out,
                        k_nope,
                        k_nope,
                        forward_batch,
                        q_rope=q_pe,
                        k_rope=k_pe,
                        save_kv_cache=save_kv_cache and not kv_saved,
                        **extra_args,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
        elif (
            _use_aiter
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            and self.dcp_size > 1
        ):
            _cur_backend = get_attn_backend()
            if _cur_backend is not None and hasattr(_cur_backend, "resolve"):
                _cur_backend = _cur_backend.resolve(forward_batch.forward_mode)
            use_dcp_win = (
                forward_batch.forward_mode.is_target_verify()
                and self.attn_mqa_for_dcp_decode.sliding_window_size is not None
                and self.attn_mqa_for_dcp_decode.sliding_window_size > -1
                and getattr(_cur_backend, "mla_dcp_window_verify", None) is not None
            )
            if use_dcp_win:
                if llama_4_scaling is not None:
                    q_nope_out = q_nope_out * llama_4_scaling
                q = q_nope_out
            else:
                q = torch.cat([q_nope_out, q_pe], dim=-1)
                if llama_4_scaling is not None:
                    q[..., : self.kv_lora_rank] *= llama_4_scaling
            get_kv_layers().layer(self.attn_mqa.layer_id).store_mla(
                self.attn_mqa,
                KVWriteLoc.for_batch(forward_batch),
                k_nope,
                k_pe,
            )
            if forward_batch.forward_mode.is_target_verify() and not use_dcp_win:
                k_window = torch.cat([k_nope, k_pe], dim=-1)
                v_window = k_nope
            else:
                k_window = None
                v_window = None
            if use_dcp_win:
                self.attn_mqa_for_dcp_decode.__dict__["_dcp_win_q_rope"] = q_pe
            try:
                attn_output, lse = self.attn_mqa_for_dcp_decode(
                    q,
                    k_window,
                    v_window,
                    forward_batch,
                    save_kv_cache=False,
                    **(
                        dict(topk_indices=topk_indices)
                        if topk_indices is not None
                        else {}
                    ),
                )
            finally:
                if use_dcp_win:
                    self.attn_mqa_for_dcp_decode.__dict__.pop("_dcp_win_q_rope", None)
        else:
            _cur_backend = get_attn_backend()
            if _cur_backend is not None and hasattr(_cur_backend, "resolve"):
                _cur_backend = _cur_backend.resolve(forward_batch.forward_mode)
            use_split_draft_verify = (
                _use_aiter_gfx95
                and forward_batch.forward_mode.is_target_verify()
                and llama_4_scaling is None
                and getattr(_cur_backend, "verify_mla_draft_fwd", None) is not None
                and not (
                    self._skip_rope_for_aiter_fused_mla()
                    or self._fuse_rope_for_gfx1250_mla(forward_batch)
                )
            )
            if use_split_draft_verify:
                self.attn_mqa.__dict__["_draft_verify_split_rope"] = (
                    q_pe,
                    k_nope,
                    k_pe,
                )
                try:
                    attn_output = self.attn_mqa(
                        q_nope_out,
                        None,
                        None,
                        forward_batch,
                        save_kv_cache=save_kv_cache,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
                finally:
                    self.attn_mqa.__dict__.pop("_draft_verify_split_rope", None)
            else:
                if self._skip_rope_for_aiter_fused_mla() or self._fuse_rope_for_gfx1250_mla(
                    forward_batch
                ):
                    q, _, _, k = _fused_rope_cat_and_cache(
                        self,
                        q_nope_out,
                        q_pe,
                        k_nope,
                        k_pe,
                        positions,
                        forward_batch.out_cache_loc,
                    )
                    save_kv_cache = False
                else:
                    q = torch.cat([q_nope_out, q_pe], dim=-1)
                    k = torch.cat([k_nope, k_pe], dim=-1)

                # Apply llama 4 scaling if provided
                if llama_4_scaling is not None:
                    q *= llama_4_scaling

                attn_output = self.attn_mqa(
                    q,
                    k,
                    k_nope,
                    forward_batch,
                    save_kv_cache=save_kv_cache,
                    **(dict(topk_indices=topk_indices) if topk_indices is not None else {}),
                )

        # correct attn_output with respect to lse from other ranks
        if self.is_dcp_mla_decode_phase(forward_batch):
            attn_output = attn_output.view(
                -1,
                self.num_local_heads * self.dcp_size,
                self.kv_lora_rank,
            )
            if get_in_autotune_dummy_run():
                # The synthetic FlashInfer MoE autotune pass discards model
                # outputs. Avoid an unnecessary cross-node MNNVL exchange of
                # zero attention partials.
                attn_output = _select_local_dcp_heads_for_autotune(
                    attn_output, self.num_local_heads
                )
            else:
                dcp_comm_backend = get_parallel().dcp_comm_backend
                is_lse_base_on_e = self._dcp_lse_base_on_e(asm_q8)
                if self._dcp_project_before_merge():
                    # Project-before-merge: the LSE merge is linear in the
                    # partial output, so V-project every group head first and
                    # exchange v_head_dim instead of kv_lora_rank per head.
                    projected = self._dcp_project_partials(attn_output)
                    _dcp_gate = None
                    if dcp_comm_backend == "a2a" and dcp_ll_push_combine_covers(
                        projected, lse
                    ):
                        _dcp_gate = self.take_output_gate_for_dcp_combine(
                            projected.shape[0],
                            self.num_local_heads * self.v_head_dim,
                        )
                        lse_in = lse
                    else:
                        lse_in = lse.contiguous()
                    attn_bmm_output = dcp_a2a_lse_reduce(
                        projected,
                        lse_in,
                        get_parallel().dcp_group,
                        is_lse_base_on_e=is_lse_base_on_e,
                        comm_backend=dcp_comm_backend,
                        gate=_dcp_gate,
                    ).flatten(1, 2)
                    output, _ = self.o_proj(attn_bmm_output)
                    if self.next_skip_topk is None:
                        return output
                    if not self.next_skip_topk:
                        return output, None
                    return output, topk_indices
                if dcp_comm_backend in ("a2a", "fi_a2a"):
                    # A2A exchange of head partials + LSE, then local Triton combine.
                    attn_output = dcp_a2a_lse_reduce(
                        attn_output.contiguous(),
                        lse.contiguous(),
                        get_parallel().dcp_group,
                        is_lse_base_on_e=is_lse_base_on_e,
                        comm_backend=dcp_comm_backend,
                    )
                else:
                    attn_output = cp_lse_ag_out_rs_mla(
                        attn_output,
                        lse,
                        get_parallel().dcp_group,
                        is_lse_base_on_e=is_lse_base_on_e,
                    )
                    attn_output = attn_output.transpose(0, 1)
        attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)

        _kvb_v = None
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Fork the kv_b v-correction A-step onto the LoRA side stream to overlap the bmm.
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_prepare,
            )

            _kvb_v = kv_b_lora_v_prepare(self, attn_output)

        if self.use_deep_gemm_bmm:
            (
                attn_output_val,
                attn_output_scale,
                masked_m,
                expected_m,
                aligned_m,
            ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                attn_output.transpose(0, 1)
            )
            attn_bmm_output = attn_output.new_empty(
                (self.num_local_heads, aligned_m, self.v_head_dim)
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (attn_output_val, attn_output_scale),
                (self.w_vc, self.w_scale_v),
                attn_bmm_output,
                masked_m,
                expected_m,
            )
            attn_bmm_output = (
                attn_bmm_output[:, :expected_m, :].transpose(0, 1).flatten(1, 2)
            )
        else:
            attn_bmm_output = rocm_absorb_v_bmm(self, attn_output)

        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_apply,
            )

            attn_bmm_output = kv_b_lora_v_apply(
                self, attn_output, attn_bmm_output, _kvb_v
            )
        elif is_kv_b_lora_active(self):
            attn_bmm_output = apply_kv_b_lora_v_correction(
                self, attn_output, attn_bmm_output
            )
        output, _ = self.o_proj(attn_bmm_output)

        if self.next_skip_topk is None:
            return output

        # Return topk_indices for the next layer when enabling index cache
        if not self.next_skip_topk:
            return output, None
        else:
            return output, topk_indices

    def _dcp_q_gather_dtype(self: DeepseekV2AttentionMLA) -> Optional[torch.dtype]:
        """FP8 KV dtype to gather q in, or None to gather it as computed.

        The DCP Triton sparse-MLA kernel is then the only reader of the gathered
        q, and it casts q to the KV dtype on load anyway: casting before the
        wire halves the bytes without changing a single dot-product input.
        """
        if not (self.use_dsa and self.current_attention_backend == "dsa"):
            return None
        kernel = get_exec().kernel
        if (
            kernel.dsa_prefill_backend != "triton"
            or kernel.dsa_decode_backend != "triton"
        ):
            return None
        dtype = get_token_to_kv_pool().dtype
        if dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return None
        return dtype

    def _dcp_project_before_merge(self: DeepseekV2AttentionMLA) -> bool:
        return dcp_projects_before_merge(
            w_vc_replicated=self.w_vc_qrep is not None,
            o_proj_unquantized=isinstance(
                self.o_proj.quant_method, UnquantizedLinearMethod
            ),
            kv_b_lora_active=is_kv_b_lora_active(self)
            or _SGLANG_EXPERIMENTAL_LORA_OPTI,
        )

    def dcp_owned_route(self: DeepseekV2AttentionMLA) -> DcpOwnedRoute:
        """The owned DCP route this layer takes, for the DSA backend to price
        its gathered prefill against."""
        return DcpOwnedRoute(
            v_head_dim=self.v_head_dim,
            project_before_merge=self._dcp_project_before_merge(),
            q_all_gather=not self._dcp_q_replicated(),
            ag_rs_merge=get_parallel().dcp_comm_backend not in ("a2a", "fi_a2a"),
        )

    def _dcp_q_replicated(self: DeepseekV2AttentionMLA) -> bool:
        """Whether --dcp-replicate-q-proj built this layer's full-head Q weights,
        so the owned DCP route builds every head's query without a gather."""
        return (
            not self.use_deep_gemm_bmm
            and self.w_kc_qrep is not None
            and self.q_b_proj_qrep_weight is not None
        )

    def _dcp_project_partials(
        self: DeepseekV2AttentionMLA, attn_output: torch.Tensor
    ) -> torch.Tensor:
        projected = attn_output.new_empty(
            attn_output.shape[0], attn_output.shape[1], self.v_head_dim
        )
        if _use_gfx95_qrep_bmm_triton and not is_in_tc_piecewise_cuda_graph():
            from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab

            if _vab.qrep_bmm_covered(attn_output, self.w_vc_qrep):
                _vab.mla_qrep_bmm(attn_output, self.w_vc_qrep, projected)
                return projected
        torch.bmm(
            attn_output.transpose(0, 1), self.w_vc_qrep, out=projected.transpose(0, 1)
        )
        return projected

    def _dcp_lse_base_on_e(self: DeepseekV2AttentionMLA, asm_q8: bool) -> bool:
        # The asm owned attention returns a natural-log LSE.
        return is_mla_dcp_lse_base_on_e(self.current_attention_backend) or asm_q8

    def _skip_rope_for_dsa_tilelang_fused(self: DeepseekV2AttentionMLA) -> bool:
        """
        Check if we should skip rope and use fused rope+cache path for TileLang/Triton DSA on gfx95.
        """
        # The fused write targets the unsharded loc and its core path takes no LSE.
        return (
            _use_aiter_gfx95
            and self.dcp_size == 1
            and self.current_attention_backend == "dsa"
            and (
                get_exec().kernel.dsa_decode_backend in ("tilelang", "triton")
                or get_exec().kernel.dsa_prefill_backend in ("tilelang", "triton")
            )
        )

    def _fuse_rope_for_gfx1250_mla(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """Skip rope in prepare and fuse it with the KV-cache write in core on gfx1250."""
        # The platform term goes first: other platforms never look up the KV pool.
        return (
            _use_gfx1250_fused_mla_rope
            and forward_batch.forward_mode.is_decode()
            and self.current_attention_backend in _GFX1250_FUSED_ROPE_BACKENDS
            and not self.use_dsa
            and self.dcp_size == 1
            # The kernel applies a plain rope from its cos_sin_cache; subclasses such
            # as Bailing's video mrope compute theirs differently.
            and type(self.rotary_emb)
            in (RotaryEmbedding, DeepseekScalingRotaryEmbedding)
            # The kernel accepts only a bf16 or fp8 pool.
            and get_token_to_kv_pool().dtype in (torch.bfloat16, fp8_dtype)
        )

    def _skip_rope_for_aiter_fused_mla(self: DeepseekV2AttentionMLA) -> bool:
        """
        Skip rope in prepare and let the fused kernel in forward_absorb_rocm_core handle it,
        when running aiter-backend MLA on gfx95 (i.e., the `else` branch in
        forward_absorb_rocm_core that calls fused_qk_rope_cat_and_cache_mla).

        A layer without a rotary_emb has nothing to fuse: that branch reads
        rotary_emb.cos_cache, so skipping the standalone rope there ends in
        AttributeError on None. Kimi-K3 has such layers.
        """
        # NoPE models (rotary_emb=None, e.g. Kimi-K3) have no rope for the
        # fused kernel to apply; keep both prepare and core on the plain path.
        return (
            _use_aiter_gfx95
            and self.current_attention_backend == "aiter"
            and self.rotary_emb is not None
        )
