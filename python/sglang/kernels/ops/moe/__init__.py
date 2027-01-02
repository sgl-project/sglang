"""Mixture-of-Experts routing / bookkeeping kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels import spec
from sglang.kernels.fused_op import register_cuda_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

if TYPE_CHECKING:
    import torch

_SM120 = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))})

for _op, _mod, _caps in (
    ("moe.ep_scatter_sail", "ep_moe_kernels", spec.CUDA_ONLY),
    ("moe.ep_gather", "ep_moe_kernels", spec.CUDA_ONLY),
    ("moe.moe_finalize_gate_add", None, spec.CUDA_ONLY),
    ("moe.pack_shared_routed", "ergo", spec.CUDA_OR_HIP),
    ("moe.expert_rmsnorm_weighted_sum_indexed", "ep_moe_kernels", spec.CUDA_OR_HIP),
    ("moe.shared_expert_gate", None, spec.CUDA_SM90_PLUS),
    ("moe.beam_decode_gemv", None, spec.CUDA_SM103_ONLY),
):
    register_op(_op, KernelBackend.TRITON, _caps, module=_mod)
del _op, _mod, _caps

register_op(
    "moe.clover_block_coreset",
    KernelBackend.TRITON,
    spec.CUDA_SM9X_SM10X,
    target="sglang.kernels.ops.moe.clover_coreset_triton:clover_block_coreset_triton",
)
register_op(
    "moe.bf16_mega_gate", KernelBackend.DEEPGEMM, spec.CUDA_SM10X, module="mega_gate"
)

for _op in ("moe.prims_ts_token_routes", "moe.expert_rmsnorm_permuted_routes"):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="prims_ts_routes")
del _op

register_op(
    "moe.moe_align_block_size",
    KernelBackend.AOT,
    frozenset({CapabilityRequirement.HIP, CapabilityRequirement.MUSA}),
    target="sgl_kernel:moe_align_block_size",
)
for _op in ("moe.moe_align_block_size", "moe.moe_align_single_cta"):
    register_op(_op, KernelBackend.JIT, spec.CUDA_ONLY, module="moe_align")
del _op
register_op(
    "moe.moe_align_block_size",
    KernelBackend.TORCH,
    frozenset({CapabilityRequirement.MLU}),
    target="sglang.kernels.ops.moe.moe_align_mlu:moe_align_block_size_mlu",
)
register_op(
    "moe.simulate_round_robin_routing",
    KernelBackend.TRITON,
    frozenset({CapabilityRequirement.MLU}),
    module="round_robin_mlu",
)
register_op(
    "moe.topk_softmax",
    KernelBackend.AOT,
    spec.HIP_ONLY,
    target="sgl_kernel:topk_softmax",
)

register_op("moe.cutlass_prepare_moe_input", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("moe.shuffle_weighted_sum", KernelBackend.JIT, spec.CUDA_ONLY)

register_op(
    "moe.gguf_moe_a8_vec", KernelBackend.JIT, spec.CUDA_ONLY, module="gguf_moe_vec"
)

register_op(
    "moe.apply_gguf_moe_weights",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="gguf_moe_weights",
)

register_op(
    "moe.apply_gguf_moe_weights",
    KernelBackend.AOT,
    module="gguf_moe_weights_aot",
    capabilities=frozenset({CapabilityRequirement.MUSA}),
)
register_op(
    "moe.compute_cutlass_w4a8_moe_input_scale",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="ep_moe_kernels",
)
register_op(
    "moe.relu2_row_masked",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="ep_moe_kernels",
)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
    pad_sorted_token_ids: bool = False,
    ignore_invalid_expert: bool = False,
) -> None:
    """Align and sort expert token ids into block-padded output buffers."""
    from sglang.srt.platforms import current_platform

    if current_platform.is_cuda():
        from sglang.kernels.ops.moe.moe_align import moe_align_block_size as kernel

        return kernel(
            topk_ids.contiguous(),
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            pad_sorted_token_ids,
            ignore_invalid_expert=ignore_invalid_expert,
        )
    from sgl_kernel import moe_align_block_size as kernel

    if ignore_invalid_expert:
        return kernel(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            pad_sorted_token_ids,
            ignore_invalid_expert,
        )
    return kernel(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias: Optional[torch.Tensor] = None,
) -> None:
    """Compute top-k softmax routing weights/ids for MoE."""
    return get_kernel("moe.topk_softmax")(
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        moe_softcapping,
        correction_bias,
    )


__all__ = ["moe_align_block_size", "topk_softmax"]


# Triton kernels migrated from srt/layers/moe (RFC #29630, Phase 2.5);
# registered for inventory. Import them from their modules.
_PHASE25_TRITON_KERNELS = [
    ("ep_moe_kernels", "deepep_run_moe_deep_preprocess"),
    ("ep_moe_kernels", "deepep_permute_triton_kernel"),
    ("ep_moe_kernels", "deepep_post_reorder_triton_kernel"),
    ("fused_moe_triton_kernels", "invoke_fused_moe_kernel"),
    ("fused_moe_triton_kernels", "fused_moe_kernel"),
    ("fused_moe_triton_kernels", "fused_moe_kernel_gptq_awq"),
    ("mxfp8_moe_amd_gfx95", "fused_experts_mxfp8"),
    ("router", "fused_moe_router_shim"),
    ("deepep_waterfill_kernels", "materialize_waterfill_dispatch_fused"),
    ("fill_padded_rows", "_fill_padded_rows"),
    ("moe_fused_mul_sum", "moe_fused_mul_sum"),
]
for _mod, _fn in _PHASE25_TRITON_KERNELS:
    register_op(
        f"moe.{_fn.lstrip('_')}",
        KernelBackend.TRITON,
        target=f"sglang.kernels.ops.moe.{_mod}:{_fn}",
    )
del _mod, _fn

# Pairwise align for tiny routing tensors with many expert buckets.
register_op("moe.moe_align_small_numel", KernelBackend.TRITON, spec.CUDA_ONLY)

# One gather for a quantized activation and its group scales: replaces the pair
# of shuffle_rows launches the cutlass fp8 blockwise MoE used to walk the same
# dst2src map with. Byte-identical to those calls.
register_op("moe.shuffle_rows_with_scales", KernelBackend.TRITON, spec.CUDA_ONLY)
register_op("moe.eplb_copy_rows", KernelBackend.TRITON, spec.CUDA_ONLY)

# EPLB logical->physical expert id remap fused with the per-expert count.
for _op in ("moe.eplb_map_and_record", "moe.record_physical_counts"):
    register_op(_op, KernelBackend.TRITON, module="eplb_map_record")
del _op


# Kernels introduced with Kimi-K3, inventoried by logical operator group.
register_op(
    "moe.situ_and_mul_masked_post_quant",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="kimi_k3_situ_and_mul_quant",
)

register_op(
    "moe.sigmoid_topk_mega_pre_dispatch",
    KernelBackend.JIT,
    spec.CUDA_SM90_PLUS,
)


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "moe.gemma_routing_post_topk",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="gemma4_routing",
)
register_op("moe.w4a16_expert_routing", KernelBackend.TRITON, spec.HIP_ONLY)
register_op("moe.gemma4_fused_routing", KernelBackend.TRITON, module="gemma4_routing")
for _op, _caps in (
    ("moe.mask_topk_ids", spec.CUDA_OR_HIP),
    ("moe.mask_topk_ids_to_int64", spec.CUDA_ONLY),
    ("moe.hash_topk", spec.CUDA_OR_HIP),
    ("moe.mega_moe_pre_dispatch", spec.CUDA_OR_HIP),
):
    register_op(_op, KernelBackend.JIT, _caps, module="dsv4")
del _op, _caps
register_op(
    "moe.megamoe_route_stage_nvfp4",
    KernelBackend.JIT,
    spec.CUDA_SM100_PLUS,
    target="sglang.kernels.ops.moe.megamoe_route_stage:route_and_stage_nvfp4",
)
register_op(
    "moe.silu_and_mul_masked_post_quant",
    KernelBackend.JIT,
    spec.CUDA_OR_HIP,
    module="dsv4",
)
# DeepSeek-V4 aiter MegaMoE router front on gfx950 (AMDGPU inline asm).
for _fn in ("dsv4_mega_route_quant", "dsv4_mega_hash_route_quant"):
    register_op(
        f"moe.{_fn}",
        KernelBackend.TRITON,
        spec.HIP_ONLY,
        module="rocm_dsv4_mega_route",
    )
del _fn

# Muse Spark routing, built per layer: inventoried through its class methods.
register_cuda_fused_op(
    "moe.muse_spark_routing",
    "sglang.kernels.ops.moe.muse_spark_routing:FusedMuseSparkRouting",
    KernelBackend.JIT,
    KernelBackend.TRITON,
)
register_op(
    "moe.muse_spark_post_expert_finalize",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton:fused_post_expert_norm_weighted_sum",
)


# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
register_op(
    "moe.tlx_moe_mxfp4_sort_quant",
    KernelBackend.TLX,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.moe.tlx:moe_mxfp4_sort_quant",
)
register_op(
    "moe.tlx_moe",
    KernelBackend.TLX,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.moe.tlx_moe:moe",
)
# Muse Spark: the fused split-K router/pooler on the TLX main loop, beside the Triton kernel below.
register_op(
    "moe.joint_router_pooler_topk",
    KernelBackend.TLX,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.moe.joint_router_pooler_topk_fused:joint_router_pooler_topk_fused_tlx",
)
for _fn in ("moe_routing", "moe_router_topk_align", "tpmoe_mxfp4"):
    register_op(
        f"moe.tlx_{_fn}",
        KernelBackend.TLX,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.moe.tlx:{_fn}",
    )
del _fn


# Inkling2 on gfx950: decode-size front of AITER's fused MoE (route + top-8 + AITER's sorted layout + MX activation
# quantization in one launch); inkling2_moe_aiter calls it for 1-16 tokens.
register_op(
    "moe.inkling2_aiter_fused_front",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.moe.inkling2_aiter_front:fused_front",
)

# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
for _mod, _fn in (
    # FP32 router + BF16 pooler + sigmoid top-8 / RMSNorm epilogue
    ("router_pooler_topk", "router_pooler_topk"),
    # packed router/pooler split-K GEMM + top-8 / RMSNorm epilogue
    ("router_pooler_topk", "joint_router_pooler_topk"),
    # A4W4 MXFP4 experts for small verify batches (32 local experts, top-8)
    ("mxfp4_compact_a4_moe", "compact_a4_experts"),
):
    register_op(f"moe.{_fn}", KernelBackend.TRITON, spec.HIP_ONLY, module=_mod)
del _mod, _fn

# Muse Spark on gfx950 (MI355X): FlyDSL expert GEMMs and finalize (builders return the compiled launch).
for _mod, _fn in (
    # grouped expert GEMM, BF16 or row-major packed MXFP4 weights (gate/up and down)
    ("muse_moe_gemm", "launch_muse_moe_gemm"),
    # per-expert RMSNorm (with gain) + routing-weight reduction
    ("muse_moe_finalize", "build_finalize"),
    # split-K partial sum + SiLU-and-mul of the gate/up output
    ("muse_moe_finalize", "build_splitk_silu"),
):
    register_op(f"moe.{_fn}", KernelBackend.FLYDSL, spec.HIP_ONLY, module=_mod)
del _mod, _fn
# gfx942 (MI300X): the routed experts of a Quark MXFP4 layer, up to 64 rows a call;
# BF16 activations x MXFP4 weights read where the W4A16 fallback keeps them.
register_op("moe.w4a16_experts_gfx942", KernelBackend.FLYDSL, spec.HIP_ONLY)
register_op(
    "moe.multi_router_topk", KernelBackend.TRITON, spec.CUDA_ONLY, module="multi_router"
)
for _mod, _fn in (
    ("inkling2_experts_sm120", "nvfp4_routed_quantize"),
    ("inkling2_experts_sm120", "nvfp4_routed_swiglu_quantize"),
    ("inkling2_experts_sm120", "mxfp8_routed_quantize"),
    ("inkling2_experts_sm120", "mxfp8_routed_swiglu_quantize"),
    ("inkling2_moe_lowm_sm120", "route_topk_meta_lowm"),
    ("inkling2_moe_lowm_sm120", "route_metadata_lowm"),
    ("inkling2_moe_lowm_sm120", "nvfp4_quant_dedup_lowm"),
    ("inkling2_moe_lowm_sm120", "moe_combine_bf16"),
):
    register_op(
        f"moe.inkling2_{_fn}_sm120",
        KernelBackend.JIT,
        spec.CUDA_SM12X,
        target=f"sglang.kernels.ops.moe.{_mod}:{_fn}",
    )
del _mod, _fn


for _name in ("dispatch", "grouped_w4a8_linear"):
    register_op(
        f"moe.vidu_s3_{_name}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.moe.vidu_s3_moe:{_name}",
    )
del _name

# gpt-oss per-tensor FP8 (W8A8) expert GEMM on gfx1250 (Gluon).
register_op(
    "moe.moe_gemm_a8w8_gfx1250",
    KernelBackend.TRITON,
    spec.HIP_ONLY,
    target="sglang.kernels.ops.moe.gluon_moe_gfx1250.moe_gemm_a8w8:moe_gemm_a8w8",
)
register_op("moe.routed_bf16_sm120", KernelBackend.JIT, _SM120)
register_op("moe.mxfp4_decode_moe", KernelBackend.JIT, spec.CUDA_SM100_OR_SM103)
register_op("moe.mxfp4_prefill_moe", KernelBackend.JIT, spec.CUDA_SM100_OR_SM103)

for _fn in ("pack_bf16_to_8p4_coo", "reconstruct_bf16_from_8p4_coo"):
    register_op(f"moe.{_fn}", KernelBackend.TORCH, module="bispec_dual_fidelity")
del _fn
for _mod, _fn in (
    ("bispec_dual_fidelity", "bispec_narrow_moe_forward"),
    ("bispec_dual_fidelity", "bispec_full_moe_forward"),
    ("bispec_survival_router", "bispec_survival_route"),
):
    register_op(f"moe.{_fn}", KernelBackend.TRITON, spec.CUDA_ONLY, module=_mod)
del _mod, _fn
