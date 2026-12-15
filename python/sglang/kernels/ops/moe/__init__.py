"""Mixture-of-Experts routing / bookkeeping kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CUDA_OR_HIP,
    CUDA_SM10X,
    CUDA_SM12X,
    CUDA_SM90_PLUS,
    CUDA_SM100_PLUS,
    HIP_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

if TYPE_CHECKING:
    import torch

_SM120 = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))})

for _ep_op in ("ep_scatter_sail", "ep_gather"):
    _register_op(
        f"moe.{_ep_op}",
        KernelBackend.TRITON,
        module="ep_moe_kernels",
        capabilities=CUDA_ONLY,
    )
del _ep_op

_register_op("moe.moe_finalize_gate_add", KernelBackend.TRITON, capabilities=CUDA_ONLY)
_register_op(
    "moe.pack_shared_routed",
    KernelBackend.TRITON,
    module="ergo",
    capabilities=CUDA_OR_HIP,
)
_register_op(
    "moe.expert_rmsnorm_weighted_sum_indexed",
    KernelBackend.TRITON,
    module="ep_moe_kernels",
    capabilities=CUDA_OR_HIP,
)
_register_op(
    "moe.shared_expert_gate",
    KernelBackend.TRITON,
    capabilities=CUDA_SM90_PLUS,
)
_register_op(
    "moe.beam_decode_gemv",
    KernelBackend.TRITON,
    capabilities=frozenset(
        {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
    ),
)
_register_op(
    "moe.bf16_mega_gate",
    KernelBackend.DEEPGEMM,
    module="mega_gate",
    capabilities=CUDA_SM10X,
)

register_kernel(
    KernelSpec(
        op="moe.moe_align_block_size",
        backend=KernelBackend.AOT,
        target="sgl_kernel:moe_align_block_size",
    )
)
for _op in ("moe.moe_align_block_size", "moe.moe_align_single_cta"):
    _register_op(_op, KernelBackend.JIT, module="moe_align", capabilities=CUDA_ONLY)
del _op
register_kernel(
    KernelSpec(
        op="moe.topk_softmax",
        backend=KernelBackend.AOT,
        target="sgl_kernel:topk_softmax",
        capabilities=HIP_ONLY,
    )
)

_register_op("moe.cutlass_prepare_moe_input", KernelBackend.JIT, capabilities=CUDA_ONLY)
_register_op("moe.shuffle_weighted_sum", KernelBackend.JIT, capabilities=CUDA_ONLY)

_register_op(
    "moe.gguf_moe_a8_vec",
    KernelBackend.JIT,
    module="gguf_moe_vec",
    capabilities=CUDA_ONLY,
)

_register_op(
    "moe.apply_gguf_moe_weights",
    KernelBackend.TRITON,
    module="gguf_moe_weights",
    capabilities=CUDA_ONLY,
)

_register_op(
    "moe.apply_gguf_moe_weights",
    KernelBackend.AOT,
    module="gguf_moe_weights_aot",
    capabilities=frozenset({CapabilityRequirement.CUDA, CapabilityRequirement.MUSA}),
)
_register_op(
    "moe.compute_cutlass_w4a8_moe_input_scale",
    KernelBackend.TRITON,
    module="ep_moe_kernels",
    capabilities=CUDA_ONLY,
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
    kernel = get_kernel("moe.moe_align_block_size", KernelBackend.AOT)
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
    register_kernel(
        KernelSpec(
            op=f"moe.{_fn.lstrip('_')}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.moe.{_mod}:{_fn}",
        )
    )
del _mod, _fn

# Pairwise align for tiny routing tensors with many expert buckets.
_register_op("moe.moe_align_small_numel", KernelBackend.TRITON, capabilities=CUDA_ONLY)

# One gather for a quantized activation and its group scales: replaces the pair
# of shuffle_rows launches the cutlass fp8 blockwise MoE used to walk the same
# dst2src map with. Byte-identical to those calls.
_register_op(
    "moe.shuffle_rows_with_scales", KernelBackend.TRITON, capabilities=CUDA_ONLY
)

# EPLB logical->physical expert id remap fused with the per-expert count.
_register_op("moe.eplb_map_and_record", KernelBackend.TRITON, module="eplb_map_record")
_register_op(
    "moe.record_physical_counts", KernelBackend.TRITON, module="eplb_map_record"
)


# Kernels introduced with Kimi-K3, inventoried by logical operator group.
_register_op(
    "moe.situ_and_mul_masked_post_quant",
    KernelBackend.JIT,
    module="kimi_k3_situ_and_mul_quant",
    capabilities=CUDA_ONLY,
)


# Public entry points inventoried by logical operator group (RFC #29630).
_register_op(
    "moe.gemma_routing_post_topk",
    KernelBackend.TRITON,
    module="gemma4_routing",
    capabilities=CUDA_ONLY,
)
_register_op("moe.gemma4_fused_routing", KernelBackend.TRITON, module="gemma4_routing")
_register_op(
    "moe.mask_topk_ids", KernelBackend.JIT, module="dsv4", capabilities=CUDA_OR_HIP
)
_register_op(
    "moe.mask_topk_ids_to_int64",
    KernelBackend.JIT,
    module="dsv4",
    capabilities=CUDA_ONLY,
)
_register_op(
    "moe.hash_topk", KernelBackend.JIT, module="dsv4", capabilities=CUDA_OR_HIP
)
_register_op(
    "moe.mega_moe_pre_dispatch",
    KernelBackend.JIT,
    module="dsv4",
    capabilities=CUDA_OR_HIP,
)
register_kernel(
    KernelSpec(
        op="moe.megamoe_route_stage_nvfp4",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.moe.megamoe_route_stage:route_and_stage_nvfp4",
        capabilities=CUDA_SM100_PLUS,
    )
)
_register_op(
    "moe.silu_and_mul_masked_post_quant",
    KernelBackend.JIT,
    module="dsv4",
    capabilities=CUDA_OR_HIP,
)

# Muse Spark routing, built per layer: inventoried through its class methods.
for _bk in ("torch", "jit", "triton"):
    register_kernel(
        KernelSpec(
            op="moe.muse_spark_routing",
            backend=KernelBackend(_bk),
            target="sglang.kernels.ops.moe.muse_spark_routing:FusedMuseSparkRouting."
            + ("forward_native" if _bk == "torch" else f"forward_{_bk}"),
            capabilities=frozenset() if _bk == "torch" else CUDA_ONLY,
        )
    )
del _bk
register_kernel(
    KernelSpec(
        op="moe.muse_spark_post_expert_finalize",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton:fused_post_expert_norm_weighted_sum",
        capabilities=CUDA_ONLY,
    )
)


# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
register_kernel(
    KernelSpec(
        op="moe.tlx_moe",
        backend=KernelBackend.TLX,
        target="sglang.kernels.ops.moe.tlx_moe:moe",
        capabilities=HIP_ONLY,
    )
)


# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
_MUSE_SPARK_GFX950_KERNELS = [
    (
        "router_pooler_topk",
        "router_pooler_topk",
        "FP32 router + BF16 pooler + sigmoid top-8 / RMSNorm epilogue",
    ),
    (
        "router_pooler_topk",
        "joint_router_pooler_topk",
        "packed router/pooler split-K GEMM + top-8 / RMSNorm epilogue",
    ),
    (
        "mxfp4_compact_a4_moe",
        "compact_a4_experts",
        "A4W4 MXFP4 experts for small verify batches (32 local experts, top-8)",
    ),
]
for _mod, _fn, _desc in _MUSE_SPARK_GFX950_KERNELS:
    _register_op(f"moe.{_fn}", KernelBackend.TRITON, module=_mod, capabilities=HIP_ONLY)
del _mod, _fn, _desc

# Muse Spark on gfx950 (MI355X): FlyDSL expert GEMMs and finalize (builders return the compiled launch).
_MUSE_SPARK_GFX950_FLYDSL_KERNELS = [
    (
        "muse_moe_gemm",
        "launch_muse_moe_gemm",
        "grouped expert GEMM, BF16 or row-major packed MXFP4 weights (gate/up and down)",
    ),
    (
        "muse_moe_finalize",
        "build_finalize",
        "per-expert RMSNorm (with gain) + routing-weight reduction",
    ),
    (
        "muse_moe_finalize",
        "build_splitk_silu",
        "split-K partial sum + SiLU-and-mul of the gate/up output",
    ),
]
for _mod, _fn, _desc in _MUSE_SPARK_GFX950_FLYDSL_KERNELS:
    _register_op(f"moe.{_fn}", KernelBackend.FLYDSL, module=_mod, capabilities=HIP_ONLY)
del _mod, _fn, _desc
_register_op(
    "moe.multi_router_topk",
    KernelBackend.TRITON,
    module="multi_router",
    capabilities=CUDA_ONLY,
)
for _fn in (
    "nvfp4_routed_quantize",
    "nvfp4_routed_swiglu_quantize",
    "mxfp8_routed_quantize",
    "mxfp8_routed_swiglu_quantize",
):
    register_kernel(
        KernelSpec(
            op=f"moe.inkling2_{_fn}_sm120",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.moe.inkling2_experts_sm120:{_fn}",
            capabilities=CUDA_SM12X,
        )
    )
for _fn in (
    "route_topk_meta_lowm",
    "route_metadata_lowm",
    "nvfp4_quant_dedup_lowm",
    "moe_combine_bf16",
):
    register_kernel(
        KernelSpec(
            op=f"moe.inkling2_{_fn}_sm120",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.moe.inkling2_moe_lowm_sm120:{_fn}",
            capabilities=CUDA_SM12X,
        )
    )
del _fn


for _name in ("dispatch", "grouped_w4a8_linear"):
    register_kernel(
        KernelSpec(
            op=f"moe.vidu_s3_{_name}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.moe.vidu_s3_moe:{_name}",
            capabilities=CUDA_ONLY,
        )
    )
del _name
register_kernel(
    KernelSpec(
        op="moe.routed_bf16_sm120",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.moe.routed_bf16_sm120:routed_bf16_sm120",
        capabilities=_SM120,
    )
)
