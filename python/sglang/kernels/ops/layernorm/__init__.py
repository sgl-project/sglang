"""Layer-normalization kernels."""

from sglang.kernels import spec
from sglang.kernels.fused_op import register_cuda_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

# Triton / TileLang kernels migrated from srt/layers top-level strays
# (RFC #29630, Phase 2.5); registered for inventory.
for _mod, _fn in (
    ("gemma4_fused_ops", "gemma_qkv_rmsnorm"),
    ("mhc_head", "fused_hc_head"),
    ("hy4_ihc", "fused_hy4_ihc_pre"),
    ("hy4_ihc", "fused_hy4_ihc_post"),
    # Fused hyper-connection combine / norm kernels for small speculative batches.
    ("hc_combine_norm", "hc_combine_norm"),
    ("mhc_post_split_h", "mhc_post_split_h"),
    ("hc_combine_norm", "hc_combine_norm_mxfp8"),
    ("rmsnorm_mxfp8", "rmsnorm_mxfp8"),
):
    register_op(f"layernorm.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

for _fn in (
    "fused_dual_residual_rmsnorm",
    "fused_rmsnorm",
    "fused_qk_rmsnorm_from_qkv",
    "fused_qk_rmsnorm_rope_kv_from_qkv",
):
    register_op(f"layernorm.{_fn}", KernelBackend.TRITON, module="fused_rmsnorm")
del _fn


# Public entry points inventoried by logical operator group (RFC #29630).
# The rmsnorm family: one JIT template for plain / fused residual-add / fp8 per-tensor quant.
for _fn in ("rmsnorm", "fused_add_rmsnorm", "rmsnorm_quant", "fused_add_rmsnorm_quant"):
    register_op(f"layernorm.{_fn}", KernelBackend.JIT, spec.CUDA_ONLY, module="norm")
del _fn

register_op("layernorm.grouped_gemma_rmsnorm", KernelBackend.JIT, spec.CUDA_ONLY)
register_op(
    "layernorm.fused_rmsnorm_fp8_group_quant_ue8m0",
    KernelBackend.JIT,
    spec.CUDA_SM10X,
    module="rmsnorm_fp8_group_quant",
)
register_op("layernorm.rmsnorm_fanout", KernelBackend.CUTE_DSL, spec.CUDA_SM10X)

# One dispatcher: the generic two-launch kernels, the exact-3072 JIT kernels
# (ihc_exact_3072) on SM90/SM100/SM103 for (hc_mult=4, hidden=3072, bf16), the
# SM90 single-pass kernels (hy4_ihc_single_pass) with single_pass=True, and the
# thread-block-cluster kernel (hy4_ihc_cluster) for small token counts with
# cluster=True.
register_op("layernorm.hy4_ihc_post_pre_norm", KernelBackend.TRITON, module="hy4_ihc")
register_op(
    "layernorm.hy4_ihc_post_pre_norm",
    KernelBackend.JIT,
    capabilities=spec.CUDA_SM90_ONLY | spec.CUDA_SM100_OR_SM103,
    target="sglang.kernels.ops.layernorm.hy4_ihc_cluster:hy4_ihc_cluster",
)

register_op(
    "layernorm.mhc_post_combine_norm_decode", KernelBackend.JIT, spec.CUDA_SM100_PLUS
)

register_op(
    "layernorm.mhc_post_combine_norm_sm103",
    KernelBackend.JIT,
    capabilities=spec.CUDA_SM103_ONLY,
    target="sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103:mhc_post_combine_norm_decode_sm103",
)

register_op(
    "layernorm.mhc_mix_sinkhorn_sm103",
    KernelBackend.JIT,
    capabilities=spec.CUDA_SM103_ONLY,
    target="sglang.kernels.ops.layernorm.mhc_mix_sinkhorn_sm103:hc_mix_stats_sinkhorn_sm103",
)

# Muse Spark and Beam fused norms. The per-layer ops are inventoried through
# their class methods; the NVFP4 quant op through its module-level instance.
register_cuda_fused_op(
    "layernorm.muse_spark_norm_gate",
    "sglang.kernels.ops.layernorm.muse_spark_norm_gate:FusedRMSNormGate",
    KernelBackend.JIT,
    KernelBackend.HELION,
)
register_op(
    "layernorm.muse_spark_norm_gate",
    KernelBackend.TRITON,
    capabilities=spec.CUDA_OR_HIP,
    target="sglang.kernels.ops.layernorm.muse_spark_norm_gate:FusedRMSNormGate.forward_triton",
)
register_cuda_fused_op(
    "layernorm.muse_spark_norm_residual",
    "sglang.kernels.ops.layernorm.muse_spark_norm_residual:FusedPostNormResidualPreNorm",
    KernelBackend.JIT,
    KernelBackend.TRITON,
)
register_op(
    "layernorm.muse_spark_rmsnorm_nvfp4_quant",
    KernelBackend.TORCH,
    target="sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant:_FUSED_NORM_FP4_QUANT.forward_native",
)
register_op(
    "layernorm.muse_spark_rmsnorm_nvfp4_quant",
    KernelBackend.JIT,
    capabilities=spec.CUDA_SM100_PLUS,
    target="sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant:_FUSED_NORM_FP4_QUANT.forward_jit",
)
register_cuda_fused_op(
    "layernorm.beam_sandwich_residual_rmsnorm",
    "sglang.kernels.ops.layernorm.beam_fused:BeamSandwichResidualRMSNormOp",
    KernelBackend.TRITON,
)

# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
for _op, _target in (
    (
        "layernorm.tlx_norm_residual_norm",
        "sglang.kernels.ops.layernorm.tlx:norm_residual_norm",
    ),
    ("layernorm.tlx_rmsnorm", "sglang.kernels.ops.layernorm.tlx_rmsnorm:rmsnorm"),
    ("layernorm.tlx_rmsnorm_gate", "sglang.kernels.ops.layernorm.tlx:rmsnorm_gate"),
):
    register_op(_op, KernelBackend.TLX, spec.HIP_ONLY, target=_target)
del _op, _target

register_op(
    "layernorm.fused_kda_output_quant", KernelBackend.TRITON, spec.CUDA_SM90_ONLY
)
for _fn in (
    "attn_res_norm_bf16",
    "loop_pre_attn_rmsnorm",
    "loop_pre_mlp_rmsnorm",
):
    register_op(
        f"layernorm.inkling2_{_fn}_sm120",
        KernelBackend.JIT,
        spec.CUDA_SM12X,
        target=f"sglang.kernels.ops.layernorm.inkling2_norm_ctrl_sm120:{_fn}",
    )
del _fn

register_op(
    "layernorm.ergo_moe_out_norm_residual_norm",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="ergo_norm_residual",
)
