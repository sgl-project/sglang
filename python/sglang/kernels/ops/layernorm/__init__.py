"""Layer-normalization kernels."""

from sglang.kernels.registry import register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

# Triton / TileLang kernels migrated from srt/layers top-level strays
# (RFC #29630, Phase 2.5); registered for inventory.
_PHASE25_KERNELS = [
    ("gemma4_fused_ops", "gemma_qkv_rmsnorm", "triton"),
    ("mhc_head", "fused_hc_head", "triton"),
    ("hy4_ihc", "fused_hy4_ihc_pre", "triton"),
    ("hy4_ihc", "fused_hy4_ihc_post", "triton"),
]
for _mod, _fn, _bk in _PHASE25_KERNELS:
    register_kernel(
        KernelSpec(
            op=f"layernorm.{_fn}",
            backend=KernelBackend(_bk),
            target=f"sglang.kernels.ops.layernorm.{_mod}:{_fn}",
        )
    )
del _mod, _fn, _bk

# Fused hyper-connection combine / norm kernels for small speculative batches.
_HC_NORM_KERNELS = [
    ("hc_combine_norm", "hc_combine_norm"),
    ("mhc_post_split_h", "mhc_post_split_h"),
    ("hc_combine_norm", "hc_combine_norm_mxfp8"),
    ("rmsnorm_mxfp8", "rmsnorm_mxfp8"),
]
for _mod, _fn in _HC_NORM_KERNELS:
    register_kernel(
        KernelSpec(
            op=f"layernorm.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.layernorm.{_mod}:{_fn}",
        )
    )
del _mod, _fn

# DeepSeek-V4.1 SM90 mHC kernels, bitwise the stats, post and collapse they replace.
_SM90_ONLY = frozenset({CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))})
for _mod, _fn, _bk, _caps in (
    ("mhc_mix_sm90", "hc_mix_stats_split_sinkhorn", KernelBackend.TRITON, _SM90_ONLY),
    ("mhc_post_combine", "mhc_post_combine", KernelBackend.TRITON, CUDA_ONLY),
    ("mhc_post_combine_norm", "mhc_post_combine_norm", KernelBackend.JIT, CUDA_ONLY),
    ("mhc_post_combine_norm", "mhc_combine_norm", KernelBackend.JIT, CUDA_ONLY),
):
    register_kernel(
        KernelSpec(
            op=f"layernorm.{_fn}",
            backend=_bk,
            target=f"sglang.kernels.ops.layernorm.{_mod}:{_fn}",
            capabilities=_caps,
        )
    )
del _mod, _fn, _bk, _caps

for _fn in ("fused_dual_residual_rmsnorm", "fused_rmsnorm"):
    register_kernel(
        KernelSpec(
            op=f"layernorm.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.layernorm.fused_rmsnorm:{_fn}",
        )
    )
del _fn


# Public entry points inventoried by logical operator group (RFC #29630).
# The rmsnorm family: one JIT template for plain / fused residual-add / fp8 per-tensor quant.
for _fn in ("rmsnorm", "fused_add_rmsnorm", "rmsnorm_quant", "fused_add_rmsnorm_quant"):
    register_kernel(
        KernelSpec(
            op=f"layernorm.{_fn}",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.layernorm.norm:{_fn}",
            capabilities=CUDA_ONLY,
        )
    )
del _fn

register_kernel(
    KernelSpec(
        op="layernorm.grouped_gemma_rmsnorm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm:grouped_gemma_rmsnorm",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="layernorm.rmsnorm_fanout",
        backend=KernelBackend.CUTE_DSL,
        target="sglang.kernels.ops.layernorm.rmsnorm_fanout:rmsnorm_fanout",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 9))}
        ),
    )
)

# One dispatcher: the generic two-launch kernels, the SM90 single-pass kernels
# (hy4_ihc_single_pass) with single_pass=True, and the thread-block-cluster kernel
# (hy4_ihc_cluster) for small token counts with cluster=True.
register_kernel(
    KernelSpec(
        op="layernorm.hy4_ihc_post_pre_norm",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.layernorm.hy4_ihc:hy4_ihc_post_pre_norm",
    )
)
register_kernel(
    KernelSpec(
        op="layernorm.hy4_ihc_post_pre_norm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.layernorm.hy4_ihc_cluster:hy4_ihc_cluster",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(10, 3))}
        ),
    )
)

register_kernel(
    KernelSpec(
        op="layernorm.mhc_post_combine_norm_decode",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode:mhc_post_combine_norm_decode",
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(10, 0))}),
    )
)

# Muse Spark and Beam fused norms. The per-layer ops are inventoried through
# their class methods; the NVFP4 quant op through its module-level instance.
for _op, _target, _backends in (
    (
        "muse_spark_norm_gate",
        "muse_spark_norm_gate:FusedRMSNormGate",
        ("torch", "jit", "helion", "triton"),
    ),
    (
        "muse_spark_norm_residual",
        "muse_spark_norm_residual:FusedPostNormResidualPreNorm",
        ("torch", "jit", "triton"),
    ),
    (
        "muse_spark_rmsnorm_nvfp4_quant",
        "muse_spark_rmsnorm_nvfp4_quant:_FUSED_NORM_FP4_QUANT",
        ("torch", "jit", "helion"),
    ),
    (
        "beam_sandwich_residual_rmsnorm",
        "beam_fused:BeamSandwichResidualRMSNormOp",
        ("torch", "triton"),
    ),
):
    for _bk in _backends:
        register_kernel(
            KernelSpec(
                op=f"layernorm.{_op}",
                backend=KernelBackend(_bk),
                target=f"sglang.kernels.ops.layernorm.{_target}."
                + ("forward_native" if _bk == "torch" else f"forward_{_bk}"),
                capabilities=frozenset() if _bk == "torch" else CUDA_ONLY,
            )
        )
del _op, _target, _backends, _bk

# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
for _op, _target in (
    (
        "layernorm.tlx_norm_residual_norm",
        "sglang.kernels.ops.layernorm.tlx:norm_residual_norm",
    ),
    ("layernorm.tlx_rmsnorm", "sglang.kernels.ops.layernorm.tlx_rmsnorm:rmsnorm"),
):
    register_kernel(
        KernelSpec(
            op=_op,
            backend=KernelBackend.TLX,
            target=_target,
            capabilities=frozenset({CapabilityRequirement.HIP}),
        )
    )
del _op, _target

register_kernel(
    KernelSpec(
        op="layernorm.fused_kda_output_quant",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.layernorm.fused_kda_output_quant:fused_kda_output_quant",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))}
        ),
    )
)
_SM12X = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))})
for _fn in (
    "attn_res_norm_bf16",
    "loop_pre_attn_rmsnorm",
    "loop_pre_mlp_rmsnorm",
):
    register_kernel(
        KernelSpec(
            op=f"layernorm.inkling2_{_fn}_sm120",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.layernorm.inkling2_norm_ctrl_sm120:{_fn}",
            capabilities=_SM12X,
        )
    )
del _fn
