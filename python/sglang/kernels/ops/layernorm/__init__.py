"""Layer-normalization kernels."""

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CUDA_SM10X,
    CUDA_SM12X,
    CUDA_SM90_ONLY,
    CUDA_SM100_PLUS,
    HIP_ONLY,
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
    _register_op(f"layernorm.{_fn}", KernelBackend(_bk), module=_mod)
del _mod, _fn, _bk

# Fused hyper-connection combine / norm kernels for small speculative batches.
_HC_NORM_KERNELS = [
    ("hc_combine_norm", "hc_combine_norm"),
    ("mhc_post_split_h", "mhc_post_split_h"),
    ("hc_combine_norm", "hc_combine_norm_mxfp8"),
    ("rmsnorm_mxfp8", "rmsnorm_mxfp8"),
]
for _mod, _fn in _HC_NORM_KERNELS:
    _register_op(f"layernorm.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

for _fn in ("fused_dual_residual_rmsnorm", "fused_rmsnorm"):
    _register_op(f"layernorm.{_fn}", KernelBackend.TRITON, module="fused_rmsnorm")
del _fn


# Public entry points inventoried by logical operator group (RFC #29630).
# The rmsnorm family: one JIT template for plain / fused residual-add / fp8 per-tensor quant.
for _fn in ("rmsnorm", "fused_add_rmsnorm", "rmsnorm_quant", "fused_add_rmsnorm_quant"):
    _register_op(
        f"layernorm.{_fn}", KernelBackend.JIT, module="norm", capabilities=CUDA_ONLY
    )
del _fn

_register_op(
    "layernorm.grouped_gemma_rmsnorm", KernelBackend.JIT, capabilities=CUDA_ONLY
)
_register_op(
    "layernorm.rmsnorm_fanout",
    KernelBackend.CUTE_DSL,
    capabilities=CUDA_SM10X,
)

# One dispatcher: the generic two-launch kernels, the SM90 single-pass kernels
# (hy4_ihc_single_pass) with single_pass=True, and the thread-block-cluster kernel
# (hy4_ihc_cluster) for small token counts with cluster=True.
_register_op("layernorm.hy4_ihc_post_pre_norm", KernelBackend.TRITON, module="hy4_ihc")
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

_register_op(
    "layernorm.mhc_post_combine_norm_decode",
    KernelBackend.JIT,
    capabilities=CUDA_SM100_PLUS,
)

register_kernel(
    KernelSpec(
        op="layernorm.mhc_post_combine_norm_sm103",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103:mhc_post_combine_norm_decode_sm103",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)

register_kernel(
    KernelSpec(
        op="layernorm.mhc_mix_sinkhorn_sm103",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.layernorm.mhc_mix_sinkhorn_sm103:hc_mix_stats_sinkhorn_sm103",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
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
            capabilities=HIP_ONLY,
        )
    )
del _op, _target

_register_op(
    "layernorm.fused_kda_output_quant",
    KernelBackend.TRITON,
    capabilities=CUDA_SM90_ONLY,
)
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
            capabilities=CUDA_SM12X,
        )
    )
del _fn
