"""Collective-communication kernels and fused compute/communication kernels.

Stateful operators are imported from their modules so communicator registration,
workspace ownership, and tuning helpers stay together. The registry below only
records metadata; importing this group does not load the implementations.
"""

from sglang.kernels import spec
from sglang.kernels.fused_op import register_cuda_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

__all__ = []

register_op(
    "communication.dspark_sharded_accept",
    KernelBackend.TRITON,
    spec.CUDA_OR_HIP,
    target="sglang.kernels.ops.communication.dspark_sharded_accept:accept_sampling_sharded",
)

register_op(
    "communication.dcp_a2a_lse_reduce_hip",
    KernelBackend.JIT,
    spec.HIP_ONLY,
    module="dcp_a2a_hip",
)

# Fused all-reduce: cluster push (1-shot / 2-shot) and NVLS pull, named in compute order.
for _mod, _fns in (
    (
        "push",
        (
            "all_reduce_residual_norm",
            "all_reduce_residual_norm_prepushed",
            "moe_finalize_all_reduce_residual_norm",
            "moe_finalize_shared_gate_all_reduce",
            "all_reduce_mhc_post_combine_norm",
            "moe_finalize_all_reduce_mhc_post",
            "moe_finalize_all_reduce_mhc_post_combine_norm",
            "moe_finalize_all_reduce_mhc_post_combine_norm_quant",
            "all_reduce_norm_prefix",
            "moe_finalize_all_reduce_norm",
            "all_reduce_sandwich_norm",
            "topk_sum_all_reduce_sandwich_norm",
        ),
    ),
    (
        "pull",
        (
            "all_reduce_norm_prefix",
            "all_reduce_norm_residual_norm_quant",
            "all_reduce_norm_residual",
        ),
    ),
):
    for _fn in _fns:
        register_op(
            f"communication.{_mod}.{_fn}",
            KernelBackend.JIT,
            spec.CUDA_SM90_PLUS,
            target=f"sglang.kernels.ops.communication.fused_all_reduce.{_mod}:{_fn}",
        )
del _mod, _fns, _fn


# Kernels introduced with Kimi-K3, inventoried by logical operator group.
for _mod, _fn in [
    ("gemm_ag", "gemm_ag_up_proj"),
    ("moe_front_ag", "moe_front_all_gather"),
    ("sp_collective", "reduce_scatter_res"),
    ("sp_collective", "reduce_scatter_pull"),
    ("sp_collective", "all_gather"),
    ("sp_collective", "all_gather_direct"),
    ("attn_res_collective", "attn_res_fused_pull_rs"),
    ("attn_res_collective", "attn_res_fused_direct_ag"),
    ("attn_res_collective", "attn_res_fused_lamport"),
    ("attn_res_collective", "attn_res_fused_pull_ar"),
    ("gemm_ag", "gather_add3"),
]:
    register_op(f"communication.{_fn}", KernelBackend.JIT, spec.CUDA_ONLY, module=_mod)
del _mod, _fn

register_op(
    "communication.ergo_persistent_experts",
    KernelBackend.JIT,
    frozenset({spec.CapabilityRequirement.cuda(min_sm=(10, 7), max_sm=(10, 7))}),
)

register_op("communication.engram_gather_peer", KernelBackend.TRITON)


# Muse Spark collectives. The MoE finalize op (with its optional fused TP
# all-reduce) is built per layer: inventoried through its class methods.
register_op(
    "communication.muse_spark_all_gather",
    KernelBackend.JIT,
    spec.CUDA_SM90_PLUS,
    target="sglang.kernels.ops.communication.muse_spark_all_gather:all_gather",
)
register_op(
    "communication.muse_spark_all_gather_norm_residual",
    KernelBackend.JIT,
    spec.CUDA_SM100_PLUS,
    target="sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual:all_gather_norm_residual",
)
register_cuda_fused_op(
    "communication.muse_spark_moe_finalize_all_reduce",
    "sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce:FusedPostExpertNormWeightedSumTRTLLM",
    KernelBackend.CUTE_DSL,
    KernelBackend.HELION,
)

# DSA prefill ShardQ exchange: peer pushes into symmetric-memory buffers.
for _fn in ("push_rows_to_peers", "push_cols_to_peers"):
    register_op(
        f"communication.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="shard_q_push",
    )
del _fn

# Blackwell sequence-parallel GEMM collectives (tcgen05 CuTeDSL kernels).
for _fn in ("all_gather_matmul", "matmul_reduce_scatter"):
    register_op(
        f"communication.{_fn}",
        KernelBackend.CUTE_DSL,
        spec.CUDA_SM10X,
        module="sp_collective_gemm",
    )
del _fn

# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md. one_stage_all_reduce is the TP
# all-reduce of SGLANG_USE_TLX_ALLREDUCE; all_gather, reduce_scatter and all_to_all are the Muse Spark
# sequence-parallel prefill collectives (SGLANG_USE_TLX_SP_COLLECTIVES).
for _fn in (
    "all_reduce",
    "all_reduce_norm_residual_norm",
    "mm_all_reduce_norm_residual_norm",
    "one_stage_all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
):
    register_op(
        f"communication.tlx_{_fn}",
        KernelBackend.TLX,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.communication.tlx:{_fn}",
    )
del _fn

# ROCm row-block reduce-scatter / all-gather over quick reduce's codecs (gfx94x / gfx95x, world size 2, 4 or 8;
# QuickRsAg checks the arch). A per-group communicator: inventoried through its class methods.
for _fn in ("reduce_scatter", "all_gather"):
    register_op(
        f"communication.quick_rs_ag_{_fn}",
        KernelBackend.JIT,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.communication.quick_rs_ag_hip:QuickRsAg.{_fn}",
    )
del _fn

# Kimi-K3.1 gfx950 TP8 post-MoE junction: latent all-reduce + RMSNorm and the stream
# all-gather + next attention-residual read on HIP IPC peer memory (pull collectives).
register_kernel(
    KernelSpec(
        op="communication.k3_moe_ar_junction",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.communication.k3_moe_ar_junction_hip:moe_ar_junction",
        capabilities=frozenset({CapabilityRequirement.HIP}),
    )
)
