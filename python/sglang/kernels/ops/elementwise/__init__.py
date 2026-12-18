"""Generic elementwise / fused-pointwise kernels.

Home for cross-cutting pointwise kernels that do not belong to a single
functional group: the fused-pointwise Triton collection (``elementwise``:
sigmoid-mul variants shared across models)
and the ``add_constant`` JIT reference kernel used by the developer guide.
Individual functions register (or are imported) under the functional op id
they logically belong to.
"""

from sglang.kernels import spec
from sglang.kernels.fused_op import register_cuda_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

__all__ = []

# Module-level fused op: inventoried here without importing its module.
for _bk, _fn in (
    (KernelBackend.TORCH, "forward_native"),
    (KernelBackend.TORCH_COMPILE, "forward_torch_compile"),
):
    register_kernel(
        KernelSpec(
            op="elementwise.local_token_count",
            backend=_bk,
            target="sglang.kernels.ops.elementwise.local_token_count:"
            + f"_LOCAL_TOKEN_COUNT.{_fn}",
        )
    )
del _bk, _fn

for _fn in ("hc_combine_gate", "hc_combine_apply", "hc_combine_apply_norm"):
    register_op(
        f"elementwise.{_fn}",
        KernelBackend.JIT,
        spec.CUDA_SM90_PLUS,
        module="hc_combine_decode",
    )
del _fn


# Public entry points inventoried by logical operator group (RFC #29630).
for _op in (
    "elementwise.fused_qwen4_gate_value",
    "elementwise.fused_qwen4_gate_reduce",
):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="qwen4_gate")
del _op
register_op(
    "elementwise.row_scale_bf16", KernelBackend.JIT, spec.CUDA_ONLY, module="row_scale"
)
register_op("elementwise.row_sum", KernelBackend.JIT, spec.CUDA_ONLY)
register_op(
    "elementwise.apply_log_scaling_tau", KernelBackend.TRITON, module="row_scale"
)
register_op("elementwise.sam_rel_pos_bias", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("elementwise.window_unpartition_add", KernelBackend.JIT, spec.CUDA_ONLY)
register_op(
    "elementwise.kimi_k3_mla_output_gate",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="mla_output_gate",
)


# Beam fused op, built per layer: inventoried through its class methods.
register_cuda_fused_op(
    "elementwise.beam_attention_gate",
    "sglang.kernels.ops.elementwise.beam_fused:BeamAttentionGateOp",
    KernelBackend.TRITON,
)
