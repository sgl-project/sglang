"""Generic elementwise / fused-pointwise kernels.

Home for cross-cutting pointwise kernels that do not belong to a single
functional group: the fused-pointwise Triton collection (``elementwise``:
sigmoid-mul variants shared across models)
and the ``add_constant`` JIT reference kernel used by the developer guide.
Individual functions register (or are imported) under the functional op id
they logically belong to.
"""

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.spec import CUDA_ONLY, CUDA_SM90_PLUS, KernelBackend, KernelSpec

__all__ = []

for _fn in ("hc_combine_gate", "hc_combine_apply", "hc_combine_apply_norm"):
    _register_op(
        f"elementwise.{_fn}",
        KernelBackend.JIT,
        module="hc_combine_decode",
        capabilities=CUDA_SM90_PLUS,
    )
del _fn


# Public entry points inventoried by logical operator group (RFC #29630).
for _op in (
    "elementwise.fused_qwen4_gate_value",
    "elementwise.fused_qwen4_gate_reduce",
):
    _register_op(_op, KernelBackend.TRITON, module="qwen4_gate", capabilities=CUDA_ONLY)
del _op
_register_op(
    "elementwise.row_scale_bf16",
    KernelBackend.JIT,
    module="row_scale",
    capabilities=CUDA_ONLY,
)
_register_op("elementwise.row_sum", KernelBackend.JIT, capabilities=CUDA_ONLY)
_register_op(
    "elementwise.apply_log_scaling_tau", KernelBackend.TRITON, module="row_scale"
)
_register_op("elementwise.sam_rel_pos_bias", KernelBackend.JIT, capabilities=CUDA_ONLY)
_register_op(
    "elementwise.window_unpartition_add", KernelBackend.JIT, capabilities=CUDA_ONLY
)
_register_op(
    "elementwise.kimi_k3_mla_output_gate",
    KernelBackend.JIT,
    module="mla_output_gate",
    capabilities=CUDA_ONLY,
)


# Beam fused op, built per layer: inventoried through its class methods.
for _bk in ("torch", "triton"):
    register_kernel(
        KernelSpec(
            op="elementwise.beam_attention_gate",
            backend=KernelBackend(_bk),
            target="sglang.kernels.ops.elementwise.beam_fused:BeamAttentionGateOp."
            + ("forward_native" if _bk == "torch" else f"forward_{_bk}"),
            capabilities=frozenset() if _bk == "torch" else CUDA_ONLY,
        )
    )
del _bk
