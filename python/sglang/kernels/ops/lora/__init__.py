"""LoRA kernels: shared routing/GEMMs, legacy dense adapters and MoE stages.

Runtime plans/providers select implementations; this package records lazy metadata.
"""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

# Triton kernels registered for inventory. Import them from their modules.
_TRITON_KERNELS = [
    ("dense.chunked_embedding_lora_a", "chunked_embedding_lora_a_forward"),
    ("dense.chunked_sgmv_expand", "chunked_sgmv_lora_expand_forward"),
    ("dense.chunked_sgmv_shrink", "chunked_sgmv_lora_shrink_forward"),
    ("dense.embedding_lora_a", "embedding_lora_a_fwd"),
    ("dense.gate_up_lora_b", "gate_up_lora_b_fwd"),
    ("dense.qkv_lora_b", "qkv_lora_b_fwd"),
    ("dense.sgemm_lora_a", "sgemm_lora_a_fwd"),
    ("dense.sgemm_lora_b", "sgemm_lora_b_fwd"),
    ("dense.kv_b_lora_absorbed", "step_a_q_fwd"),
    ("dense.kv_b_lora_absorbed", "step_b_q_fwd"),
    ("dense.kv_b_lora_absorbed", "step_a_v_fwd"),
    ("dense.kv_b_lora_absorbed", "step_b_v_fwd"),
    ("dense.kv_b_lora_absorbed", "q_side_fused_fwd"),
    ("dense.kv_b_lora_absorbed", "v_side_fused_fwd"),
    ("moe.fused_moe_lora_kernel", "fused_moe_lora"),
    ("moe.virtual_experts", "merged_experts_fused_moe_lora_add"),
]
for _mod, _fn in _TRITON_KERNELS:
    register_op(f"lora.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn


# Host launch APIs; importing this inventory does not import their implementations.
for _mod, _fn in (
    ("common.routing", "build_route"),
    ("common.lora_a", "grouped_lora_a"),
    ("common.lora_a", "per_row_lora_a"),
    ("common.lora_b", "grouped_lora_b"),
    ("common.lora_b", "per_row_lora_b"),
    ("dense.embedding_lora_a", "embedding_lora_a_tokens_fwd"),
    ("moe.activation_delta", "act_delta"),
    ("moe.align_rows", "pair_to_row_map"),
    ("moe.align_rows", "moe_align_single_token"),
    ("moe.dispatch_contiguous", "dispatch_layout_contiguous"),
    ("moe.dispatch_contiguous", "dispatch_fill_rows_contiguous_bf16"),
    ("moe.dispatch_contiguous", "dispatch_fill_rows_contiguous_fp8"),
    ("moe.dispatch_masked", "dispatch_fill_masked_bf16"),
    ("moe.dispatch_masked", "dispatch_fill_masked_fp8"),
    ("moe.dispatch_masked_small", "small_masked_prepare"),
    ("moe.finalize", "invoke_shared_token_delta_reduce"),
    ("moe.finalize", "invoke_shared_token_delta_tail"),
    ("moe.finalize", "invoke_shared_one_pass"),
    ("moe.finalize", "invoke_small_finalize"),
    ("moe.fused_act", "fused_b_act"),
):
    register_op(f"lora.{_fn}", KernelBackend.TRITON, spec.CUDA_ONLY, module=_mod)
register_op(
    "lora.moe_grouped_lora_b",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.lora.moe.lora_b:grouped_lora_b",
)
for _mod, _fn in (
    ("moe.lora_b", "invoke_down_b_into_base"),
    ("moe.cutedsl.schedule_builder", "build_dual_stage_schedules_masked"),
    ("moe.cutedsl.schedule_builder", "build_dual_stage_schedules_contiguous"),
):
    register_op(f"lora.{_fn}", KernelBackend.TRITON, spec.CUDA_ONLY, module=_mod)
del _mod, _fn

# CuTeDSL grouped GEMMs: each compiles once and returns the launchable kernel.
# Their kernel classes exist for SM90 (WGMMA) and SM100 (tcgen05) only.
_ENGINE_CUTE_DSL_KERNELS = (
    "prepare_masked_bf16",
    "prepare_contiguous_bf16",
    "prepare_masked_fp8",
    "prepare_contiguous_fp8",
)
for _fn in _ENGINE_CUTE_DSL_KERNELS:
    register_op(
        f"lora.{_fn}",
        KernelBackend.CUTE_DSL,
        module="moe.cutedsl.api",
        capabilities=spec.CUDA_SM9X_SM10X,
    )
del _fn

__all__: list[str] = []
