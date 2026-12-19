# SPDX-License-Identifier: Apache-2.0
"""Ascend 910 A3 (arch22) fused ops for GLM-5.3-Flash (GLM5Next)."""

from sglang.srt.hardware_backend.npu.glm5next.glm5next_a3_fused_ops import (
    HAS_TRITON_GLM5NEXT_A3_FUSED_OPS,
    glm5next_kda_gate_beta,
    glm5next_qk_l2norm,
    glm5next_rms_norm_gated,
    is_glm5next_a3_kda_gate_beta_fusion_enabled,
    is_glm5next_a3_kda_glue_fusion_enabled,
    is_glm5next_a3_kda_int8_allgather_enabled,
    is_glm5next_a3_o_norm_fusion_enabled,
    ref_glm5next_kda_gate_beta,
    ref_glm5next_qk_l2norm,
    ref_glm5next_rms_norm_gated,
)

__all__ = [
    "HAS_TRITON_GLM5NEXT_A3_FUSED_OPS",
    "glm5next_kda_gate_beta",
    "glm5next_qk_l2norm",
    "glm5next_rms_norm_gated",
    "is_glm5next_a3_kda_gate_beta_fusion_enabled",
    "is_glm5next_a3_kda_glue_fusion_enabled",
    "is_glm5next_a3_kda_int8_allgather_enabled",
    "is_glm5next_a3_o_norm_fusion_enabled",
    "ref_glm5next_kda_gate_beta",
    "ref_glm5next_qk_l2norm",
    "ref_glm5next_rms_norm_gated",
]
