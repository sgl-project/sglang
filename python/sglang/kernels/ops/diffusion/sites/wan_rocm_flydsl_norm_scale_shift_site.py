"""Request-scoped ROCm normalization for Wan.

Triton computes in FP32 but changes rounding, so exact uses native LayerNorm.
FlyDSL converts FP32 gate/modulation operands and residuals to BF16 and takes
precedence at high quality when available. Both require an explicit opt-in.
"""

from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.multimodal_gen.runtime.platforms import current_platform


def _static_reject_reason(site: nn.Module) -> str | None:
    if not current_platform.is_rocm():
        return "requires ROCm"
    # Read the same process-level permission as the layer dispatch. This
    # import runs only at mount time, after layer construction has finished.
    from sglang.multimodal_gen.runtime.layers.layernorm import _use_rocm_flydsl

    if not _use_rocm_flydsl:
        return "disabled by SGLANG_USE_ROCM_FLYDSL"
    try:
        from sglang.kernels.ops.diffusion import flydsl_norm_supports
    except ImportError:
        return "FlyDSL unavailable"
    # The kernels pick a block per hidden size, so the dim they accept is the
    # one whose tile divides it rather than a single alignment.
    hidden_size = WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.metadata(site)
    if not flydsl_norm_supports(hidden_size):
        return "no FlyDSL norm kernel for this hidden size"
    return None


WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT = QualityGatedFusion(
    name="Wan ROCm FlyDSL norm + scale/shift",
    marker_attr="_sgl_wan_rocm_flydsl_norm_scale_shift_hidden_size",
    enabled_attr="_sgl_wan_rocm_flydsl_norm_scale_shift_enabled",
    reject_reason=_static_reject_reason,
)

WAN_ROCM_TRITON_NORM_SCALE_SHIFT = QualityGatedFusion(
    name="Wan ROCm Triton norm + scale/shift",
    marker_attr="_sgl_wan_rocm_triton_norm_scale_shift_site",
    enabled_attr="_rocm_triton_norm_enabled",
)
