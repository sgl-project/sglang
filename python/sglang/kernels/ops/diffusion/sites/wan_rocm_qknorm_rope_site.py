"""Wan's ROCm q/k RMSNorm + interleaved RoPE keeps the reference math: lossless.

``WAN_ROCM_QKNORM_ROPE`` runs the q/k RMSNorm across heads and the GPT-J RoPE as
one Triton pass (``rmsnorm_interleaved_rope_qk``) in place of aiter's
``rms_norm`` on each of q and k and ``rope_cached_2c_fwd_inplace``. It keeps the
fp32 rstd and the bf16 rounding of the normalized value; only the order of the
fp32 sum of squares differs, so a few normalized values move by one bf16 ulp
before the rotation.

Marked on ``WanTransformerBlock`` and mounted at the request batch boundary;
``quality="exact"`` keeps the separate ops.
"""

from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.multimodal_gen.runtime.platforms import current_platform


def _static_reject_reason(_site: nn.Module) -> str | None:
    if not current_platform.is_rocm():
        return "requires ROCm"
    return None


WAN_ROCM_QKNORM_ROPE = QualityGatedFusion(
    name="Wan ROCm q/k RMSNorm + interleaved RoPE",
    marker_attr="_sgl_wan_rocm_qknorm_rope_site",
    enabled_attr="_sgl_wan_rocm_qknorm_rope_enabled",
    reject_reason=_static_reject_reason,
)
