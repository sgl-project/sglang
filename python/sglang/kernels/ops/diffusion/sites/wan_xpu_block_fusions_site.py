"""Wan's XPU self-attention and residual fusions keep the reference math: lossless.

- ``WAN_XPU_QKNORM_ROPE``: the q/k RMSNorm across heads and the interleaved
  RoPE in one Triton pass (``rmsnorm_interleaved_rope_qk``). It keeps the fp32
  rstd and the bf16 rounding of the normalized value of sgl-kernel-xpu's
  ``rmsnorm``; only the order of the fp32 sum of squares differs, so a few
  outputs move by one bf16 ulp.
- ``WAN_XPU_FFN_RESIDUAL_CHAIN``: each block's FFN residual (MulAdd) is added
  inside the next block's norm1, the XPU fused residual + LayerNorm +
  scale/shift. Its fp32 LayerNorm reads the fp32 sum where the unchained path
  reads that sum rounded to bf16; the residual stream is still rounded to bf16
  at the same point.

Both are marked on ``WanTransformerBlock`` and mounted at the request batch
boundary; ``quality="exact"`` keeps the separate ops.
"""

from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.multimodal_gen.runtime.platforms import current_platform


def _static_reject_reason(_site: nn.Module) -> str | None:
    if not current_platform.is_xpu():
        return "requires XPU"
    return None


WAN_XPU_QKNORM_ROPE = QualityGatedFusion(
    name="Wan XPU q/k RMSNorm + interleaved RoPE",
    marker_attr="_sgl_wan_xpu_qknorm_rope_site",
    enabled_attr="_sgl_wan_xpu_qknorm_rope_enabled",
    reject_reason=_static_reject_reason,
)

WAN_XPU_FFN_RESIDUAL_CHAIN = QualityGatedFusion(
    name="Wan XPU FFN residual + next norm1",
    marker_attr="_sgl_wan_xpu_ffn_residual_chain_site",
    enabled_attr="_sgl_wan_xpu_ffn_residual_chain_enabled",
    reject_reason=_static_reject_reason,
)
