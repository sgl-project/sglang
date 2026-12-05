"""MiniMax-H3 XPU fused Q/K RMSNorm + RoPE without the first-sight check, gated by quality.

On XPU the sgl-kernel op reproduces the eager ``nn.RMSNorm`` + RoPE chain bit for bit by
replaying torch-xpu's summation order, so ``quality="exact"`` runs it behind a
``BitExactFusionGate`` that falls back to eager if that order ever changes. The op keeps
the reference math and operand precision either way, so ``quality="lossless"`` and
``"high"`` mount this site and run it directly, keeping the speedup even when the gate
has fallen back for ``exact``.
"""

from __future__ import annotations

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

MINIMAX_H3_XPU_QKNORM_ROPE = QualityGatedFusion(
    name="MiniMax-H3 XPU fused QK RMSNorm + RoPE",
    marker_attr="_sgl_minimax_h3_xpu_qknorm_rope_site",
    enabled_attr="_sgl_minimax_h3_xpu_qknorm_rope_enabled",
)
