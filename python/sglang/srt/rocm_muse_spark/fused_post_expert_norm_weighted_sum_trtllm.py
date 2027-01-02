"""PyTorch finalize for ROCm Muse Spark's TRT-LLM MoE output."""

from __future__ import annotations

import torch

from sglang.srt.rocm_muse_spark.base_fused_op import BaseFusedOp


class FusedPostExpertNormWeightedSumTRTLLM(BaseFusedOp):
    """Apply each expert's RMSNorm before the weighted sum across experts."""

    def __init__(
        self,
        topk: int,
        hidden_dim: int,
        eps: float = 1e-8,
        weight_first: bool = True,
    ):
        self.topk = topk
        self.hidden_dim = hidden_dim
        self.eps = float(eps)
        self.weight_first = bool(weight_first)
        super().__init__()

    def forward_native(
        self,
        gemm2_output: torch.Tensor,
        expert_weights: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        rms_norm_weight: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Skip -1 indices and strip GEMM2 padding. The norm weight includes the +1 offset."""
        topk = self.topk
        hidden_dim = self.hidden_dim
        num_tokens = output.shape[0]
        idx_2d = expanded_idx_to_permuted_idx.view(num_tokens, topk)
        weights_2d = expert_weights.view(num_tokens, topk).to(torch.float32)

        output.zero_()
        for k in range(topk):
            perm_idx = idx_2d[:, k]  # [num_tokens]
            # No .any() early-out: a host sync here breaks CUDA graph capture;
            # the `valid` mask below already zeroes skipped experts.
            valid = perm_idx >= 0
            # Gather expert output rows
            gathered = gemm2_output[perm_idx.clamp(min=0)][:, :hidden_dim]
            w = rms_norm_weight.float()
            if self.weight_first:
                # Weight-first: rms_norm(weight * x)
                scaled = gathered.float() * w
                inv_rms = torch.rsqrt(
                    scaled.pow(2).mean(dim=-1, keepdim=True) + self.eps
                )
                normalized = scaled * inv_rms
            else:
                # Standard: rms_norm(x) * weight
                inv_rms = torch.rsqrt(
                    gathered.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
                )
                normalized = gathered.float() * inv_rms * w
            # Weighted accumulation. Select, don't multiply-mask: invalid
            # lanes gather garbage rows (clamp(0) on a possibly fully
            # unwritten torch.empty gemm2_output — a rank whose local experts
            # got zero hits never writes any row) and 0 * NaN = NaN would
            # poison the sum. torch.where drops the unselected branch without
            # a host-sync branch, so this stays stream-capture safe.
            w = weights_2d[:, k : k + 1]
            contribution = torch.where(
                valid.unsqueeze(-1), w * normalized, torch.zeros_like(normalized)
            ).to(output.dtype)
            output += contribution
