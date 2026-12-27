import torch
from torch import nn

from sglang.srt.runtime_context import get_platform


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        pre_affine: bool = False,
        output_dtype: torch.dtype | None = None,
        elementwise_affine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.output_dtype = output_dtype
        self.weight = (
            nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None
        )
        self.pre_weight = nn.Parameter(torch.ones(hidden_size)) if pre_affine else None
        self.hip = get_platform().is_hip
        self.npu = get_platform().is_npu

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if self.npu:
            from sglang.srt.hardware_backend.npu.inkling2.ops import rms_norm
        elif self.hip:
            from sglang.kernels.ops.layernorm.inkling2_norm_hip import rms_norm
        else:
            from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm

        return rms_norm(
            x,
            self.weight,
            self.eps,
            pre_weight=self.pre_weight,
            output_dtype=self.output_dtype,
            out=out,
        )
