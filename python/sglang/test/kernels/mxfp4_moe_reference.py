"""Torch oracles for the MXFP4 Triton kernels.

``fp4_weight`` decodes e2m1 bytes and ue8m0 scale codes exactly, as the
``fp4_bytes`` decoders must.
"""

import torch

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def fp4_weight(packed: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """e2m1 bytes [..., K // 2] and ue8m0 codes [..., K // 32] -> float32 [..., K]."""
    b = packed.view(torch.uint8).long()
    nibbles = torch.stack([b & 15, b >> 4], -1).flatten(-2)
    values = torch.tensor(E2M1, device=b.device)[nibbles]
    scale = torch.ldexp(
        torch.ones(codes.shape, device=b.device), codes.view(torch.uint8).int() - 127
    )
    return values * scale.repeat_interleave(32, -1)
