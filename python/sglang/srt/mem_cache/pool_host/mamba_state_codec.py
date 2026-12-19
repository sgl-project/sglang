# SPDX-License-Identifier: Apache-2.0
"""NVFP4 checkpoint layout and reference codec for [..., H, V, K] Mamba states."""

from __future__ import annotations

import torch

_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


class MambaStateCodec:
    """Block-16 NVFP4 (FP4 E2M1 + FP8 E4M3 block scales + FP32 global scale) codec.

    Packed row byte layout (16-byte aligned for DMA transfers):
        [0, data_bytes)                         : uint8 packed E2M1 nibbles (low=even K, high=odd K)
        [data_bytes, data_bytes + scale_bytes)  : uint8 bitcast FP8 E4M3 block-16 scales along K
        [data_bytes + scale_bytes, +4)          : little-endian FP32 global scale (amax / 2688.0)
        [+4, row_bytes)                         : zero padding to 16-byte alignment
    """

    def __init__(self, name: str, shape: tuple[int, ...], dtype: torch.dtype):
        if name != "nvfp4":
            raise ValueError(f"Unknown Mamba state codec {name!r}")
        if len(shape) != 3 or min(shape) <= 0 or dtype != torch.bfloat16:
            raise ValueError(
                "Expected BF16 Mamba state with a nonempty [H, V, K] shape"
            )
        self.name = name
        self.shape = shape
        self.dtype = dtype
        heads, v_dim, k_dim = shape
        elements = heads * v_dim * k_dim
        if k_dim % 16:
            raise ValueError("NVFP4 Mamba state requires K divisible by 16")
        self.data_bytes = elements // 2
        self.scale_bytes = elements // 16
        size = self.data_bytes + self.scale_bytes + 4
        # 16-byte alignment matches vectorized GPU/DMA copy granularity.
        self.row_bytes = (size + 15) // 16 * 16

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch reference encoder matching the Triton NVFP4 kernels bit-for-bit."""
        prefix = state.shape[:-3]
        elements = self.data_bytes * 2
        matrix = state.reshape(-1, elements).float()
        global_scale = matrix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20) / 2688.0
        norm = (
            (matrix / global_scale)
            .to(self.dtype)
            .float()
            .reshape(-1, elements // 16, 16)
        )
        block_amax = norm.abs().amax(dim=-1)
        block_scale_fp8 = (block_amax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        block_scale_f32 = block_scale_fp8.float()
        inv_scale = torch.where(block_scale_f32 > 0.0, 1.0 / block_scale_f32, 0.0)
        q_in = norm * inv_scale.unsqueeze(-1)

        sign = torch.where(q_in < 0.0, 8, 0).to(torch.uint8)
        ax = q_in.abs()
        mag = (
            (ax > 0.25).to(torch.uint8)
            + (ax >= 0.75).to(torch.uint8)
            + (ax > 1.25).to(torch.uint8)
            + (ax >= 1.75).to(torch.uint8)
            + (ax > 2.5).to(torch.uint8)
            + (ax >= 3.5).to(torch.uint8)
            + (ax > 5.0).to(torch.uint8)
        )
        nib = (sign | mag).reshape(-1, self.data_bytes, 2)
        packed_data = nib[..., 0] | (nib[..., 1] << 4)
        scale_u8 = block_scale_fp8.view(torch.uint8).reshape(-1, self.scale_bytes)
        gs_u8 = (
            global_scale.to(torch.float32).contiguous().view(torch.uint8).reshape(-1, 4)
        )

        packed = torch.zeros(
            (matrix.shape[0], self.row_bytes), dtype=torch.uint8, device=state.device
        )
        packed[:, : self.data_bytes] = packed_data
        packed[:, self.data_bytes : self.data_bytes + self.scale_bytes] = scale_u8
        start = self.data_bytes + self.scale_bytes
        packed[:, start : start + 4] = gs_u8
        return packed.reshape(*prefix, self.row_bytes)

    def decode(self, packed: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch reference decoder matching the Triton NVFP4 decoder bit-for-bit."""
        prefix = packed.shape[:-1]
        rows = packed.reshape(-1, self.row_bytes)
        data = rows[:, : self.data_bytes]
        scales_u8 = rows[:, self.data_bytes : self.data_bytes + self.scale_bytes]
        start = self.data_bytes + self.scale_bytes
        gs = (
            rows[:, start : start + 4]
            .contiguous()
            .view(torch.float32)
            .reshape(-1, 1, 1)
        )
        block_scale = (
            scales_u8.contiguous()
            .view(torch.float8_e4m3fn)
            .float()
            .reshape(-1, self.scale_bytes, 1)
            * gs
        )

        lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
        lo = lut[(data & 0x0F).to(torch.int64)]
        hi = lut[((data >> 4) & 0x0F).to(torch.int64)]
        vals = torch.stack((lo, hi), dim=-1).reshape(-1, self.scale_bytes, 16)
        out = (vals * block_scale).to(self.dtype)
        return out.reshape(*prefix, *self.shape)
