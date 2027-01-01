# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import torch

from sglang.srt.runtime_context import get_platform

E2M1_MAX = 6.0
# E2M1 format: 1 sign bit + 2 exponent bits + 1 mantissa bit = 4 bits
# 16 possible values: 0x0-0xF
# Negative values: 0x8-0xF (sign bit = 1)
# Positive values: 0x0-0x7 (sign bit = 0)
# Keep constants as Python literals. Compiled helpers materialize them with
# input.new_tensor(), so they follow the caller device without a global GPU tensor
# or a CPU tensor .to(device) in the hot path.
E2M1_VALUES = (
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
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Rounding to nearest with ties to the even code, as the hardware cvt.rn does:
# a magnitude moves up a code past these midpoints, and at or past the others.
_E2M1_UP_ABOVE = (0.25, 1.25, 2.5, 5.0)
_E2M1_UP_AT_OR_ABOVE = (0.75, 1.75, 3.5)
FLOAT8_E4M3_MAX = 448.0


def _nvfp4_quantize_torch(
    tensor_2d: torch.Tensor, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4 quantize in PyTorch: ``[R, D]`` to (``[R, D/2]`` uint8 payload with
    the even element in the low nibble, ``[R, D/16]`` uint8 E4M3 block scales)."""
    rows, dim = tensor_2d.shape
    gs = global_scale.float().reshape(())
    blocks = tensor_2d.float().view(rows, dim // 16, 16)
    amax = blocks.abs().amax(-1)
    # Saturate at E4M3's max like the hardware conversion.
    scale = (amax / (E2M1_MAX * gs)).clamp(max=FLOAT8_E4M3_MAX).to(torch.float8_e4m3fn)
    # Guard on the decoded scale, as the native kernel does: a nonzero block whose
    # scale underflows to E4M3 zero stores an all-zero payload.
    denom = scale.float() * gs
    inv = torch.where(denom != 0, 1.0 / denom, 0.0)
    scaled = blocks * inv.unsqueeze(-1)
    mag = scaled.abs()
    codes = sum((mag > t).to(torch.uint8) for t in _E2M1_UP_ABOVE) + sum(
        (mag >= t).to(torch.uint8) for t in _E2M1_UP_AT_OR_ABOVE
    )
    codes = (codes | ((scaled < 0).to(torch.uint8) << 3)).view(rows, dim // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4), scale.view(torch.uint8)


class FP4MXBlock16KVQuantizeUtil:
    """Block-wise FP4 (E2M1) quantization for KV cache.

    Similar to MXFP4 but uses block_size=16 (MXFP4 spec defines block_size=32).
    Each block of 16 elements shares one uint8 exponent-only scale factor.
    """

    @staticmethod
    def _quantize_with_exp(reshaped, scale_exp, bounds, values):
        """Quantize blocks with a given per-block power-of-two scale exponent.

        Args:
            reshaped: Input tensor of shape [B, M*N/16, 16].
            scale_exp: Per-block exponent of shape [B, M*N/16, 1]; the scale
                applied to a block is ``2 ** scale_exp``.
            bounds: E2M1 rounding midpoints.
            values: E2M1 grid magnitudes.

        Returns:
            (fp4_vals, recon): unpacked FP4 nibble values of shape
            [B, M*N/16, 16] and the dequantized values in the same shape,
            computed with the same grid mapping ``batched_dequantize`` uses.
        """
        # Apply scaling
        scaled = reshaped / torch.exp2(scale_exp)

        # Quantize to FP4
        sign_bits = (scaled < 0).to(torch.uint8) << 3
        abs_vals = scaled.abs()

        # Pure tensor version (CUDA Graph safe)
        magnitude_bits = torch.sum(abs_vals.unsqueeze(-1) >= bounds, dim=-1)

        # Combine sign and magnitude
        fp4_vals = sign_bits + magnitude_bits.to(torch.uint8)

        # Dequantized values, for per-block error measurement.
        magnitude_idx = fp4_vals & 0x07
        float_vals = values[magnitude_idx.long()]
        float_vals = torch.where((fp4_vals & 0x08) != 0, -float_vals, float_vals)
        recon = float_vals * torch.exp2(scale_exp)
        return fp4_vals, recon

    @staticmethod
    @torch.compile
    def batched_quantize(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """

        Quantize tensor to KVFP4 format
        Args:
            tensor: Input tensor of shape [B, M, N]

        Returns:
            quant_tensor: Quantized tensor of shape [B, M, N/2]
            scale_factors: Scale factors of shape [B, M*N/16]
        """
        b, m, n = tensor.shape

        # Reshape to [B, M*N/16, 16] for block-wise quantization
        reshaped = tensor.view(b, m * n // 16, 16)

        # Compute scale factors per block. The scale must stay a power of two
        # (the format stores a uint8 exponent), but the old rule always took
        # the ceiling exponent, so a block whose largest value lands just above
        # a grid multiple of 2**k got a grid twice as coarse as needed. Try
        # both the ceiling exponent and the one below it and keep whichever
        # gives the smaller per-block round-trip squared error. The coarser
        # (ceiling) exponent never clips, while the finer one may clip the
        # block max to 6, so the error comparison decides the trade-off per
        # block; a still coarser exponent is always dominated by the ceiling
        # one, and a still finer one never won on key-like tensors, so two
        # candidates are enough.
        block_max = reshaped.abs().max(dim=-1, keepdim=True).values
        scale_exp_hi = torch.ceil(
            torch.log2(torch.clamp(block_max / E2M1_MAX, min=1e-10))
        )
        scale_exp_lo = scale_exp_hi - 1

        bounds = tensor.new_tensor(E2M1_BOUNDS, dtype=torch.float32)
        values = tensor.new_tensor(E2M1_VALUES[:8], dtype=torch.float32)
        fp4_hi, recon_hi = FP4MXBlock16KVQuantizeUtil._quantize_with_exp(
            reshaped, scale_exp_hi, bounds, values
        )
        fp4_lo, recon_lo = FP4MXBlock16KVQuantizeUtil._quantize_with_exp(
            reshaped, scale_exp_lo, bounds, values
        )

        err_hi = ((reshaped.float() - recon_hi) ** 2).sum(dim=-1, keepdim=True)
        err_lo = ((reshaped.float() - recon_lo) ** 2).sum(dim=-1, keepdim=True)
        use_lo = err_lo < err_hi

        scale_exp = torch.where(use_lo, scale_exp_lo, scale_exp_hi)
        fp4_vals = torch.where(use_lo, fp4_lo, fp4_hi)
        scale_factors = (scale_exp + 127).squeeze(-1).to(torch.uint8)

        # Pack two FP4 values into one uint8
        fp4_reshaped = fp4_vals.view(b, m, n)
        packed = (fp4_reshaped[..., 1::2] << 4) + fp4_reshaped[..., 0::2]

        return packed, scale_factors

    @staticmethod
    @torch.compile
    def batched_dequantize(
        quant_tensor: torch.Tensor,
        scale_factors: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Dequantize KVFP4 tensor
        Args:
            quant_tensor: Quantized tensor of shape [B, M, N/2]
            scale_factors: Scale factors of shape [B, M*N/16]
            dtype: Target dtype for output

        Returns:
            Dequantized tensor of shape [B, M, N]
        """
        b, m, n_half = quant_tensor.shape
        n = n_half * 2

        # More efficient unpacking using bit operations
        fp4_vals = torch.empty(b, m, n, dtype=torch.uint8, device=quant_tensor.device)
        fp4_vals[..., 0::2] = quant_tensor & 0x0F
        fp4_vals[..., 1::2] = (quant_tensor >> 4) & 0x0F

        # Extract sign and magnitude
        sign_mask = (fp4_vals & 0x08) != 0
        magnitude_idx = fp4_vals & 0x07

        # Convert to float values
        values = quant_tensor.new_tensor(E2M1_VALUES[:8], dtype=torch.float32)
        float_vals = values[magnitude_idx.long()]
        float_vals = torch.where(sign_mask, -float_vals, float_vals)

        # Reshape for block-wise scaling
        reshaped = float_vals.view(b, m * n // 16, 16)

        # Apply scale factors
        scale_exp = scale_factors.float() - 127
        scaled = reshaped * torch.exp2(scale_exp.unsqueeze(-1))

        return scaled.view(b, m, n).to(dtype)


class NVFP4KVQuantizeUtil:
    """Utility class for NVFP4 quantization and dequantization with two-level scaling
    (global FP32 + block FP8 E4M3).

    Quantize formula:  x_fp4 * block_scale * global_scale = x_bf16
    - Quantize: ``nvfp4_kv_quantize`` (SM100+), PyTorch fallback (SM90)
    - Dequantize: ``nvfp4_kv_dequantize`` (SM100+), PyTorch fallback (SM90)
    """

    @staticmethod
    def quantize(
        tensor: torch.Tensor, global_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize BF16/FP16 tensor to NVFP4 format.

        Requires SM90+.  Uses ``nvfp4_kv_quantize`` on SM100+ (native PTX),
        falls back to PyTorch on SM90, where FlashInfer's FP4 quantizers
        refuse to run.

        Args:
            tensor: Input tensor of shape [B, M, N]
            global_scale: Global scale factor (float32 scalar or 1-element tensor)

        Returns:
            (fp4_data, block_scales, global_scale):
                fp4_data: shape [B, M, N/2], dtype uint8
                block_scales: shape [B, M, N/16], dtype float8_e4m3fn
                global_scale: passthrough
        """

        assert (
            get_platform().is_sm100 or get_platform().is_sm120 or get_platform().is_sm90
        ), "NVFP4 KV cache quantize requires SM100/SM120 or SM90 fallback GPU"

        b, m, n = tensor.shape
        tensor_2d = tensor.reshape(b * m, n)

        # The KV cache path passes preloaded per-layer scales already on device.
        # Keep scalar/0-d support for tests and future fallback paths, but do not
        # silently move tensor scales here.
        if isinstance(global_scale, (int, float)):
            global_scale = torch.tensor(
                [global_scale], dtype=torch.float32, device=tensor.device
            )
        elif global_scale.dim() == 0:
            global_scale = global_scale.unsqueeze(0)
        elif global_scale.device != tensor.device:
            raise ValueError(
                "NVFP4 global scale tensor must already be on the KV tensor device."
            )

        if get_platform().is_sm100 or get_platform().is_sm120:
            from flashinfer import nvfp4_kv_quantize

            # nvfp4_kv_quantize takes global_scale directly (not inverted)
            fp4_2d, scales_2d = nvfp4_kv_quantize(tensor_2d, global_scale)
        else:
            fp4_2d, scales_2d = _nvfp4_quantize_torch(tensor_2d, global_scale)

        fp4_data = fp4_2d.view(b, m, fp4_2d.shape[-1])
        block_scales = scales_2d.view(b, m, scales_2d.shape[-1]).view(
            torch.float8_e4m3fn
        )
        return fp4_data, block_scales, global_scale

    @staticmethod
    def dequantize(
        quant_tensor: torch.Tensor,
        block_scales: torch.Tensor,
        global_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Dequantize NVFP4 tensor to BF16/FP16.

        Uses ``nvfp4_kv_dequantize`` on SM100+, falls back to pure PyTorch
        E2M1 LUT on SM90.

        Args:
            quant_tensor: Packed FP4 data of shape [B, M, N/2] (uint8)
            block_scales: Per-block FP8 E4M3 scales of shape [B, M, N/16]
            global_scale: Global scale factor (float32)
            dtype: Output dtype (bfloat16 or float16)

        Returns:
            Dequantized tensor of shape [B, M, N]
        """

        b, m, n_half = quant_tensor.shape

        # The KV cache path passes preloaded per-layer scales already on device.
        # Keep scalar/0-d support for tests and future fallback paths, but do not
        # silently move tensor scales here.
        if isinstance(global_scale, (int, float)):
            global_scale = torch.tensor(
                [global_scale], dtype=torch.float32, device=quant_tensor.device
            )
        elif global_scale.dim() == 0:
            global_scale = global_scale.unsqueeze(0)
        elif global_scale.device != quant_tensor.device:
            raise ValueError(
                "NVFP4 global scale tensor must already be on the KV tensor device."
            )

        if get_platform().is_sm100 or get_platform().is_sm120:
            from flashinfer import nvfp4_kv_dequantize

            quant_2d = quant_tensor.view(torch.uint8).reshape(b * m, n_half)
            scales_2d = block_scales.view(torch.uint8).reshape(b * m, -1)
            output_2d = nvfp4_kv_dequantize(
                quant_2d, scales_2d, global_scale, output_dtype=dtype
            )
            return output_2d.reshape(b, m, -1)
        else:
            assert get_platform().is_sm90, (
                "NVFP4 KV cache dequantize requires SM100/SM120 or SM90 fallback GPU"
            )
            # Pure PyTorch fallback for SM90
            n = n_half * 2
            fp4_vals = torch.empty(
                b, m, n, dtype=torch.uint8, device=quant_tensor.device
            )
            fp4_vals[..., 0::2] = quant_tensor & 0x0F
            fp4_vals[..., 1::2] = (quant_tensor >> 4) & 0x0F
            values = quant_tensor.new_tensor(E2M1_VALUES, dtype=torch.float32)
            float_vals = values[fp4_vals.long()]
            reshaped = float_vals.view(b, m * n // 16, 16)
            block_scales_float = block_scales.float().reshape(b, m * n // 16, 1)
            scaled = reshaped * block_scales_float
            return (scaled.view(b, m, n) * global_scale).to(dtype)
