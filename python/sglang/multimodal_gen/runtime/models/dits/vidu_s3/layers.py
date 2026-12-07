# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/layers.py).
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .quantized import Int8Linear

logger = init_logger(__name__)
_SWIGLU = BitExactFusionGate("Vidu S3 FP32 SwiGLU", per_signature=True)
_SWIGLU_INT8 = BitExactFusionGate("Vidu S3 fused SwiGLU+INT8", per_signature=True)

_INT8_SWIGLU = BitExactFusionGate("Vidu S3 INT8 FC1 + SwiGLU", per_signature=True)


def _swiglu(packed: Tensor, dtype: torch.dtype) -> Tensor:
    def eager() -> Tensor:
        gate, up = packed.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(dtype)

    if (
        packed.is_cuda
        and torch.version.hip is None
        and packed.dtype == dtype == torch.bfloat16
        and not packed.requires_grad
        and not torch.compiler.is_compiling()
        and packed.is_contiguous()
        and packed.shape[-1] % 32 == 0
        and packed.storage_offset() % 16 == 0
        and 0 < packed.numel() < (1 << 31)
    ):
        from sglang.kernels.ops.activation.activation import silu_and_mul_with_fp32_gate

        return _SWIGLU.run(
            lambda: silu_and_mul_with_fp32_gate(packed),
            eager,
            sig=(packed.device, packed.shape[-1]),
            logger=logger,
        )
    return eager()


@triton.jit
def _rmsnorm_scale_kernel(
    X,
    SCALE,
    SELECTOR,
    RESIDUAL,
    OUT,
    HIDDEN,
    SCALE_ROW,
    BLOCK: tl.constexpr,
    HAS_SELECTOR: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    ROUND_NORM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < HIDDEN
    value = tl.load(X + token * HIDDEN + col, valid, other=0).to(tl.float32)
    normalized = value * tl.rsqrt(tl.sum(value * value, axis=0) / HIDDEN + 1e-6)
    if ROUND_NORM:
        normalized = normalized.to(tl.bfloat16, fp_downcast_rounding="rtne").to(
            tl.float32
        )
    scale = SCALE
    if HAS_SELECTOR:
        scale += tl.load(SELECTOR + token).to(tl.int64) * SCALE_ROW
    delta = normalized * tl.load(scale + col, valid, other=0).to(tl.float32)
    delta = delta.to(tl.bfloat16, fp_downcast_rounding="rtne")
    if ADD_RESIDUAL:
        original = tl.load(RESIDUAL + token * HIDDEN + col, valid, other=0)
        delta = (original.to(tl.float32) + delta.to(tl.float32)).to(
            tl.bfloat16, fp_downcast_rounding="rtne"
        )
    tl.store(OUT + token * HIDDEN + col, delta, valid)


def fused_rmsnorm_scale(
    x: Tensor,
    scale: Tensor,
    residual: Tensor | None = None,
    *,
    selector: Tensor | None = None,
    round_norm: bool,
) -> Tensor | None:
    """``[residual +] rmsnorm(x) * scale`` in one pass, or None if unsupported.

    Keeps the caller's BF16 rounding points (after the norm when round_norm,
    after the scale, after the residual add) and FP32 statistics; only the
    order of the sum of squares differs from ATen. Callers gate this on
    request_allows_lossless().
    """
    hidden = x.shape[-1] if x.dim() else 0
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and 0 < hidden <= 8192
        and scale.stride(-1) == 1
        and scale.dim() == (1 if selector is None else 2)
        and scale.shape[-1] == hidden
        and (
            residual is None
            or (
                residual.is_contiguous()
                and residual.shape == x.shape
                and residual.dtype == x.dtype
            )
        )
        and (selector is None or selector.numel() * hidden == x.numel())
    ):
        return None
    out = torch.empty_like(x)
    tokens = x.numel() // hidden
    if tokens:
        with torch.cuda.device(x.device):
            _rmsnorm_scale_kernel[(tokens,)](
                x,
                scale,
                scale if selector is None else selector.contiguous(),
                x if residual is None else residual,
                out,
                hidden,
                scale.stride(0) if selector is not None else 0,
                triton.next_power_of_2(hidden),
                selector is not None,
                residual is not None,
                round_norm,
                num_warps=8,
                enable_fp_fusion=False,
            )
    return out


def validate_i0_renoise_t(t: float | None) -> float:
    if t is None:
        return 0.0
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 1:
        raise ValueError("i0_renoise_t must be a number in [0, 1]")
    return float(t)


def renoise_avatar_head(tokens: Tensor, t: float, seed: int) -> Tensor:
    rng = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**64))
    noise = torch.randn(tokens.shape, generator=rng, device="cpu", dtype=torch.float32)
    return (1 - t) * tokens + t * noise.to(tokens.device)


class ViduS3BackboneBlock(nn.Module):
    def forward(self, operation, *args, **kwargs):
        # Condition prefill and denoising share weights. Both must enter
        # Module.__call__ so the layerwise residency hooks surround either pass.
        return operation(*args, **kwargs)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = (
            F.silu(hidden.float()).to(hidden.dtype)
            if self.fp32_silu
            else F.silu(hidden)
        )
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(
            4, dim=-1
        )
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        tp_group=None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            full_width = ffn_hidden_size
            alignment = 64 if quantized else 1
            groups, tail = divmod(full_width, alignment)
            if tail or groups < tp_group.world_size:
                raise ValueError(
                    "Cannot split the Vidu FFN into whole quantization groups"
                )
            base, extra = divmod(groups, tp_group.world_size)
            rank = tp_group.rank_in_group
            start = (base * rank + min(rank, extra)) * alignment
            ffn_hidden_size = (base + int(rank < extra)) * alignment
        if quantized:
            self.linear_fc1 = Int8Linear(
                hidden_size, 2 * ffn_hidden_size, group_size=128
            )
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(
                hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype
            )
            self.linear_fc2 = nn.Linear(
                ffn_hidden_size, hidden_size, bias=False, dtype=dtype
            )

        # Set by interleave_fc1: FC1 rows alternate 64 gate and 64 up rows.
        self.fc1_interleaved = False
        if tp_group is not None:
            # FC1 stores the complete gate followed by the complete up projection.
            self.linear_fc1.checkpoint_slices = {"weight": (0, 2, full_width, start)}
            self.linear_fc2.checkpoint_slices = {"weight": (1, 1, full_width, start)}
            if quantized:
                self.linear_fc1.checkpoint_slices["weight_scale"] = (
                    0,
                    2,
                    full_width,
                    start,
                )
                self.linear_fc2.checkpoint_slices["weight_scale"] = (
                    1,
                    1,
                    full_width // alignment,
                    start // alignment,
                )

    def interleave_fc1(self) -> None:
        """Let int8_swiglu_quantize fuse FC1, SwiGLU and FC2's quantization.

        Only for INT8 weights without tensor parallelism, after loading.
        """
        from sglang.kernels.ops.gemm.vidu_s3_int8 import interleave_gate_up

        fc1 = self.linear_fc1
        width = fc1.weight.shape[0] // 2
        if self.fc1_interleaved or width % 64 or self.tp_group is not None:
            return
        by_group = fc1.weight_scale.T.is_contiguous()
        fc1.weight = interleave_gate_up(fc1.weight).contiguous()
        scale = interleave_gate_up(fc1.weight_scale).contiguous()
        fc1.weight_scale = scale.T.contiguous().T if by_group else scale
        self.fc1_interleaved = True

    def forward(self, x: Tensor) -> Tensor:
        if self.fc1_interleaved:
            return self._int8_swiglu_forward(x)
        fc1_out = self.linear_fc1(x)
        if (
            isinstance(self.linear_fc2, Int8Linear)
            and fc1_out.is_cuda
            and torch.version.hip is None
            and fc1_out.dtype == x.dtype == torch.bfloat16
            and not fc1_out.requires_grad
            and not torch.compiler.is_compiling()
        ):
            out_dtype = torch.float32 if self.tp_group is not None else None

            def eager() -> Tensor:
                hidden = _swiglu(fc1_out, x.dtype)
                if out_dtype is not None:
                    hidden = hidden.to(out_dtype)
                return self.linear_fc2(hidden)

            out = _SWIGLU_INT8.run(
                lambda: self.linear_fc2.forward_swiglu(fc1_out, out_dtype=out_dtype),
                eager,
                sig=(
                    fc1_out.device,
                    fc1_out.shape[-1],
                    self.linear_fc2.weight.dtype,
                    out_dtype,
                ),
                logger=logger,
            )
            if self.tp_group is None:
                return out
            return self.tp_group.all_reduce(out).to(x.dtype)
        hidden = _swiglu(fc1_out, x.dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        # Round only after combining the partial products of the INT8 K groups.
        if isinstance(self.linear_fc2, Int8Linear):
            hidden = hidden.float()
        return self.tp_group.all_reduce(self.linear_fc2(hidden)).to(x.dtype)

    def _int8_swiglu_forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_int8 import (
            int8_linear_quantized,
            int8_swiglu_quantize,
        )

        fc1, fc2 = self.linear_fc1, self.linear_fc2

        def fused() -> Tensor:
            quantized, scales = int8_swiglu_quantize(x, fc1.weight, fc1.weight_scale)
            out = int8_linear_quantized(
                quantized, scales, fc2.weight, fc2.weight_scale, x.dtype
            )
            return out.view(*x.shape[:-1], out.shape[-1])

        def reference() -> Tensor:
            packed = fc1(x)
            blocks = packed.unflatten(-1, (-1, 2, 64))
            gate = blocks[..., 0, :].flatten(-2)
            up = blocks[..., 1, :].flatten(-2)
            return fc2((F.silu(gate.float()) * up.float()).to(x.dtype))

        if not (x.is_cuda and x.dtype == torch.bfloat16 and x.numel()):
            return reference()
        return _INT8_SWIGLU.run(
            fused, reference, sig=(x.device, fc1.weight.shape[0]), logger=logger
        )


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer(
            "y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype)
        )
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)
