# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/).
"""Shared Vidu S3 layers: requests, quantized projections, CUDA graphs and blocks."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.kernels.ops.gemm.vidu_s3_int8 import sm90_gemm_available
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

Mode = Literal["prefill", "decode"]


@dataclass
class ViduS3AvatarBackboneRequest:
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    audio_ref: Tensor | None = None
    speech_cond: Tensor | None = None
    resolution: tuple[int, int] = (720, 1280)
    duration: float = 0.0
    seed: int = 0
    cond_video_latent: Tensor | None = None
    references: tuple[Tensor, ...] = ()
    mode: Mode = "decode"
    # The live worker owns an immutable tuple until the reference queue changes.
    cache_references: bool = False


@dataclass
class ViduS3EditingBackboneRequest:
    source_latent: Tensor
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    reference_latents: tuple[Tensor, ...] = ()
    seed: int = 0
    mode: Mode = "decode"


@dataclass
class ViduS3AvatarRefinerRequest:
    video_latent: Tensor
    audio_ref: Tensor | None = None
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3EditingRefinerRequest:
    video_latent: Tensor
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


# Minimum free GPU memory required before lazily caching unpacked W4A8 weights.
# Keeps 32 GiB cards and layerwise-offloaded runs on the zero-overhead packed path.
_DERIVED_CACHE_MIN_FREE_BYTES = 20 * 1024**3


def validate_i0_renoise_t(t: float | None) -> float:
    if t is None:
        return 0.0
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 1:
        raise ValueError("i0_renoise_t must be a number in [0, 1]")
    return float(t)


def renoise_avatar_head(tokens: Tensor, t: float, seed: int) -> Tensor:
    """Mix the portrait latent with seeded noise for the replacement sink KV."""
    rng = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**64))
    noise = torch.randn(tokens.shape, generator=rng, device="cpu", dtype=torch.float32)
    return (1 - t) * tokens + t * noise.to(tokens.device)


def _can_cache_derived_weight(weight: Tensor, extra_bytes: int) -> bool:
    if (
        not weight.is_cuda
        or torch.version.hip is not None
        or getattr(weight, "_sglang_layerwise_offloaded", False)
    ):
        return False
    free_bytes, _ = torch.cuda.mem_get_info(weight.device)
    return free_bytes - extra_bytes >= _DERIVED_CACHE_MIN_FREE_BYTES


def _weight_cache_key(tensor: Tensor) -> tuple[int, int, torch.device]:
    return (tensor.data_ptr(), tensor._version, tensor.device)


def prepare_int8_weights(model: nn.Module, device: torch.device) -> None:
    """Store every Int8Linear in the layout this GPU's kernel reads fastest.

    On SM103 the weights' INT8 values are held in BF16, which represents
    -127..127 exactly; the BF16 kernel returns the same bits as the INT8 kernel
    and costs one extra byte per weight. On SM12x the weight scales are stored
    group-major, with the same values and shape, and each gated MLP fuses FC1,
    SwiGLU and FC2's activation quantization (``interleave_fc1``).
    """
    from sglang.kernels.ops.gemm.vidu_s3_int8 import (
        exact_bf16_supported,
        scales_by_group_supported,
    )

    bf16 = exact_bf16_supported(device)
    by_group = scales_by_group_supported(device)
    for module in model.modules():
        if not isinstance(module, Int8Linear):
            continue
        if bf16 and module.weight.dtype == torch.int8:
            module.weight = module.weight.to(torch.bfloat16)
        if by_group:
            module.weight_scale = module.weight_scale.T.contiguous().T
    if by_group:
        for module in model.modules():
            if isinstance(module, GatedMLP) and isinstance(
                module.linear_fc1, Int8Linear
            ):
                module.interleave_fc1()


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales.

    ``weight`` holds INT8 values, stored as INT8 or, after
    ``prepare_int8_weights``, as BF16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if (
            in_features <= 0
            or out_features <= 0
            or group_size <= 0
            or in_features % group_size
        ):
            raise ValueError(
                "INT8 dimensions must be positive and in_features divisible by group_size"
            )
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.int8)
        )
        self.register_buffer(
            "weight_scale",
            torch.empty(out_features, in_features // group_size, dtype=torch.float32),
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_linear

        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias

    @property
    def group_size(self) -> int:
        return self.weight.shape[1] // self.weight_scale.shape[1]

    @property
    def scales_by_group(self) -> bool:
        return bool(self.weight_scale.T.is_contiguous())

    def can_accept_prequantized(self) -> bool:
        return (
            self.weight.is_cuda
            and self.weight.dtype in (torch.int8, torch.bfloat16)
            and self.weight_scale.ndim == 2
            and self.group_size > 0
            and (self.group_size & (self.group_size - 1)) == 0
        )

    def forward_quantized(
        self,
        quantized: Tensor,
        scales: Tensor,
        shape: tuple[int, ...],
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_linear_from_quantized

        out = int8_linear_from_quantized(
            quantized, scales, self.weight, self.weight_scale, out_dtype
        ).view(*shape[:-1], self.weight.shape[0])
        return out if self.bias is None else out + self.bias

    def forward_swiglu(
        self, fc1_out: Tensor, *, out_dtype: torch.dtype | None = None
    ) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_swiglu_linear

        out = int8_swiglu_linear(
            fc1_out, self.weight, self.weight_scale, out_dtype=out_dtype
        )
        return out if self.bias is None else out + self.bias


class DequantizedLinear(nn.Module):
    """Dense copy of an Int8Linear: weight * group scale, rounded once to dtype.

    Selected by ``--component-precisions <component>=bf16``. Activations are no
    longer quantized, so outputs differ from the native W8A8 checkpoint path.
    """

    def __init__(self, source: Int8Linear, dtype: torch.dtype):
        super().__init__()
        n, k = source.weight.shape
        groups = source.weight_scale.shape[1]
        weight = (
            source.weight.float().view(n, groups, k // groups)
            * source.weight_scale[..., None]
        ).view(n, k)
        self.weight = nn.Parameter(weight.to(dtype), requires_grad=False)
        self.bias = source.bias

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


def dequantize_int8_linears(model: nn.Module, dtype: torch.dtype) -> int:
    """Replace every Int8Linear with a DequantizedLinear and restore interleaved FC1 rows."""
    replaced = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, Int8Linear):
                setattr(module, name, DequantizedLinear(child, dtype))
                replaced += 1
        if isinstance(module, GatedMLP) and module.fc1_interleaved:
            # Keeping FC1 interleaved traps BF16 on eager slicing instead of _swiglu.
            fc1 = module.linear_fc1
            fc1.weight = nn.Parameter(
                fc1.weight.unflatten(0, (-1, 2, 64))
                .transpose(0, 1)
                .flatten(0, 2)
                .contiguous(),
                requires_grad=False,
            )
            module.fc1_interleaved = False
    return replaced


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.

    ``slices > 1`` holds several row-parallel export slices on one device: each
    slice keeps its own scales and smoothing over its own input band, and the
    partial products are summed as the tensor-parallel all-reduce would.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        slices: int = 1,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or slices <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features, self.slices = in_features, slices
        padded = (in_features + 127) // 128 * 128
        lead = (slices,) if slices > 1 else ()
        self.register_buffer(
            "weight", torch.empty(*lead, out_features, padded // 2, dtype=torch.uint8)
        )
        self.register_buffer(
            "group_scale",
            torch.empty(*lead, out_features, padded // 16, dtype=torch.uint8),
        )
        self.register_buffer(
            "channel_scale", torch.empty(*lead, out_features, dtype=torch.float32)
        )
        self.register_buffer(
            "inv_smooth", torch.empty(*lead, padded, dtype=torch.float32)
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        )
        self._unpacked_key: (
            tuple[tuple[int, int, torch.device], tuple[int, int, torch.device]] | None
        ) = None
        self._unpacked_weight: Tensor | None = None

    def _apply(self, fn, recurse=True):
        self._unpacked_key = None
        self._unpacked_weight = None
        return super()._apply(fn, recurse=recurse)

    def _get_unpacked_weight(self) -> Tensor | None:
        if not self.weight.is_cuda or torch.version.hip is not None:
            return None
        cap = torch.cuda.get_device_capability(self.weight.device)
        if cap < (9, 0):
            return None
        key = (_weight_cache_key(self.weight), _weight_cache_key(self.group_scale))
        if self._unpacked_key != key:
            from sglang.kernels.ops.gemm.vidu_s3_w4a8 import unpack_w4a8_weight

            # SM103 uses BF16-TC; SM90/SM100 use native INT8 Tensor Cores (torch._int_mm).
            target_dtype = torch.bfloat16 if cap == (10, 3) else torch.int8
            padded_k = self.weight.shape[-1] * 2
            extra_bytes = (
                self.weight.shape[0]
                * padded_k
                * (2 if target_dtype == torch.bfloat16 else 1)
            )
            if _can_cache_derived_weight(self.weight, extra_bytes):
                self._unpacked_weight = unpack_w4a8_weight(
                    self.weight, self.group_scale, dtype=target_dtype
                )
            else:
                self._unpacked_weight = None
            self._unpacked_key = key
        return self._unpacked_weight

    def forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_w4a8 import w4a8_linear

        if self.slices > 1:
            if x.shape[-1] != self.slices * self.in_features:
                raise ValueError(
                    f"Expected {self.slices * self.in_features} input channels, got {x.shape[-1]}"
                )
            out = None
            for i, part in enumerate(x.split(self.in_features, dim=-1)):
                partial = w4a8_linear(
                    part,
                    self.weight[i],
                    self.group_scale[i],
                    self.channel_scale[i],
                    self.inv_smooth[i],
                ).float()
                out = partial if out is None else out.add_(partial)
            out = out.to(x.dtype)
            return out if self.bias is None else out + self.bias
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input channels, got {x.shape[-1]}"
            )
        out = w4a8_linear(
            x,
            self.weight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            unpacked_weight=self._get_unpacked_weight(),
        )
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(
        self, num_experts: int, in_features: int, out_features: int, *, slices: int = 1
    ):
        super().__init__()
        if min(num_experts, in_features, out_features, slices) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features, self.slices = in_features, slices
        padded = (in_features + 127) // 128 * 128
        lead = (slices,) if slices > 1 else ()
        self.register_buffer(
            "weight",
            torch.empty(
                *lead, num_experts, out_features, padded // 2, dtype=torch.uint8
            ),
        )
        self.register_buffer(
            "group_scale",
            torch.empty(
                *lead, num_experts, out_features, padded // 16, dtype=torch.uint8
            ),
        )
        self.register_buffer(
            "channel_scale",
            torch.empty(*lead, num_experts, out_features, dtype=torch.float32),
        )
        self.register_buffer(
            "inv_smooth", torch.empty(*lead, num_experts, padded, dtype=torch.float32)
        )
        self._unpacked_key: (
            tuple[tuple[int, int, torch.device], tuple[int, int, torch.device]] | None
        ) = None
        self._unpacked_weight: Tensor | None = None

    def _apply(self, fn, recurse=True):
        self._unpacked_key = None
        self._unpacked_weight = None
        return super()._apply(fn, recurse=recurse)

    def _get_unpacked_weight(self) -> Tensor | None:
        if not self.weight.is_cuda or torch.version.hip is not None:
            return None
        cap = torch.cuda.get_device_capability(self.weight.device)
        if cap < (9, 0):
            return None
        key = (_weight_cache_key(self.weight), _weight_cache_key(self.group_scale))
        if self._unpacked_key != key:
            from sglang.kernels.ops.gemm.vidu_s3_w4a8 import unpack_w4a8_weight

            # Keep grouped expert weights in INT8 (1 byte/weight) for HBM efficiency;
            # SM90/SM100 run native INT8 TMA dots and SM103 widens to BF16 in registers.
            extra_bytes = self.weight.numel() * 2
            if _can_cache_derived_weight(self.weight, extra_bytes):
                self._unpacked_weight = unpack_w4a8_weight(
                    self.weight, self.group_scale, dtype=torch.int8
                )
            else:
                self._unpacked_weight = None
            self._unpacked_key = key
        return self._unpacked_weight

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from sglang.kernels.ops.moe.vidu_s3_moe import grouped_w4a8_linear

        if self.slices > 1:
            out = None
            for i, part in enumerate(x.split(self.in_features, dim=-1)):
                partial = grouped_w4a8_linear(
                    part,
                    self.weight[i],
                    self.group_scale[i],
                    self.channel_scale[i],
                    self.inv_smooth[i],
                    routing,
                    gather=gather,
                ).float()
                out = partial if out is None else out.add_(partial)
            return out.to(x.dtype)
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input channels, got {x.shape[-1]}"
            )
        return grouped_w4a8_linear(
            x,
            self.weight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            routing,
            gather=gather,
            unpacked_weight=self._get_unpacked_weight(),
        )


def graphs_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        return bool(get_global_server_args().enable_breakable_cuda_graph)
    except Exception:
        return False


class RollingWindowGraphRunner(BaseBreakableCudaGraphRunner):
    """Capture a step signature the second time it runs, then replay it.

    Once the KV window is full every chunk repeats the same shapes, so the
    first sighting runs eager and later ones replay. Inputs are copied into
    the captured buffers on each replay and outputs are cloned, so cached KV
    never aliases graph memory.
    """

    def __init__(self, forward: Callable, device: torch.device) -> None:
        super().__init__(forward, device)
        self._seen: set[tuple] = set()

    def _should_capture_on_call(self, key: tuple) -> bool:
        if key in self._seen:
            return True
        self._seen.add(key)
        return False


def _request_quality() -> str | None:
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )

    context = get_forward_context_or_none()
    forward_batch = getattr(context, "forward_batch", None)
    return getattr(getattr(forward_batch, "sampling_params", None), "quality", None)


def graph_runner(module, name: str, forward: Callable) -> RollingWindowGraphRunner:
    """The runner for ``name`` at this request's quality level.

    A graph bakes in the fast paths its quality level selected at capture, and
    the signature covers only tensors, so each level gets its own runner.
    """
    # Kept out of nn.Module registration so runners never show up in state_dict.
    runners = module.__dict__.setdefault("_vidu_s3_graph_runners", {})
    key = (name, _request_quality())
    runner = runners.get(key)
    if runner is None:
        runner = runners[key] = RollingWindowGraphRunner(forward, module.device)
    return runner


logger = init_logger(__name__)
_SWIGLU = BitExactFusionGate("Vidu S3 FP32 SwiGLU", per_signature=True)
_INT8_SWIGLU = BitExactFusionGate("Vidu S3 INT8 FC1 + SwiGLU", per_signature=True)
_SWIGLU_INT8 = BitExactFusionGate("Vidu S3 fused SwiGLU+INT8", per_signature=True)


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

        Only for INT8 weights, after loading.
        """
        from sglang.kernels.ops.gemm.vidu_s3_int8 import interleave_gate_up

        fc1 = self.linear_fc1
        width = fc1.weight.shape[0] // 2
        if self.fc1_interleaved or width % 64:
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
            # The fused SwiGLU+INT8 path runs the Triton GEMM; on H200 the
            # unfused FC2 reaches the faster TMA + WGMMA kernel instead.
            and not sm90_gemm_available(fc1_out.device)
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
        out_dtype = torch.float32 if self.tp_group is not None else x.dtype

        def fused() -> Tensor:
            quantized, scales = int8_swiglu_quantize(x, fc1.weight, fc1.weight_scale)
            out = int8_linear_quantized(
                quantized, scales, fc2.weight, fc2.weight_scale, out_dtype
            )
            return out.view(*x.shape[:-1], out.shape[-1])

        def reference() -> Tensor:
            packed = fc1(x)
            blocks = packed.unflatten(-1, (-1, 2, 64))
            gate = blocks[..., 0, :].flatten(-2)
            up = blocks[..., 1, :].flatten(-2)
            hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
            return fc2(hidden.to(out_dtype))

        if x.is_cuda and x.dtype == torch.bfloat16 and x.numel():
            out = _INT8_SWIGLU.run(
                fused,
                reference,
                sig=(x.device, fc1.weight.shape[0], out_dtype),
                logger=logger,
            )
        else:
            out = reference()
        # Reduce FP32 partials outside the gate so checks do not double all_reduce.
        if self.tp_group is None:
            return out
        return self.tp_group.all_reduce(out).to(x.dtype)

    def can_accept_prequantized(self) -> bool:
        return (
            isinstance(self.linear_fc1, Int8Linear)
            and self.linear_fc1.can_accept_prequantized()
            and (
                not self.fc1_interleaved
                or (
                    isinstance(self.linear_fc2, Int8Linear)
                    and self.linear_fc1.weight.dtype == torch.int8
                    and self.linear_fc1.scales_by_group
                    and self.linear_fc2.scales_by_group
                )
            )
        )

    def forward_quantized(
        self,
        quantized: Tensor,
        scales: Tensor,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tensor:
        if self.fc1_interleaved:
            from sglang.kernels.ops.gemm.vidu_s3_int8 import (
                int8_linear_quantized,
                int8_swiglu_quantize_prequantized,
            )

            fc1, fc2 = self.linear_fc1, self.linear_fc2
            out_dtype = torch.float32 if self.tp_group is not None else dtype
            q2, s2 = int8_swiglu_quantize_prequantized(
                quantized, scales, fc1.weight, fc1.weight_scale
            )
            out = int8_linear_quantized(
                q2, s2, fc2.weight, fc2.weight_scale, out_dtype
            ).view(*shape[:-1], fc2.weight.shape[0])
            if self.tp_group is None:
                return out
            return self.tp_group.all_reduce(out).to(dtype)

        fc1_out = self.linear_fc1.forward_quantized(
            quantized, scales, shape, out_dtype=dtype
        )
        if (
            isinstance(self.linear_fc2, Int8Linear)
            and fc1_out.is_cuda
            and torch.version.hip is None
            and fc1_out.dtype == dtype == torch.bfloat16
            and not fc1_out.requires_grad
            and not torch.compiler.is_compiling()
            and not sm90_gemm_available(fc1_out.device)
        ):
            out_dtype = torch.float32 if self.tp_group is not None else None

            def eager() -> Tensor:
                hidden = _swiglu(fc1_out, dtype)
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
            return self.tp_group.all_reduce(out).to(dtype)
        hidden = _swiglu(fc1_out, dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        if isinstance(self.linear_fc2, Int8Linear):
            hidden = hidden.float()
        return self.tp_group.all_reduce(self.linear_fc2(hidden)).to(dtype)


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


# Sequence and head collectives on a caller-owned process group.


def sequence_counts(total: int, group: dist.ProcessGroup | None) -> tuple[int, ...]:
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    if group is None:
        return value
    counts = sequence_counts(value.shape[0], group)
    rank = dist.get_rank(group)
    return value.narrow(0, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(
    value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None
) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=group)
        return gathered
    padded = value.new_zeros((width, *value.shape[1:]))
    padded[: value.shape[0]] = value
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    dist.all_gather_into_tensor(gathered, padded, group=group)
    return torch.cat(
        [
            gathered[rank * width : rank * width + count]
            for rank, count in enumerate(counts)
        ]
    )


def reduce_scatter_sequence(
    value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None
) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, value.contiguous(), group=group)
        return output
    padded = value.new_zeros((len(counts), width, *value.shape[1:]))
    start = 0
    for rank, count in enumerate(counts):
        padded[rank, :count] = value[start : start + count]
        start += count
    output = value.new_empty((width, *value.shape[1:]))
    dist.reduce_scatter_tensor(output, padded.flatten(0, 1).contiguous(), group=group)
    return output[: counts[dist.get_rank(group)]]


def sequence_to_heads(
    value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None
) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    send = value.reshape(local, size, heads, *tail).movedim(1, 0).contiguous()
    send = send.reshape(size * local, heads, *tail)
    output = value.new_empty((sum(counts), heads, *tail))
    dist.all_to_all_single(
        output,
        send,
        output_split_sizes=list(counts),
        input_split_sizes=[local] * size,
        group=group,
    )
    return output


def heads_to_sequence(
    value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None
) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    output = value.new_empty((size * local, *value.shape[1:]))
    dist.all_to_all_single(
        output,
        value.contiguous(),
        output_split_sizes=[local] * size,
        input_split_sizes=list(counts),
        group=group,
    )
    output = output.reshape(size, local, *value.shape[1:]).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


def gather_heads(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    """Gather head bands while retaining a replicated full token sequence."""
    if group is None:
        return value
    size = dist.get_world_size(group)
    if value.shape[0] == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    output = value.new_empty((size * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(output, value.contiguous(), group=group)
    output = output.reshape(size, *value.shape).movedim(0, 1)
    return output.flatten(1, 2).contiguous()
