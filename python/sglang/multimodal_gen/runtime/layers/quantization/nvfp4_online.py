# SPDX-License-Identifier: Apache-2.0
"""Online NVFP4 W4A4 for diffusion linears: ``--quantization nvfp4`` on a BF16 checkpoint.

Weights load in their checkpoint dtype and are quantized after loading to E2M1
with one E4M3 scale per 16 input elements and one FP32 scale per layer. Each
call quantizes its activation the same way. On SM100/SM103 this reuses SRT's
online NVFP4 linear: one FP32 activation scale per token, computed together
with the quantization in one FlashInfer kernel, and weights rounded with the
4-over-6 MSE search. Other Blackwell GPUs (SM12x), whose FP4 GEMMs take a
single activation scale, use one scale per call from the activation's absolute
maximum.

Linears outside the repeated transformer blocks (patch, text and timestep
embedders, the final projection), the AdaLN modulation projections inside them,
and the first and last block of each block list keep their checkpoint
precision; ``default_exclusion_reason`` and ``keeps_edge_block`` document why.
``--quantization-ignored-layers`` adds patterns on top of that rule.
"""

from __future__ import annotations

import logging
import re

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp4LinearMethod,
    _get_fp4_quantize_op,
    apply_nvfp4_gemm_prequantized,
)
from sglang.multimodal_gen.runtime.models.parameter import ModelWeightParameter
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.layers.quantization.modelopt_quant import FP4_GEMM_ALIGNMENT
from sglang.srt.layers.quantization.nvfp4_online import (
    NvFp4OnlineLinearMethod as _SrtNvFp4OnlineLinearMethod,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import copy_or_rebind_param

logger = logging.getLogger(__name__)

NVFP4_GROUP_SIZE = 16
_FP4_MAX = 6.0
_E4M3_MAX = 448.0

# Projections that turn the timestep embedding into per-block scale, shift and
# gate vectors. Every token of the block is modulated by their output, so their
# error is not averaged out the way a token-wise GEMM's is.
_MODULATION_NAME = re.compile(
    r"(^|\.)(norm1|norm1_context|norm|norm_out|img_mod|txt_mod|"
    r"adaLN_modulation|adaln_modulation|adaln_proj|modulation|mod)(\.|$)"
)
_BLOCK_INDEX = re.compile(r"(^|\.)\d+(\.|$)")


def _block_position(prefix: str) -> tuple[str, int] | None:
    """``("transformer_blocks", 7)`` for ``transformer_blocks.7.attn.to_q``."""
    parts = prefix.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            return ".".join(parts[:i]), int(part)
    return None


def default_exclusion_reason(prefix: str) -> str | None:
    """Return why ``prefix`` keeps its checkpoint precision, or None to quantize.

    A DiT spends almost all of its GEMM FLOPs inside the repeated blocks, whose
    module paths carry the block index. Everything else either runs on a
    handful of rows (timestep and pooled-text MLPs) or maps between latent and
    hidden space at the two ends of the network (patch embedding, final
    projection), where quantization error is not diluted by later layers.
    """
    if not _BLOCK_INDEX.search(prefix):
        return "outside blocks"
    if _MODULATION_NAME.search(prefix):
        return "modulation"
    return None


class NVFP4OnlineConfig(QuantizationConfig):
    """Quantize BF16/FP16 linears to NVFP4 W4A4 after loading."""

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        default_exclusions: bool = True,
        per_token: bool | None = None,
    ) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.default_exclusions = default_exclusions
        # Per-token activation scales need SM100/SM103 (CuTe-DSL FP4 GEMM).
        self.per_token = (
            current_platform.is_blackwell() if per_token is None else per_token
        )
        self.packed_modules_mapping: dict[str, list[str]] = {}
        # Read by ModelOptFp4LinearMethod.
        self.group_size = NVFP4_GROUP_SIZE
        self.dynamic_input_scale = True
        self.swap_weight_nibbles = False
        self.checkpoint_weight_scale_layout = "linear"
        self.selected: list[str] = []
        self.skipped: dict[str, list[str]] = {}
        self._processed = 0
        self._kept_after_selection = 0
        self._bf16_bytes = 0
        # Every linear prefix, to find each block list's first and last index
        # once the model is built.
        self._linear_prefixes: list[str] = []
        self._edge_blocks: dict[str, tuple[int, int]] | None = None

    @classmethod
    def get_name(cls) -> str:
        return "nvfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> NVFP4OnlineConfig:
        return cls(
            ignored_layers=cls.get_from_keys_or(config, ["ignored_layers"], None)
        )

    def _skip(self, prefix: str, reason: str) -> UnquantizedLinearMethod:
        self.skipped.setdefault(reason, []).append(prefix)
        return UnquantizedLinearMethod()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        self._linear_prefixes.append(prefix)
        if is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        ):
            return self._skip(prefix, "ignored")
        if self.default_exclusions:
            reason = default_exclusion_reason(prefix)
            if reason is not None:
                return self._skip(prefix, reason)
        if self.per_token:
            if (
                layer.input_size % FP4_GEMM_ALIGNMENT
                or layer.output_size % FP4_GEMM_ALIGNMENT
            ):
                return self._skip(
                    prefix, f"width not a multiple of {FP4_GEMM_ALIGNMENT}"
                )
            self.selected.append(prefix)
            return NVFP4PerTokenLinearMethod(self, prefix)
        if layer.input_size % NVFP4_GROUP_SIZE:
            return self._skip(prefix, f"input not a multiple of {NVFP4_GROUP_SIZE}")
        self.selected.append(prefix)
        return NVFP4OnlineLinearMethod(self, prefix)

    def supports_input_partition(
        self, prefix: str, input_size_per_partition: int
    ) -> bool:
        alignment = FP4_GEMM_ALIGNMENT if self.per_token else NVFP4_GROUP_SIZE
        return input_size_per_partition % alignment == 0

    def note_kept(self, prefix: str, reason: str) -> None:
        """A selected layer decided to stay in BF16 after model construction."""
        self._kept_after_selection += 1
        self.skipped.setdefault(reason, []).append(prefix)
        self._report_when_done()

    def keeps_edge_block(self, prefix: str) -> bool:
        """Whether ``prefix`` sits in the first or last block of its block list.

        Called after the model is built, when every block index is known. An
        error made in the first block passes through every later block, and the
        last block feeds the output projection directly.
        """
        if not self.default_exclusions:
            return False
        if self._edge_blocks is None:
            self._edge_blocks = {}
            for seen in self._linear_prefixes:
                position = _block_position(seen)
                if position is None:
                    continue
                path, index = position
                low, high = self._edge_blocks.get(path, (index, index))
                self._edge_blocks[path] = (min(low, index), max(high, index))
        position = _block_position(prefix)
        if position is None:
            return False
        path, index = position
        return index in self._edge_blocks[path]

    def note_quantized(self, bf16_bytes: int) -> None:
        self._processed += 1
        self._bf16_bytes += bf16_bytes
        self._report_when_done()

    def _report_when_done(self) -> None:
        if self._processed + self._kept_after_selection != len(self.selected):
            return
        logger.info(
            "nvfp4: quantized %d linear layers (%.2f GiB of BF16 weights -> "
            "%.2f GiB NVFP4); kept in BF16: %s",
            self._processed,
            self._bf16_bytes / 1024**3,
            self._bf16_bytes * (0.5 + 1 / NVFP4_GROUP_SIZE) / 2 / 1024**3,
            ", ".join(f"{len(v)} {k}" for k, v in self.skipped.items()) or "none",
        )
        for reason, prefixes in self.skipped.items():
            logger.debug("nvfp4: kept in BF16 (%s): %s", reason, prefixes)


def quantize_weight_nvfp4(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return packed E2M1 bytes, row-major E4M3 block scales and the FP32 scale."""
    fp4_quantize = _get_fp4_quantize_op()
    if fp4_quantize is None:
        raise RuntimeError("Online NVFP4 needs flashinfer's fp4_quantize")
    weight = weight.contiguous()
    amax = torch.linalg.vector_norm(weight, ord=float("inf")).float()
    weight_scale_2 = (amax / (_FP4_MAX * _E4M3_MAX)).clamp(min=1e-12).reshape(1)
    packed, block_scales = fp4_quantize(
        weight, 1.0 / weight_scale_2, is_sf_swizzled_layout=False
    )
    block_scales = block_scales.view(torch.float8_e4m3fn).reshape(
        weight.shape[0], weight.shape[1] // NVFP4_GROUP_SIZE
    )
    return packed, block_scales, weight_scale_2


def _online_gemm_backend() -> str:
    """FlashInfer FP4 GEMM backend for online NVFP4 layers.

    On B200 at DiT shapes, ``cutlass`` measured 1.3-2.3x faster than the
    ``trtllm`` default that pre-quantized ModelOpt layers use; SM12x only has
    ``auto``. An explicit SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND wins.
    """
    from sglang.multimodal_gen import envs

    if envs.SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND is not None:
        return current_platform.get_modelopt_flashinfer_fp4_backend()
    return "auto" if current_platform.is_sm120() else "cutlass"


def _activation_scale(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Per-call FP32 tensor scale ``amax(|x|) / (6 * 448)``, one read of ``x``."""
    from sglang.kernels.ops.quantization.per_tensor_quant_fp8 import (
        per_tensor_absmax_fp8,
    )

    scale = torch.zeros(1, dtype=torch.float32, device=x.device)
    per_tensor_absmax_fp8(x, scale)  # amax / 448
    if getattr(layer, "input_is_parallel", False) and getattr(layer, "tp_size", 1) > 1:
        scale = layer.tp_group.all_reduce(scale, op=torch.distributed.ReduceOp.MAX)
    return scale.div_(_FP4_MAX).clamp_(min=1e-12)


class NVFP4OnlineLinearMethod(ModelOptFp4LinearMethod):
    """Hold BF16 weights through loading, then hand NVFP4 ones to the GEMM path."""

    def __init__(self, quant_config: NVFP4OnlineConfig, prefix: str = "") -> None:
        super().__init__(quant_config)
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        _create_bf16_weight(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            extra_weight_attrs.get("weight_loader"),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.quant_config.keeps_edge_block(self.prefix):
            layer.nvfp4_online_quantized = False
            self.quant_config.note_kept(self.prefix, "first or last block")
            return
        layer.nvfp4_online_quantized = True
        weight = layer.weight.data
        bf16_bytes = weight.numel() * 2
        packed, block_scales, weight_scale_2 = quantize_weight_nvfp4(weight)
        del weight
        copy_or_rebind_param(layer, "weight", packed)
        layer.weight_scale_2 = Parameter(weight_scale_2, requires_grad=False)
        layer.fp4_gemm_backend = _online_gemm_backend()
        # The activation scale is computed per call; alpha and input_scale_inv
        # are placeholders the dynamic branch of apply() replaces.
        layer.input_scale = Parameter(
            torch.ones(1, dtype=torch.float32, device=packed.device),
            requires_grad=False,
        )
        self._process_global_scales(layer)
        self._process_backend_weights(layer, block_scales)
        self.quant_config.note_quantized(bf16_bytes)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not layer.nvfp4_online_quantized:
            return F.linear(x, layer.weight, bias)
        output_shape = [*x.shape[:-1], layer.output_size_per_partition]
        x = x.reshape(-1, x.shape[-1])
        input_scale = _activation_scale(layer, x)
        x_fp4, x_scale = _get_fp4_quantize_op()(
            x, input_scale, is_global_scale_inversed=True
        )
        out = apply_nvfp4_gemm_prequantized(
            layer,
            x_fp4,
            x_scale,
            x.dtype,
            bias,
            alpha=input_scale * layer.weight_scale_2,
        )
        return out.view(*output_shape)


def _create_bf16_weight(
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    params_dtype: torch.dtype,
    weight_loader,
) -> None:
    output_size_per_partition = sum(output_partition_sizes)
    layer.logical_widths = output_partition_sizes
    layer.input_size_per_partition = input_size_per_partition
    layer.output_size_per_partition = output_size_per_partition
    layer.params_dtype = params_dtype
    weight = ModelWeightParameter(
        data=torch.empty(
            output_size_per_partition, input_size_per_partition, dtype=params_dtype
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )
    layer.register_parameter("weight", weight)


class NVFP4PerTokenLinearMethod(_SrtNvFp4OnlineLinearMethod):
    """SRT's online NVFP4 linear with diffusion weight parameters (SM100/SM103)."""

    def __init__(self, quant_config: NVFP4OnlineConfig, prefix: str = "") -> None:
        # Not super().__init__(): it checks the FP4 backend an SRT scheduler
        # resolves at startup, which a diffusion worker leaves at "auto". With
        # per-token alpha, FlashInfer's "auto" only admits the CuTe-DSL GEMM.
        self.quant_config = quant_config
        self.prefix = prefix
        self.fallback = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.nvfp4_online_quantized = (
            input_size_per_partition % FP4_GEMM_ALIGNMENT == 0
            and sum(output_partition_sizes) % FP4_GEMM_ALIGNMENT == 0
        )
        if not layer.nvfp4_online_quantized:
            # A TP shard can be narrower than the aligned full width.
            self.quant_config.note_kept(self.prefix, "narrow TP shard")
            self.fallback.create_weights(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
            return
        _create_bf16_weight(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            extra_weight_attrs.get("weight_loader"),
        )
        layer._orig_weight_shape = tuple(layer.weight.shape)
        layer._orig_weight_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.nvfp4_online_quantized and self.quant_config.keeps_edge_block(
            self.prefix
        ):
            layer.nvfp4_online_quantized = False
            self.quant_config.note_kept(self.prefix, "first or last block")
        bf16_bytes = layer.weight.numel() * 2
        super().process_weights_after_loading(layer)
        if layer.nvfp4_online_quantized:
            self.quant_config.note_quantized(bf16_bytes)


_CACHED_PER_TOKEN_OPS = None
_SHARED_LINEAR_TYPES = (ColumnParallelLinear, ReplicatedLinear)


def _get_per_token_fp4_ops():
    global _CACHED_PER_TOKEN_OPS
    if _CACHED_PER_TOKEN_OPS is None:
        from flashinfer import SfLayout, nvfp4_quantize

        from sglang.srt.layers.quantization.modelopt_quant import fp4_gemm

        _CACHED_PER_TOKEN_OPS = (nvfp4_quantize, SfLayout.layout_128x4, fp4_gemm)
    return _CACHED_PER_TOKEN_OPS


def _get_pair_weight_scale_2(
    layer_a: torch.nn.Module,
    layer_b: torch.nn.Module,
) -> torch.Tensor:
    w2_a = layer_a.weight_scale_2
    w2_b = layer_b.weight_scale_2
    cached = getattr(layer_a, "_nvfp4_pair_w2_cache", None)
    if (
        cached is not None
        and cached[0] is w2_a
        and cached[1] is w2_b
        and cached[2] == w2_a._version
        and cached[3] == w2_b._version
        and cached[4].device == w2_a.device
    ):
        return cached[4]
    pair = torch.stack((w2_a.reshape(()), w2_b.reshape(()))).unsqueeze(1)
    layer_a._nvfp4_pair_w2_cache = (w2_a, w2_b, w2_a._version, w2_b._version, pair)
    return pair


def try_apply_shared_nvfp4_pair(
    layer_a: torch.nn.Module,
    layer_b: torch.nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Share online NVFP4 activation quantization across two sibling projections.

    Both layers receive the exact same quantized activation tensor and block
    scales while preserving each layer's own weight scale, bias, and GEMM.
    Returns ``None`` when either layer is unquantized, wrapped by an adapter
    or hook, or has an incompatible quantization layout.
    """
    if (
        type(layer_a) not in _SHARED_LINEAR_TYPES
        or type(layer_b) not in _SHARED_LINEAR_TYPES
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    method_a = layer_a.quant_method
    method_b = layer_b.quant_method
    if (
        type(method_a) is not type(method_b)
        or not getattr(layer_a, "nvfp4_online_quantized", False)
        or not getattr(layer_b, "nvfp4_online_quantized", False)
        or getattr(layer_a, "gather_output", False)
        or getattr(layer_b, "gather_output", False)
        or getattr(layer_a, "skip_bias_add", False)
        or getattr(layer_b, "skip_bias_add", False)
        or layer_a._forward_pre_hooks
        or layer_b._forward_pre_hooks
        or layer_a._forward_hooks
        or layer_b._forward_hooks
        or layer_a.weight.device != x.device
        or layer_b.weight.device != x.device
    ):
        return None

    if isinstance(method_a, NVFP4PerTokenLinearMethod):
        if (
            layer_a.weight.dtype != torch.uint8
            or layer_b.weight.dtype != torch.uint8
            or not hasattr(layer_a, "input_global_scale_inv")
            or not hasattr(layer_b, "input_global_scale_inv")
            or layer_a.input_global_scale_inv.device != x.device
            or layer_b.input_global_scale_inv.device != x.device
        ):
            return None
        nvfp4_quantize, sf_layout, fp4_gemm = _get_per_token_fp4_ops()
        x_2d = x.reshape(-1, x.shape[-1])
        x_fp4, x_scale, act_scale = nvfp4_quantize(
            x_2d,
            layer_a.input_global_scale_inv,
            sfLayout=sf_layout,
            per_token_activation=True,
            backend="cute-dsl",
            out_scale=None,
            # FlashInfer < 0.7.6 (flashinfer#7288): scalar-alpha PDL race on bs=1 CUDA graph.
            enable_pdl=False if x_2d.shape[0] == 1 else None,
        )
        alphas = act_scale.unsqueeze(0) * _get_pair_weight_scale_2(layer_a, layer_b)
        out_a = fp4_gemm(
            x_fp4,
            layer_a.weight.T,
            x_scale,
            layer_a.weight_scale.T,
            alphas[0],
            x.dtype,
            layer_a.weight.shape[0],
        )
        if layer_a.bias is not None:
            out_a = out_a + layer_a.bias
        out_b = fp4_gemm(
            x_fp4,
            layer_b.weight.T,
            x_scale,
            layer_b.weight_scale.T,
            alphas[1],
            x.dtype,
            layer_b.weight.shape[0],
        )
        if layer_b.bias is not None:
            out_b = out_b + layer_b.bias
        return (
            out_a.view(*x.shape[:-1], layer_a.weight.shape[0]),
            out_b.view(*x.shape[:-1], layer_b.weight.shape[0]),
        )

    if isinstance(method_a, NVFP4OnlineLinearMethod):
        if (
            getattr(layer_a, "input_is_parallel", False)
            != getattr(layer_b, "input_is_parallel", False)
            or getattr(layer_a, "tp_size", 1) != getattr(layer_b, "tp_size", 1)
            or getattr(layer_a, "fp4_gemm_backend", None)
            != getattr(layer_b, "fp4_gemm_backend", None)
        ):
            return None
        x_2d = x.reshape(-1, x.shape[-1])
        input_scale = _activation_scale(layer_a, x_2d)
        x_fp4, x_scale = _get_fp4_quantize_op()(
            x_2d, input_scale, is_global_scale_inversed=True
        )
        alphas = input_scale * _get_pair_weight_scale_2(layer_a, layer_b)
        out_a = apply_nvfp4_gemm_prequantized(
            layer_a,
            x_fp4,
            x_scale,
            x.dtype,
            layer_a.bias,
            alpha=alphas[0],
        ).view(*x.shape[:-1], layer_a.output_size_per_partition)
        out_b = apply_nvfp4_gemm_prequantized(
            layer_b,
            x_fp4,
            x_scale,
            x.dtype,
            layer_b.bias,
            alpha=alphas[1],
        ).view(*x.shape[:-1], layer_b.output_size_per_partition)
        return out_a, out_b

    return None


__all__ = [
    "NVFP4OnlineConfig",
    "NVFP4OnlineLinearMethod",
    "NVFP4PerTokenLinearMethod",
    "default_exclusion_reason",
    "quantize_weight_nvfp4",
    "try_apply_shared_nvfp4_pair",
]
