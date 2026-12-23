# SPDX-License-Identifier: Apache-2.0
"""``fractional_q4``: asymmetric uint4 weights with an fp16 scale and an fp16
fractional zero point per group, as shipped by Muse Glimmer 1.5 INT4.

Per group of ``group_size`` input columns, ``w = (q + offset) * scale`` with
``q`` in ``[0, 15]``. ``offset`` is not an integer, so integer-zero-point
int4 kernels are fed ``zero = round(-offset)`` and the remainder
``(offset + zero) * scale`` is applied as a rank-``K / group_size`` correction
on the per-group activation sums (see ``FractionalQ4Weight``).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.layers.parameter import GroupQuantScaleParameter, PackedvLLMParameter
from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.utils import cpu_has_amx_support, is_cpu, is_xpu

# Two uint4 codes per byte: low nibble holds the even input column.
_CODES_PER_BYTE = 2
_MAX_CODE = 15


def unpack_uint4(weight_packed: torch.Tensor) -> torch.Tensor:
    """``[N, K // 2]`` uint8 -> ``[N, K]`` uint8 codes in ``[0, 15]``."""
    low = weight_packed & 0x0F
    high = weight_packed >> 4
    return torch.stack([low, high], dim=-1).flatten(-2)


def dequantize_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact ``(q + offset) * scale`` in fp32, rounded once to ``dtype``."""
    codes = unpack_uint4(weight_packed).float()
    n, k = codes.shape[-2:]
    codes = codes.view(*codes.shape[:-1], k // group_size, group_size)
    weight = (codes + weight_offset.float()[..., None]) * weight_scale.float()[
        ..., None
    ]
    return weight.view(*weight.shape[:-2], k).to(dtype)


class FractionalQ4Weight(msgspec.Struct, frozen=True):
    """Integer-zero-point form of a fractional_q4 weight.

    ``w = scale * (q - zero) + residual_scale`` per group, where ``zero`` is an
    integer and ``|residual_scale| <= scale / 2`` whenever ``-offset`` lies in
    ``[0, 15]``.
    """

    codes: torch.Tensor  # [N, K] uint8 in [0, 15]
    scale: torch.Tensor  # [N, K // group_size] fp32
    zero: torch.Tensor  # [N, K // group_size] int8 in [0, 15]
    residual_scale: torch.Tensor  # [N, K // group_size] fp32

    @classmethod
    def from_packed(
        cls,
        weight_packed: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_offset: torch.Tensor,
    ) -> FractionalQ4Weight:
        scale = weight_scale.float()
        offset = weight_offset.float()
        zero = torch.round(-offset).clamp_(0, _MAX_CODE)
        return cls(
            codes=unpack_uint4(weight_packed),
            scale=scale,
            zero=zero.to(torch.int8),
            residual_scale=(offset + zero) * scale,
        )


def _create_linear_kernel(group_size: int):
    if is_cpu() and cpu_has_amx_support():
        from sglang.srt.hardware_backend.cpu.quantization.fractional_q4_kernels import (
            FractionalQ4IntelAMXLinearKernel,
        )

        return FractionalQ4IntelAMXLinearKernel(group_size)
    if is_xpu():
        from sglang.srt.hardware_backend.xpu.quantization.fractional_q4_kernels import (
            FractionalQ4XPULinearKernel,
        )

        return FractionalQ4XPULinearKernel(group_size)
    raise NotImplementedError(
        "fractional_q4 has kernels for Intel Xeon with AMX and Intel XPU only."
    )


class FractionalQ4Config(QuantizationConfig):
    """Muse Glimmer ``fractional_q4`` checkpoints (language model only).

    The checkpoint's vision encoder uses separate PTQ formats; the model builds
    it unquantized and folds those tensors with ``dequantize_ptq_vision_weights``.
    """

    def __init__(self, group_size: int) -> None:
        super().__init__()
        self.group_size = group_size

    def __repr__(self) -> str:
        return f"FractionalQ4Config(group_size={self.group_size})"

    @classmethod
    def get_name(cls) -> str:
        return "fractional_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16] if is_xpu() else [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        # The int4 GEMMs live in torch / sgl-kernel; no CUDA SM floor applies.
        return 0

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> FractionalQ4Config:
        bits = cls.get_from_keys(config, ["bits"])
        packing = cls.get_from_keys_or(config, ["format"], "packed")
        if bits != 4 or packing != "packed":
            raise ValueError(
                f"fractional_q4 supports packed 4-bit weights only, got "
                f"bits={bits}, format={packing!r}."
            )
        return cls(group_size=cls.get_from_keys(config, ["group_size"]))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        if isinstance(layer, ParallelLMHead):
            return FractionalQ4LinearMethod(self)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod(self)
        if isinstance(layer, LinearBase):
            # DFlash2 candidate_selector.hidden_projection ships dense in BF16.
            if "candidate_selector" in prefix.split("."):
                return UnquantizedLinearMethod()
            return FractionalQ4LinearMethod(self)
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class FractionalQ4LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: FractionalQ4Config):
        self.quant_config = quant_config
        self.kernel = _create_linear_kernel(quant_config.group_size)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        group_size = self.quant_config.group_size
        if input_size_per_partition % group_size != 0:
            raise ValueError(
                f"fractional_q4 needs the per-partition input size "
                f"({input_size_per_partition}) to be a multiple of group_size "
                f"({group_size}); lower the tensor parallel size."
            )
        weight_loader = extra_weight_attrs["weight_loader"]
        output_size_per_partition = sum(output_partition_sizes)
        num_groups = input_size_per_partition // group_size

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // _CODES_PER_BYTE,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=_CODES_PER_BYTE,
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition, num_groups, dtype=torch.float16
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        weight_offset = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition, num_groups, dtype=torch.float16
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)
        layer.fractional_q4_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.kernel.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out_shape = x.shape[:-1]
        out = self.kernel.apply(layer, x.reshape(-1, x.shape[-1]), bias)
        return out.view(*out_shape, out.shape[-1])


class FractionalQ4EmbeddingMethod(FractionalQ4LinearMethod):
    """Gathers packed rows and dequantizes only the looked-up tokens."""

    def __init__(self, quant_config: FractionalQ4Config):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("fractional_q4 embeddings are lookup-only.")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        flat = input_.reshape(-1)
        rows = dequantize_fractional_q4(
            layer.weight_packed[flat],
            layer.weight_scale[flat],
            layer.weight_offset[flat],
            self.quant_config.group_size,
            layer.fractional_q4_dtype,
        )
        return rows.view(*input_.shape, rows.shape[-1])


# ===== Vision encoder PTQ formats (dequantized at load time) =====

_PACKED = "weight_packed"
_SCALE = "weight_scale"
_MIN = "weight_min"
_WEIGHT = "weight"


def _dequantize_int4_affine(
    weight_packed: torch.Tensor, scale: torch.Tensor, minimum: torch.Tensor
) -> torch.Tensor:
    # GGUF Q4_1 semantics: w = q * scale + min.
    codes = unpack_uint4(weight_packed).float()
    n, k = codes.shape
    groups = scale.shape[-1]
    weight = (
        codes.view(n, groups, k // groups) * scale.float()[..., None]
        + minimum.float()[..., None]
    )
    return weight.view(n, k)


def _dequantize_int8_symmetric(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    # GGUF Q8_0 semantics: w = q * scale.
    n, k = weight.shape
    groups = scale.shape[-1]
    return (
        weight.float().view(n, groups, k // groups) * scale.float()[..., None]
    ).view(n, k)


def _try_fold_ptq_weight(
    parts: Dict[str, torch.Tensor], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    if _PACKED in parts:
        if _SCALE in parts and _MIN in parts:
            return _dequantize_int4_affine(
                parts[_PACKED], parts[_SCALE], parts[_MIN]
            ).to(dtype)
        return None
    if _WEIGHT in parts and _SCALE in parts:
        return _dequantize_int8_symmetric(parts[_WEIGHT], parts[_SCALE]).to(dtype)
    return None


def dequantize_ptq_vision_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    is_vision_weight,
    dtype: torch.dtype,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Fold int4-affine (``weight_packed/scale/min``) and int8-symmetric
    (int8 ``weight`` + ``weight_scale``) vision tensors into ``<module>.weight``.

    Other tensors pass through untouched; a module whose parts never complete
    raises at the end of the stream.
    """
    pending: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        module, _, leaf = name.rpartition(".")
        is_quant_leaf = leaf in (_PACKED, _SCALE, _MIN) or (
            leaf == _WEIGHT and tensor.dtype == torch.int8
        )
        if not (is_quant_leaf and is_vision_weight(name)):
            yield name, tensor
            continue
        parts = pending.setdefault(module, {})
        parts[leaf] = tensor
        folded = _try_fold_ptq_weight(parts, dtype)
        if folded is not None:
            del pending[module]
            yield f"{module}.{_WEIGHT}", folded
    if pending:
        raise ValueError(
            "Incomplete quantized vision weights for modules: "
            f"{sorted(pending)[:4]} (parts: "
            f"{[sorted(p) for p in list(pending.values())[:4]]})."
        )
