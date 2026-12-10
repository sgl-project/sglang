# SPDX-License-Identifier: Apache-2.0
"""Config for convrot_fp8: online ConvRot FP8 e4m3 W8A8 on SGLang's JIT ops.

The ConvRot quantization (arXiv:2512.03673) with FP8 e4m3 codes in place of
INT8: group-wise regular Hadamard rotation, dynamic per-row fp32 activation
scales (``amax / 448``) and per-output-channel fp32 weight scales, no
calibration data, weights quantized at load from a stock BF16/FP16
checkpoint. One kernel backend (``sglang.kernels.ops.gemm.convrot_fp8``), CC
10.0 and 10.3: Blackwell Ultra has no tcgen05 INT8 instruction, so this is the
W8A8 method for it. Group size 64, 128, 256 or 512; input width a multiple of
the group size; output width a multiple of 16. A layer outside those bounds
stays BF16. There is no serialized checkpoint format.
"""

from __future__ import annotations

from typing import Any

import torch

from sglang.kernels.ops.gemm.convrot_fp8 import GROUP_SIZES as JIT_GROUP_SIZES
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.quantization.utils import is_layer_skipped

logger = init_logger(__name__)

# The CUTLASS epilogue stores 16 e4m3 / BF16 elements per access;
# stricter than convrot_int8's multiple of 8.
OUTPUT_WIDTH_MULTIPLE = 16


class ConvRotFp8Config(QuantizationConfig):
    """Dispatch online ConvRot FP8 layers to the JIT linear method."""

    # Read by the transformer loader: each layer quantizes through its own CUDA
    # round trip, so an offloaded DiT loads on the host; FSDP has not run with it.
    supports_fsdp = False
    supports_quantized_cpu_load = True

    def __init__(
        self,
        group_size: int = 256,
        ignored_layers: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
        layer_markers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        if group_size not in JIT_GROUP_SIZES:
            raise ValueError(
                f"convrot_fp8 group_size must be one of {JIT_GROUP_SIZES}, "
                f"got {group_size}"
            )
        if layer_markers is not None:
            raise ValueError(
                "convrot_fp8 has no serialized checkpoint format; it quantizes a "
                "BF16/FP16 checkpoint at load (layer_markers must be None)"
            )
        self.group_size = group_size
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}
        # Logged at the end of loading (note_quantized): a silent fallback to
        # BF16 looks exactly like a slow kernel.
        self.selected: list[str] = []
        self.skipped: list[str] = []
        self._processed = 0
        self._quantized_bytes = 0

    @classmethod
    def get_name(cls) -> str:
        return "convrot_fp8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ConvRotFp8Config:
        return cls(
            group_size=cls.get_from_keys_or(config, ["group_size"], 256),
            ignored_layers=cls.get_from_keys_or(config, ["ignored_layers"], None),
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        # A column-parallel layer shards its output; every rank sees the same
        # per-shard width, so the decision below is rank-consistent.
        out_size = (
            layer.output_size_per_partition
            if isinstance(layer, ColumnParallelLinear)
            else layer.output_size
        )
        if is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        ):
            self.skipped.append(prefix)
            return UnquantizedLinearMethod()
        # The rotation partitions the input dim into fixed-size groups, so a
        # layer whose input does not divide evenly simply stays in BF16 rather
        # than failing the whole model.
        if layer.input_size % self.group_size:
            self.skipped.append(f"{prefix}(in={layer.input_size})")
            return UnquantizedLinearMethod()
        if out_size % OUTPUT_WIDTH_MULTIPLE:
            self.skipped.append(f"{prefix}(out={out_size})")
            return UnquantizedLinearMethod()
        self.selected.append(prefix)
        from sglang.multimodal_gen.runtime.layers.quantization.convrot_fp8_jit import (
            ConvRotFp8JitLinearMethod,
        )

        return ConvRotFp8JitLinearMethod(self, group_size=self.group_size)

    def note_quantized(self, saved_bytes: int) -> None:
        self._processed += 1
        self._quantized_bytes += saved_bytes
        if self._processed == len(self.selected):
            logger.info(
                "convrot_fp8: quantized %d linear layers (%.2f GiB of BF16 weights "
                "-> %.2f GiB FP8 e4m3; group %d; jit %d), left %d in BF16",
                self._processed,
                self._quantized_bytes / 1024**3,
                self._quantized_bytes / 2 / 1024**3,
                self.group_size,
                len(self.selected),
                len(self.skipped),
            )
            logger.debug("convrot_fp8: layers left in BF16: %s", self.skipped)

    def supports_input_partition(
        self, prefix: str, input_size_per_partition: int
    ) -> bool:
        return input_size_per_partition % self.group_size == 0
