# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/modelopt.py
from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import regex as re
import torch
from torch.nn.parameter import Parameter

from sglang.kernels.ops.embeddings.nvfp4_embedding import nvfp4_embedding_lookup
from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    FlashinferA2ADispatchType,
    RoutingMethodType,
    get_flashinfer_a2a_dispatch_type,
    is_moe_runner_backend_explicit,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.offloader import NoopOffloader, get_offloader
from sglang.srt.layers.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp4_utils import (
    fp4_quantize,
    get_fp4_gemm_runner_backend,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    apply_fp8_linear_bmm_flashinfer,
    apply_fp8_linear_deterministic,
    can_auto_enable_marlin_fp8,
    cutlass_fp8_supported,
    flashinfer_per_tensor_fp8_supported,
)
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    check_gated_w13_scale_collapse_for_marlin,
    prepare_moe_nvfp4_layer_for_marlin,
    prepare_nvfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    prepare_fp8_layer_for_marlin,
)
from sglang.srt.layers.quantization.row_fp8_weights import is_row_fp8_checkpoint
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import (
    convert_to_channelwise,
    is_layer_skipped,
    per_tensor_dequantize,
    requantize_with_max_scale,
    swizzle_blockscale,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils import alias_or_bind_derived_param, copy_or_rebind_param
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_platform,
    get_spec,
    process_model_config,
)
from sglang.srt.utils.common import round_up
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import get_cuda_version, get_device_capability, is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.model_loader.auto_loader import WeightsMapper


def _make_per_tensor_scale_parameter(
    shape,
    weight_loader,
    *,
    fill_value: Optional[float] = None,
    needs_scalar_to_array: bool = False,
) -> PerTensorScaleParameter:
    data = (
        torch.empty(shape, dtype=torch.float32)
        if fill_value is None
        else torch.full(shape, fill_value, dtype=torch.float32)
    )
    scale = PerTensorScaleParameter(data=data, weight_loader=weight_loader)
    if needs_scalar_to_array:
        set_weight_attrs(scale, {"needs_scalar_to_array": True})
    return scale


try:
    from flashinfer import mm_fp4 as flashinfer_fp4_gemm
    from flashinfer import reorder_rows_for_gated_act_gemm, shuffle_matrix_sf_a

    enable_flashinfer_fp4_gemm = True
except ImportError:
    enable_flashinfer_fp4_gemm = False
    reorder_rows_for_gated_act_gemm = None
    shuffle_matrix_sf_a = None

# Initialize logger for the module
logger = logging.getLogger(__name__)
_is_cuda = is_cuda()


def _sglang_fp4_gemm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_sf: Optional[torch.Tensor],
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    out_features: int,
    quant_mode: str = "w4a4",
) -> torch.Tensor:
    M = input.shape[-2]
    N = int(out_features)
    return input.new_empty((M, N), dtype=out_dtype)


@register_custom_op(fake_impl=_sglang_fp4_gemm_fake)
def fp4_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_sf: Optional[torch.Tensor],
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    out_features: int,
    quant_mode: str = "w4a4",
) -> torch.Tensor:
    from sglang.kernels.ops.gemm import try_qwen3x_nvfp4_gemm

    kda_output = try_qwen3x_nvfp4_gemm(
        input,
        weight,
        input_sf,
        weight_sf,
        alpha,
        out_dtype,
        out_features,
    )
    if kda_output is not None:
        return kda_output

    if not enable_flashinfer_fp4_gemm:
        raise RuntimeError(
            "NVFP4 GEMM requires flashinfer's mm_fp4; please install flashinfer."
        )
    fp4_backend = get_fp4_gemm_runner_backend()
    # Use the remapping logic to convert SGLang backend names to FlashInfer API names
    backend = fp4_backend.get_flashinfer_backend()
    if quant_mode == "w4a4":
        return flashinfer_fp4_gemm(
            input, weight, input_sf, weight_sf, alpha, out_dtype, backend=backend
        )
    elif quant_mode == "w4a16":
        from flashinfer import mm_bf16_fp4

        return mm_bf16_fp4(
            input,
            weight,
            weight_sf,
            alpha,
            backend=backend,
            out_dtype=out_dtype,
        )
    else:
        raise ValueError(f"Unsupported FlashInfer FP4 GEMM quant mode: {quant_mode}")


# FP4 GEMM alignment constant - CUTLASS/FlashInfer kernels require dimensions divisible by 32
FP4_GEMM_ALIGNMENT = 32


def round_up_to_multiple(x: int, m: int) -> int:
    """Round up x to the nearest multiple of m."""
    return (x + m - 1) // m * m


def pad_nvfp4_weight(
    weight: torch.Tensor,
    n_alignment: int = FP4_GEMM_ALIGNMENT,
    k_alignment: int = FP4_GEMM_ALIGNMENT,
) -> tuple[torch.Tensor, int]:
    """
    Pad packed NVFP4 weights to satisfy alignment constraints for FP4 GEMM kernels.

    Different backends have different alignment requirements:
    - CUTLASS/cuDNN: N % 32 == 0, K % 32 == 0
    - TRTLLM: N % 128 == 0 (for shuffle_matrix_sf_a), K padding handled separately

    Args:
        weight: Packed FP4 weight tensor of shape [N, K//2] (2 FP4 values per byte)
        n_alignment: Required alignment for N dimension (default 32, use 128 for TRTLLM)
        k_alignment: Required alignment for K dimension (default 32, use 0 to skip)

    Returns:
        Tuple of (padded_weight, weights_padding_cols) where weights_padding_cols
        is the number of columns added for K-dimension padding (in bytes).
    """
    weight_current_rows = weight.shape[0]  # N dimension
    weight_current_col_bytes = weight.shape[1]  # K//2 (packed)

    # Calculate padding for N dimension (rows)
    pad_rows = 0
    if n_alignment > 0 and weight_current_rows % n_alignment != 0:
        total_rows = round_up_to_multiple(weight_current_rows, n_alignment)
        pad_rows = total_rows - weight_current_rows

    # Calculate padding for K dimension (columns)
    # 2 FP4 items are packed per byte in the input dimension
    weight_current_col_elements = weight_current_col_bytes * 2
    pad_cols_bytes = 0
    if k_alignment > 0 and weight_current_col_elements % k_alignment != 0:
        total_cols = round_up_to_multiple(weight_current_col_elements, k_alignment)
        pad_cols = total_cols - weight_current_col_elements
        # pad_cols is in elements, but padding is in bytes (2 elements per byte)
        pad_cols_bytes = pad_cols // 2

    # Apply padding in a single operation if needed
    # For 2D tensor, pad argument is (pad_left, pad_right, pad_top, pad_bottom)
    if pad_rows > 0 or pad_cols_bytes > 0:
        weight = torch.nn.functional.pad(
            weight, (0, pad_cols_bytes, 0, pad_rows)
        ).contiguous()

    return weight, pad_cols_bytes


def pad_nvfp4_activation_for_cutlass(
    x_fp4: torch.Tensor,
    weights_padding_cols: int,
) -> torch.Tensor:
    """
    Pad packed FP4 activations to match the K-dimension padding applied to weights.

    Args:
        x_fp4: Packed FP4 activation tensor
        weights_padding_cols: Number of padding columns (in bytes) from weight padding

    Returns:
        Padded activation tensor
    """
    if weights_padding_cols > 0:
        return torch.nn.functional.pad(x_fp4, (0, weights_padding_cols)).contiguous()
    return x_fp4


def slice_nvfp4_output(
    out: torch.Tensor,
    output_size: int,
) -> torch.Tensor:
    """
    Slice the output tensor to remove padding in N dimension if weight was padded.

    Args:
        out: Output tensor from FP4 GEMM
        output_size: Original output size before padding

    Returns:
        Sliced output tensor with padding removed
    """
    if out.shape[-1] != output_size:
        return out[..., :output_size].contiguous()
    return out


# TODO make it true by default when the DeepEP PR is merged
MOE_NVFP4_DISPATCH = envs.SGLANG_MOE_NVFP4_DISPATCH.get()


def _use_nvfp4_dispatch() -> bool:
    if not get_moe_a2a_backend().is_flashinfer():
        return MOE_NVFP4_DISPATCH
    return get_flashinfer_a2a_dispatch_type() == FlashinferA2ADispatchType.NVFP4


_SUPPORTED_ACT_STRS = ("silu", "relu2", "gelu")


@lru_cache(maxsize=8192)
def _compile_exclusion_pattern(pattern: str) -> re.Pattern[str]:
    # Large checkpoints exceed regex's 500-entry cache. Keep compiled patterns
    # across layer checks without changing the regex module's global cache.
    # Convert glob-style wildcard to regex (e.g., "mtp*" -> "mtp.*").
    return re.compile(pattern.replace(".", r"\.").replace("*", r".*"))


def _excludes_shared_expert_body(exclude_modules: List[str]) -> bool:
    # A BF16 shared-expert body cannot share the packed FusedMoE buffers; the
    # shared_expert_gate (kept BF16 by e.g. Qwen3-Next NVFP4) is a separate linear.
    return any(
        "shared_expert" in name and "shared_expert_gate" not in name
        for name in exclude_modules
    )


def _routed_expert_quant_algos(quantized_layers: Dict[str, Any]) -> set[str]:
    return {
        str(info["quant_algo"]).upper()
        for name, info in quantized_layers.items()
        if ".experts" in name
        and "shared_expert" not in name
        and isinstance(info, dict)
        and info.get("quant_algo")
    }


_BARE_LAYER_EXPERTS = re.compile(r"(?:^|\.)layers\.\d+\.experts\b")


def _has_bare_layer_expert_names(quantized_layers: Dict[str, Any]) -> bool:
    # Mistral Large 4's checkpoint names (layers.N.experts, no .mlp. module);
    # the per-layer walk in can_fuse_shared_expert cannot parse them.
    return not any(".mlp." in name for name in quantized_layers) and any(
        _BARE_LAYER_EXPERTS.search(name) for name in quantized_layers
    )


def _shared_expert_algos_match_routed(quantized_layers: Dict[str, Any]) -> bool:
    shared_algos = {
        str(info["quant_algo"]).upper()
        for name, info in quantized_layers.items()
        if "shared_expert" in name and "shared_expert_gate" not in name
    }
    routed_algos = _routed_expert_quant_algos(quantized_layers)
    return not (shared_algos and routed_algos and shared_algos != routed_algos)


class ModelOptQuantConfig(QuantizationConfig):
    def __init__(
        self,
        kv_cache_quant_algo: Optional[str],
        exclude_modules: Optional[List[str]],
        packed_modules_mapping: Optional[Dict[str, List[str]]],
    ):
        super().__init__()
        # Default only when absent: a model may pass an empty dict it fills with
        # fused shard names during construction (e.g. Dots3's
        # `packed_modules_mapping = {}` plus `fused_qkv_a_g_proj_with_mqa`), and
        # `or {}` would swap that reference for a fresh dict the model never
        # populates.
        self.packed_modules_mapping = (
            {} if packed_modules_mapping is None else packed_modules_mapping
        )
        self.exclude_modules = exclude_modules or []
        self.kv_cache_quant_algo = kv_cache_quant_algo
        self.use_per_token_activation = False
        # W4A16_NVFP4 checkpoints; set by ModelOptFp4Config.from_config and
        # MIXED_PRECISION's W4A16 sub-config.
        self.is_w4a16 = False

    def _get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
        *,
        Linear: type[LinearMethodBase],
        Moe: type[FusedMoEMethodBase],
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return UnquantizedLinearMethod()
            return Linear(self)
        elif self.kv_cache_quant_algo and isinstance(layer, RadixAttention):
            return ModelOptFp8KVCacheMethod(self)
        elif isinstance(layer, FusedMoE):
            # Check if MoE layer should be excluded from quantization
            # (e.g., MTP layers that have no quantization scales in checkpoint)
            if self.is_layer_excluded(prefix):
                # Falls back to default unquantized MoE
                return None
            return Moe(self)
        return None

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["hf_quant_config.json"]

    def get_scaled_act_names(self) -> List[str]:
        return []

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        # Map excluded module patterns from HF layout to sglang layout.
        # Ref: HF hf_quant_config.json for nvidia/Kimi-K2.5-NVFP4
        # https://huggingface.co/nvidia/Kimi-K2.5-NVFP4/blob/main/hf_quant_config.json
        if self.exclude_modules:
            mapped = hf_to_sglang_mapper.apply_list(self.exclude_modules)
            expanded: List[str] = []
            for name in mapped:
                expanded.append(name)
                if name.startswith("language_model."):
                    expanded.append(name.removeprefix("language_model."))
            # Preserve order, drop duplicates.
            self.exclude_modules = list(dict.fromkeys(expanded))

    def is_layer_excluded(self, prefix: str) -> bool:
        """Check if a layer should be excluded from quantization.

        Handles:
        - Exact matches (e.g., "lm_head" matching prefix "lm_head")
        - Glob-style wildcards (e.g., "mtp*" matching "mtp_layers")
        - Part-by-part matching (split prefix on "." and check each part)
        - language_model. prefix stripping for vision-language models
        - Fused module patterns (e.g., "q_a_proj" in "fused_qkv_a_proj_with_mqa")
        """
        if not self.exclude_modules:
            return False

        # Build prefix variants: some models wrap layers under "language_model."
        prefixes_to_check = [prefix]
        if prefix.startswith("language_model."):
            prefixes_to_check.append(prefix.removeprefix("language_model."))

        # Fused module patterns: the exclude list may reference a sub-component
        # (e.g., "q_a_proj") that is fused into a combined parameter name
        # (e.g., "fused_qkv_a_proj_with_mqa"). We check if the last segment of
        # the exclude pattern is a substring of the last segment of the prefix.
        fused_patterns = {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"}

        for pattern in self.exclude_modules:
            compiled_pattern = _compile_exclusion_pattern(pattern)

            for pfx in prefixes_to_check:
                if compiled_pattern.fullmatch(pfx):
                    return True
                # Part-by-part check: handles wildcards like "mtp*" matching
                pfx_parts = pfx.split(".")
                for part in pfx_parts:
                    if compiled_pattern.fullmatch(part):
                        return True

            # Check fused patterns: if the last segment of the exclude pattern
            # is a known fused component, check if it appears in the prefix's
            # last segment (handles fused_qkv_a_proj_with_mqa containing q_a_proj)
            pattern_tail = pattern.rsplit(".", maxsplit=1)[-1]
            if pattern_tail in fused_patterns:
                for pfx in prefixes_to_check:
                    if pattern_tail in pfx.rsplit(".", maxsplit=1)[-1]:
                        return True

        return False


class ModelOptFp8Config(ModelOptQuantConfig):
    """Configuration for ModelOpt FP8 quantization, including serialization and compatibility checks."""

    def __init__(
        self,
        is_checkpoint_fp8_serialized: bool = False,
        kv_cache_quant_method: Optional[str] = None,
        exclude_modules: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        """
        Args:
            is_checkpoint_fp8_serialized (bool): Indicates if the checkpoint uses serialized FP8 format.
        """
        super().__init__(kv_cache_quant_method, exclude_modules, packed_modules_mapping)
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        if is_checkpoint_fp8_serialized:
            logger.warning(
                "Detected ModelOpt FP8 checkpoint. The format is experimental and subject to change."
            )

    @classmethod
    def override_quantization_method(cls, hf_quant_config, user_quant):
        """Override quantization method based on the model's config."""
        return cls._modelopt_override_quantization_method(hf_quant_config, user_quant)

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp8"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89  # Minimum hardware capability (e.g., Hopper GPUs).

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> ModelOptFp8Config:
        # Handle two different config formats:
        # 1. hf_quant_config.json format: {"quantization": {"quant_algo": "FP8", ...}}
        # 2. config.json quantization_config format: {"quant_algo": "FP8", ...}
        # In future modelopt will deprecate hf_quant_config.json, and only keep config.json.
        # For legacy reasons, we keep hf_quant_config.json for now.

        # Initialize variables
        kv_cache_quant_method = None
        exclude_modules = None

        # Try flat format first (config.json quantization_config - preferred format)
        quant_method = config.get("quant_algo")
        if quant_method is not None:
            # Flat format (config.json quantization_config)
            # Derive kv_cache quant from kv_cache_scheme dict
            kv_cache_scheme = config.get("kv_cache_scheme")
            if isinstance(kv_cache_scheme, dict):
                if (
                    kv_cache_scheme.get("type") == "float"
                    and kv_cache_scheme.get("num_bits") == 8
                ):
                    kv_cache_quant_method = "FP8"
            else:
                kv_cache_quant_method = config.get("kv_cache_quant_algo")

            # Map 'ignore' field to 'exclude_modules'
            exclude_modules = config.get("ignore")
        else:
            # Fall back to nested format (hf_quant_config.json - will be deprecated)
            try:
                quantization_section = cls.get_from_keys(config, ["quantization"])
                quant_method = quantization_section.get("quant_algo")
                kv_cache_quant_method = quantization_section.get("kv_cache_quant_algo")
                exclude_modules = quantization_section.get("exclude_modules")
            except ValueError:
                raise ValueError(
                    "Cannot find 'quant_algo' in the model's quantization config. "
                    "Expected either flat format (config.json) or nested format (hf_quant_config.json)."
                )
        if quant_method is None:
            raise ValueError(
                "Cannot find 'quant_algo' in the model's quantization config. "
            )
        if quant_method != "FP8":
            raise ValueError(
                "ModelOptFp8Config only supports regular FP8 quantization, "
                f"but found {quant_method!r}. Use the native 'mxfp8' "
                "quantization method for MXFP8 or ModelOptFp4Config for FP4."
            )

        return cls(
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=kv_cache_quant_method,
            exclude_modules=exclude_modules,
            packed_modules_mapping=config.get("packed_modules_mapping"),
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        return self._get_quant_method(
            layer, prefix, Linear=ModelOptFp8LinearMethod, Moe=ModelOptFp8MoEMethod
        )


class ModelOptFp8LinearMethod(LinearMethodBase):
    """Linear method for ModelOpt static FP8 quantization.

    Supports loading FP8 checkpoints with static weight and activation scales.
    Future support may include dynamic scales.

    **Limitations**:
    1. Only supports per-tensor quantization due to `torch._scaled_mm` limitations.
    2. Only supports the `float8_e4m3fn` data type.

    Args:
        quant_config (ModelOptFp8Config): The ModelOpt quantization configuration.
    """

    def __init__(self, quant_config: ModelOptFp8Config):
        super().__init__()
        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()
        self.enable_flashinfer_bmm = flashinfer_per_tensor_fp8_supported()
        self.should_use_torch_scaled_mm: Callable[[], bool] | None = None
        self.use_marlin = False
        if is_cuda():
            self.use_marlin = (
                envs.SGLANG_FORCE_FP8_MARLIN.get() or can_auto_enable_marlin_fp8()
            )
        # The SM12x facade selects the best qualified small-M FP8 kernel.
        cuda_capability = torch.cuda.get_device_capability() if is_cuda() else None
        self.use_sm120_fp8 = cuda_capability is not None and cuda_capability[0] == 12

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: Optional[int],
        output_size: Optional[int],
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Creates and registers weights, weight scales, and input scales for FP8 quantization."""
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )

        # Set layer attributes
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        # Register weight
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=weight_dtype,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

        if self.quant_config.is_checkpoint_fp8_serialized:
            # Register weight and input scales
            for scale_name in ["weight_scale", "input_scale"]:
                scale = _make_per_tensor_scale_parameter(
                    (len(output_partition_sizes),),
                    weight_loader=weight_loader,
                    fill_value=torch.finfo(torch.float32).min,
                    needs_scalar_to_array=True,
                )
                layer.register_parameter(scale_name, scale)

    def _can_use_flashinfer_bmm(self, layer: torch.nn.Module) -> bool:
        if not self.enable_flashinfer_bmm or layer.input_scale is None:
            return False
        k, n = layer.weight.shape
        return k % 16 == 0 and n % 16 == 0

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Requantizes weights after loading using the maximum scale."""
        max_w_scale, quantized_weight = requantize_with_max_scale(
            layer.weight, layer.weight_scale, layer.logical_widths
        )
        layer.weight = Parameter(quantized_weight.t(), requires_grad=False)
        layer.use_flashinfer_bmm = self._can_use_flashinfer_bmm(layer)
        if self.cutlass_fp8_supported and not layer.use_flashinfer_bmm:
            max_w_scale = convert_to_channelwise(max_w_scale, layer.logical_widths)
        layer.weight_scale = Parameter(max_w_scale, requires_grad=False)
        layer.input_scale = Parameter(layer.input_scale.max(), requires_grad=False)
        if (
            self.use_sm120_fp8
            and layer.weight_scale.numel() == 1
            and layer.input_scale.numel() == 1
        ):
            # Precompute the combined epilogue scale for the SM12x facade.
            layer.sm120_fp8_alpha = (
                (layer.input_scale.float() * layer.weight_scale.float())
                .reshape(1)
                .contiguous()
            )
        if self.use_marlin:
            prepare_fp8_layer_for_marlin(layer)
            # Marlin uses FP8 weights with unquantized activations.
            del layer.input_scale

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies FP8 linear transformation."""
        if self.use_marlin:
            return torch.ops.sglang.apply_fp8_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )
        if (
            self.use_sm120_fp8
            and get_exec().deterministic.enable_deterministic_inference
        ):
            return apply_fp8_linear_deterministic(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=layer.input_scale,
                bias=bias,
            )
        use_torch_scaled_mm = (
            self.should_use_torch_scaled_mm is not None
            and layer.use_flashinfer_bmm
            and self.should_use_torch_scaled_mm()
        )
        if self.use_sm120_fp8 and not use_torch_scaled_mm:
            from sglang.kernels.ops.gemm import try_sm120_fp8_linear

            output = try_sm120_fp8_linear(
                x,
                layer.weight,
                layer.input_scale,
                getattr(layer, "sm120_fp8_alpha", None),
                bias,
            )
            if output is not None:
                return output
        if layer.use_flashinfer_bmm:
            return apply_fp8_linear_bmm_flashinfer(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=layer.input_scale,
                bias=bias,
                pre_quant_output_dtype=layer.orig_dtype,
                use_torch_scaled_mm=use_torch_scaled_mm,
            )
        return apply_fp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=layer.input_scale,
            bias=bias,
            cutlass_fp8_supported=self.cutlass_fp8_supported,
            pre_quant_output_dtype=layer.orig_dtype,
        )


class ModelOptFp8KVCacheMethod(BaseKVCacheMethod):
    """
    Handles loading FP8 kv-cache scaling factors from modelopt quantized checkpoints.
    """

    def __init__(self, quant_config: ModelOptFp8Config):
        super().__init__(quant_config)


# E2M1 code -> value, indexed by the 4-bit code (sign << 3 | magnitude).
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class ModelOptNvFp4EmbeddingMethod(QuantizeMethodBase):
    """NVFP4 token embedding, dequantized on gather."""

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        self.params_dtype = torch.bfloat16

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
        self.params_dtype = params_dtype
        group_size = self.quant_config.group_size
        if group_size <= 0 or group_size % 2 != 0:
            raise ValueError(
                f"NVFP4 embedding needs a positive even group_size, got {group_size}."
            )
        if input_size_per_partition % group_size != 0:
            raise ValueError(
                f"NVFP4 embedding needs embedding_dim divisible by {group_size}, "
                f"got {input_size_per_partition}."
            )
        num_rows = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        weight = ModelWeightParameter(
            data=torch.empty(
                num_rows, input_size_per_partition // 2, dtype=torch.uint8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_rows,
                input_size_per_partition // group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        weight_scale_2 = Parameter(
            torch.empty(1, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(
            weight_scale_2,
            {"weight_loader": lambda p, w: p.data.copy_(w.reshape(p.shape).float())},
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        # A buffer; CUDA graph capture rejects host->device copies.
        layer.register_buffer(
            "e2m1_lut",
            torch.tensor(_E2M1_LUT, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(self, *args, **kwargs):
        raise NotImplementedError(
            "NVFP4 embedding is gather-only. Reaching here means a tied lm_head "
            "is sharing this module; exclude the embedding from NVFP4 in the "
            "quantization recipe to serve such a checkpoint."
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        group_size = self.quant_config.group_size
        if _is_cuda and input_.is_cuda:
            return nvfp4_embedding_lookup(
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                input_,
                group_size=group_size,
                output_dtype=self.params_dtype,
            )

        index_shape = input_.shape
        flat = input_.reshape(-1)
        packed = layer.weight[flat]  # [T, H/2] uint8
        scale = layer.weight_scale[flat]  # [T, H/16] e4m3
        rows, half = packed.shape
        hidden = half * 2

        codes = packed.new_empty((rows, hidden))
        codes[:, 0::2] = packed & 0x0F
        codes[:, 1::2] = packed >> 4

        mag = layer.e2m1_lut[(codes & 0x7).long()]
        vals = torch.where(codes & 0x8 != 0, -mag, mag)

        eff = scale.float() * layer.weight_scale_2.float()
        out = vals.view(rows, hidden // group_size, group_size) * eff.unsqueeze(-1)
        return out.view(*index_shape, hidden).to(self.params_dtype)


# ``FP8_PB_WO`` is ModelOpt's canonical 2D block-FP8 name. Early composed
# Qwen3.8-Flash-Next checkpoints label the same tensor layout (fp8 weight +
# per-block ``weight_scale_inv``) ``FP8_BLOCK_SCALES``; keep it as an alias.
_BLOCK_FP8_ALGOS = ("FP8_PB_WO", "FP8_BLOCK_SCALES")


class ModelOptMixedPrecisionConfig(ModelOptQuantConfig):
    """Configuration for ModelOpt MIXED_PRECISION checkpoints."""

    def __init__(
        self,
        kv_cache_quant_algo: Optional[str],
        exclude_modules: Optional[List[str]],
        packed_modules_mapping: Optional[Dict[str, List[str]]],
        quantized_layers: Dict[str, Dict[str, Any]],
        fp8_config: ModelOptFp8Config,
        nvfp4_config: ModelOptFp4Config,
        nvfp4a16_config: ModelOptFp4Config,
        mxfp8_config: Fp8Config,
        fp8_block_config: Fp8Config,
        mxfp8_linear_config: Optional[Fp8Config] = None,
    ) -> None:
        super().__init__(kv_cache_quant_algo, exclude_modules, packed_modules_mapping)
        self.quantized_layers = quantized_layers
        self.fp8_config = fp8_config
        self.mxfp8_config = mxfp8_config
        self.mxfp8_linear_config = mxfp8_linear_config or mxfp8_config
        self.fp8_block_config = fp8_block_config
        self.nvfp4_config = nvfp4_config
        self.nvfp4a16_config = nvfp4a16_config
        self.block_fp8_moe_online_config: Optional[QuantizationConfig] = None

    @classmethod
    def override_quantization_method(cls, hf_quant_config, user_quant):
        if hf_quant_config is None:
            return None
        if hf_quant_config.get("quant_method", "") == "modelopt_mixed":
            return "modelopt_mixed"
        return None

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_mixed"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return ModelOptFp4Config.get_min_capability()

    @classmethod
    def has_nvfp4_routed_experts(
        cls, quant_cfg: Dict[str, Any], quantization: Optional[str]
    ) -> bool:
        """Whether a modelopt_mixed quantization config quantizes every routed expert to NVFP4."""
        if quantization != "modelopt_mixed":
            return False
        quantized_layers = quant_cfg.get("quantized_layers")
        if quantized_layers is None:
            # hf_quant_config.json nests the layer table under "quantization".
            quantized_layers = (quant_cfg.get("quantization") or {}).get(
                "quantized_layers"
            )
        return _routed_expert_quant_algos(quantized_layers or {}) == {"NVFP4"}

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> ModelOptMixedPrecisionConfig:
        kv_cache_quant_algo = None
        exclude_modules = None
        quantized_layers = {}

        quant_algo = config.get("quant_algo")
        if quant_algo is not None:
            kv_cache_scheme = config.get("kv_cache_scheme")
            if isinstance(kv_cache_scheme, dict):
                if (
                    kv_cache_scheme.get("type") == "float"
                    and kv_cache_scheme.get("num_bits") == 8
                ):
                    kv_cache_quant_algo = "FP8"
                elif (
                    kv_cache_scheme.get("type") == "float"
                    and kv_cache_scheme.get("num_bits") == 4
                ):
                    kv_cache_quant_algo = "NVFP4"
                else:
                    kv_cache_quant_algo = "auto"
            else:
                kv_cache_quant_algo = config.get("kv_cache_quant_algo")
            exclude_modules = config.get("ignore", config.get("exclude_modules"))
            quantized_layers = config.get("quantized_layers", {})
        else:
            quantization_section = cls.get_from_keys(config, ["quantization"])
            quant_algo = quantization_section.get("quant_algo")
            kv_cache_quant_algo = quantization_section.get("kv_cache_quant_algo")
            exclude_modules = quantization_section.get("exclude_modules")
            quantized_layers = quantization_section.get("quantized_layers", {})

        # ModelOpt emits `ignore: []` or omits it; is_layer_skipped iterates it.
        exclude_modules = list(exclude_modules or [])

        if quant_algo != "MIXED_PRECISION":
            raise ValueError(
                "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints."
            )
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )

        for name, recipe in quantized_layers.items():
            quant_algo_for_layer = recipe.get("quant_algo", "").upper()
            if quant_algo_for_layer in ("Q8_0", "IQ2_XXS"):
                from sglang.srt.layers.quantization.modelopt_ggml import (
                    validate_ggml_recipe,
                )

                try:
                    validate_ggml_recipe(quant_algo_for_layer, recipe)
                except ValueError as exc:
                    raise ValueError(f"Invalid GGML recipe for {name}: {exc}") from exc

        group_size = None
        for layer_info in quantized_layers.values():
            if layer_info.get("quant_algo", "").upper() in (
                "NVFP4",
                "W4A16_NVFP4",
            ):
                group_size = layer_info.get("group_size", 16)
                break
        if group_size is None:
            group_size = 16

        # Block-FP8 layers carry their block size as ``group_size``
        # (default 128). One Fp8Config serves every such layer, so they must
        # all agree.
        block_sizes = {
            int(layer_info.get("group_size", 128))
            for layer_info in quantized_layers.values()
            if layer_info.get("quant_algo", "").upper() in _BLOCK_FP8_ALGOS
        }
        if len(block_sizes) > 1:
            raise ValueError(
                "MIXED_PRECISION currently requires all block-FP8 layers to "
                f"use one group_size, got {sorted(block_sizes)}."
            )
        block_size = next(iter(block_sizes), 128)

        packed_modules_mapping = config.get("packed_modules_mapping")
        fp8_config = ModelOptFp8Config(
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
        )
        mxfp8_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[1, 32],
            packed_modules_mapping=packed_modules_mapping,
            use_mxfp8=True,
        )
        mxfp8_linear_config = mxfp8_config
        if is_cuda() and not get_platform().is_blackwell:
            mxfp8_linear_config = copy.copy(mxfp8_config)
            mxfp8_linear_config.convert_mxfp8_to_block_fp8 = True
        if is_cuda() and not get_platform().is_sm100:
            mxfp8_config = copy.copy(mxfp8_config)
            mxfp8_config.convert_mxfp8_to_block_fp8 = True
        # Block-FP8 (FP8_PB_WO / FP8_BLOCK_SCALES): fp8 weight with a per-block
        # weight_scale_inv; the block size comes from the checkpoint's
        # group_size (128 by default). One config serves Linear and FusedMoE.
        fp8_block_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[block_size, block_size],
            packed_modules_mapping=packed_modules_mapping,
        )
        nvfp4_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
            group_size=group_size,
        )
        nvfp4a16_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
            group_size=group_size,
            use_per_token_activation=False,
        )
        nvfp4a16_config.is_w4a16 = True

        return cls(
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=exclude_modules,
            packed_modules_mapping=packed_modules_mapping,
            quantized_layers=quantized_layers,
            fp8_config=fp8_config,
            mxfp8_config=mxfp8_config,
            fp8_block_config=fp8_block_config,
            mxfp8_linear_config=mxfp8_linear_config,
            nvfp4_config=nvfp4_config,
            nvfp4a16_config=nvfp4a16_config,
        )

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        super().apply_weight_name_mapper(hf_to_sglang_mapper)
        if self.quantized_layers:
            self.quantized_layers = hf_to_sglang_mapper.apply_dict(
                self.quantized_layers
            )

    def _resolve_quant_algo(self, prefix: str) -> Optional[str]:
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                return self.quantized_layers[candidate]["quant_algo"].upper()

        proj_name = prefix.rsplit(".", 1)[-1]
        if self.packed_modules_mapping and proj_name in self.packed_modules_mapping:
            algos = set()
            base = prefix.rsplit(".", 1)[0]
            for base_candidate in self._quantized_layer_prefix_candidates(base):
                for shard_name in self.packed_modules_mapping[proj_name]:
                    shard_prefix = f"{base_candidate}.{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        algos.add(
                            self.quantized_layers[shard_prefix]["quant_algo"].upper()
                        )
            if len(algos) == 1:
                return algos.pop()
            if len(algos) > 1:
                raise ValueError(
                    f"Mixed quant_algo within fused layer {prefix}: {algos}. "
                    "All shards must use the same quantization."
                )

        for candidate in self._quantized_layer_prefix_candidates(prefix):
            prefix_dot = candidate + "."
            for key, info in self.quantized_layers.items():
                if key.startswith(prefix_dot):
                    return info["quant_algo"].upper()

        return None

    @staticmethod
    def _quantized_layer_prefix_candidates(prefix: str) -> Tuple[str, ...]:
        candidates = [prefix]

        if prefix.endswith(".lm_head"):
            candidates.append("lm_head")

        if prefix.startswith("language_model.model."):
            candidates.append(
                "model.language_model." + prefix[len("language_model.model.") :]
            )
        elif prefix.startswith("model.language_model."):
            candidates.append(
                "language_model.model." + prefix[len("model.language_model.") :]
            )
            candidates.append("model." + prefix[len("model.language_model.") :])
        elif prefix.startswith("model."):
            # VL models such as Qwen4-Exp name the text stack `model.layers.*`
            # while ModelOpt keys it `model.language_model.layers.*`.
            candidates.append("model.language_model." + prefix[len("model.") :])

        return tuple(dict.fromkeys(candidates))

    def resolve_quant_algo(self, prefix: str) -> Optional[str]:
        return self._resolve_quant_algo(prefix)

    def can_fuse_shared_expert(self) -> bool:
        # Fusion puts shared and routed experts in the same packed buffers.
        # MIXED_PRECISION can leave shared experts in BF16 beside NVFP4 experts.
        if _has_bare_layer_expert_names(self.quantized_layers):
            # The fusion gate runs before the model renames these checkpoint modules.
            return not _excludes_shared_expert_body(
                self.exclude_modules
            ) and _shared_expert_algos_match_routed(self.quantized_layers)

        def algo(prefix: str, *, linear: bool = False) -> Optional[str]:
            if self.is_layer_excluded(prefix) or (
                linear
                and is_layer_skipped(
                    prefix, self.exclude_modules, self.packed_modules_mapping or {}
                )
            ):
                return None
            return self._resolve_quant_algo(prefix)

        layers = {
            key.split(".mlp.", 1)[0]
            for key in self.quantized_layers
            if ".mlp.experts" in key or ".mlp.shared_expert" in key
        }
        for layer in layers:
            routed = algo(f"{layer}.mlp.experts")
            shared = f"{layer}.mlp.shared_expert"
            if not any(
                key == shared or key.startswith(shared + ".")
                for key in self.quantized_layers
            ):
                shared += "s"
            # Check checkpoint names even if the model has no gate_up_proj mapping.
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if algo(f"{shared}.{proj}", linear=True) != routed:
                    return False
        return True

    def convert_block_fp8_experts_to_nvfp4(self) -> None:
        """Quantize block-FP8 MoE experts to NVFP4 while they load.

        An explicit `modelopt_fp4` draft does this for the BF16 MTP experts of
        NVFP4 checkpoints; MIXED_PRECISION exports that ship block-FP8 MTP
        experts get the same NVFP4 draft experts.
        """
        from sglang.srt.layers.quantization.nvfp4_online import (
            make_modelopt_fp4_online_config_from_fp8,
        )

        self.block_fp8_moe_online_config = make_modelopt_fp4_online_config_from_fp8(
            {
                "quant_method": "fp8",
                "weight_block_size": self.fp8_block_config.weight_block_size,
                "packed_modules_mapping": self.packed_modules_mapping,
            }
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        quant_algo = self._resolve_quant_algo(prefix)

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return UnquantizedLinearMethod()
            if quant_algo == "FP8":
                return ModelOptFp8LinearMethod(self.fp8_config)
            if quant_algo in _BLOCK_FP8_ALGOS:
                return Fp8LinearMethod(self.fp8_block_config)
            if quant_algo == "MXFP8":
                return Fp8LinearMethod(self.mxfp8_linear_config)
            if quant_algo == "NVFP4":
                return ModelOptFp4LinearMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4A16LinearMethod(self.nvfp4a16_config)
            if quant_algo in ("Q8_0", "IQ2_XXS"):
                from sglang.srt.layers.quantization.modelopt_ggml import (
                    ModelOptGGMLLinearMethod,
                )

                return ModelOptGGMLLinearMethod(quant_algo)
            return UnquantizedLinearMethod()

        # Must stay after the ParallelLMHead branch: ParallelLMHead subclasses
        # VocabParallelEmbedding, and a tied lm_head IS the embedding module.
        if isinstance(layer, VocabParallelEmbedding):
            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return None
            if quant_algo == "NVFP4":
                return ModelOptNvFp4EmbeddingMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4EmbeddingMethod(self.nvfp4a16_config)
            return None

        if self.kv_cache_quant_algo and isinstance(layer, RadixAttention):
            return ModelOptFp8KVCacheMethod(self.fp8_config)

        if isinstance(layer, FusedMoE):
            if self.is_layer_excluded(prefix):
                return None
            if quant_algo == "FP8":
                return ModelOptFp8MoEMethod(self.fp8_config)
            if quant_algo == "MXFP8":
                return Fp8MoEMethod(self.mxfp8_config)
            if quant_algo in _BLOCK_FP8_ALGOS:
                if self.block_fp8_moe_online_config is not None:
                    return self.block_fp8_moe_online_config.get_quant_method(
                        layer, prefix
                    )
                return Fp8MoEMethod(self.fp8_block_config)
            if quant_algo == "NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4a16_config)
            if quant_algo == "Q8_0":
                raise ValueError("ModelOpt Q8_0 experts are not supported")
            if quant_algo == "IQ2_XXS":
                from sglang.srt.layers.quantization.modelopt_ggml import (
                    ModelOptGGMLMoEMethod,
                )

                expert_algos = {
                    info["quant_algo"].upper()
                    for candidate in self._quantized_layer_prefix_candidates(prefix)
                    for name, info in self.quantized_layers.items()
                    if name == candidate or name.startswith(candidate + ".")
                }
                if expert_algos != {quant_algo}:
                    raise ValueError(
                        f"Mixed GGML expert formats in {prefix}: {expert_algos}"
                    )
                return ModelOptGGMLMoEMethod(quant_algo)
            return None

        return None


def _pad_modelopt_fp8_moe_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    is_gated: bool,
    alignment: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad the intermediate dimension, preserving gated W13 packing."""
    num_shards = 2 if is_gated else 1
    isp = w13.shape[1] // num_shards
    if isp % alignment == 0:
        return w13, w2

    pad_amount = round_up(isp, alignment) - isp
    if is_gated:
        # W13 is [Up, Gate]; pad each half so the half-split stays aligned.
        up_weight = w13[:, :isp, :]
        gate_weight = w13[:, isp:, :]
        w13 = torch.cat(
            [
                torch.nn.functional.pad(up_weight, (0, 0, 0, pad_amount)),
                torch.nn.functional.pad(gate_weight, (0, 0, 0, pad_amount)),
            ],
            dim=1,
        )
    else:
        w13 = torch.nn.functional.pad(w13, (0, 0, 0, pad_amount))
    w2 = torch.nn.functional.pad(w2, (0, pad_amount))
    return w13, w2


class ModelOptFp8MoEMethod(FusedMoEMethodBase):
    """MoE method for ModelOpt FP8.
    Supports loading FP8 checkpoints with static weight scale and activation scale.

    Args:
        quant_config: The ModelOpt quantization config.
    """

    def __init__(self, quant_config: ModelOptFp8Config):
        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()
        self._bi_state = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Use FP8 dtype if checkpoint is serialized, otherwise use the default dtype
        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )
        weight_loader = extra_weight_attrs.get("weight_loader")
        num_shards = 2 if layer.moe_runner_config.is_gated else 1
        intermediate_size = num_shards * intermediate_size_per_partition
        w13_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                intermediate_size,
                hidden_size,
                dtype=weight_dtype,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        w2_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=weight_dtype,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        if self.quant_config.is_checkpoint_fp8_serialized:
            # WEIGHT SCALES - Per-tensor scaling for ModelOpts
            # Allocate 2 scales for w1 and w3 respectively.
            # They will be combined to a single scale after weight loading.
            w13_scale_shape = (num_experts, num_shards)
            w13_weight_scale = PerTensorScaleParameter(
                data=torch.full(
                    w13_scale_shape,
                    torch.finfo(torch.float32).min,
                    dtype=torch.float32,
                ),
                weight_loader=weight_loader,
            )
            w2_weight_scale = PerTensorScaleParameter(
                data=torch.full(
                    (num_experts,), torch.finfo(torch.float32).min, dtype=torch.float32
                ),
                weight_loader=weight_loader,
            )
            layer.register_parameter("w13_weight_scale", w13_weight_scale)
            layer.register_parameter("w2_weight_scale", w2_weight_scale)

            # INPUT SCALES - Per-tensor scaling for ModelOpt
            w13_input_scale = PerTensorScaleParameter(
                data=torch.full((num_experts,), 1.0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            w2_input_scale = PerTensorScaleParameter(
                data=torch.full((num_experts,), 1.0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter("w13_input_scale", w13_input_scale)
            layer.register_parameter("w2_input_scale", w2_input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process FP8 MoE weights after loading from serialized checkpoint.

        Only supports pre-quantized checkpoints with FP8 weights and scales.
        """

        layer.w13_weight = Parameter(layer.w13_weight.data, requires_grad=False)
        layer.w2_weight = Parameter(layer.w2_weight.data, requires_grad=False)

        # Handle scale parameters
        if hasattr(layer, "w13_weight_scale") and layer.w13_weight_scale is not None:
            # Fp8 moe kernel needs single weight scale for w13 per expert.
            # We take the max of the w1 and w3 scales then dequant and requant each expert.
            if layer.w13_weight_scale.dim() == 2:  # Shape: (num_experts, 2)
                # Get the maximum scale across w1 and w3 for each expert
                max_w13_scales = layer.w13_weight_scale.max(dim=1).values

                # Requantize each expert's weights using the combined scale
                # w13_weight has shape (num_experts, 2 * intermediate_size_per_partition, hidden_size)
                # where the first intermediate_size_per_partition rows are w1, the next are w3
                num_shards = 2 if layer.moe_runner_config.is_gated else 1
                intermediate_size_per_partition = (
                    layer.w13_weight.shape[1] // num_shards
                )
                for expert_id in range(layer.w13_weight.shape[0]):
                    start = 0
                    for shard_id in range(num_shards):  # (w1 and w3) or w13
                        # Dequantize using the original scale for this shard
                        dq_weight = per_tensor_dequantize(
                            layer.w13_weight[expert_id][
                                start : start + intermediate_size_per_partition, :
                            ],
                            layer.w13_weight_scale[expert_id][shard_id],
                        )
                        # Requantize using the combined max scale
                        (
                            layer.w13_weight[expert_id][
                                start : start + intermediate_size_per_partition, :
                            ],
                            _,
                        ) = scaled_fp8_quant(dq_weight, max_w13_scales[expert_id])

                        start += intermediate_size_per_partition

                # Update the scale parameter to be per-expert instead of per-shard
                layer.w13_weight_scale = Parameter(max_w13_scales, requires_grad=False)
            else:
                layer.w13_weight_scale = Parameter(
                    layer.w13_weight_scale.data, requires_grad=False
                )

        if hasattr(layer, "w2_weight_scale") and layer.w2_weight_scale is not None:
            layer.w2_weight_scale = Parameter(
                layer.w2_weight_scale.data, requires_grad=False
            )
        if hasattr(layer, "w13_input_scale") and layer.w13_input_scale is not None:
            layer.w13_input_scale = Parameter(
                layer.w13_input_scale.max(), requires_grad=False
            )
        if hasattr(layer, "w2_input_scale") and layer.w2_input_scale is not None:
            layer.w2_input_scale = Parameter(
                layer.w2_input_scale.max(), requires_grad=False
            )

        # Align FP8 weights to FlashInfer per-tensor kernel layout if enabled
        if self._moe_runner_backend.is_flashinfer_trtllm():
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                align_fp8_moe_weights_for_flashinfer_trtllm,
                reserve_trtllm_moe_workspace,
            )

            # ModelOpt FP8 stores weights in [Up, Gate] order, so we need to swap
            align_fp8_moe_weights_for_flashinfer_trtllm(layer, swap_w13_halves=True)
            reserve_trtllm_moe_workspace(
                layer=layer,
                hidden_size=layer.w2_weight.shape[1],
                intermediate_size=layer.w2_weight.shape[2],
                quant_mode="fp8_per_tensor",
            )
        elif self._moe_runner_backend.is_flashinfer_cutlass():
            assert (
                hasattr(layer, "w13_input_scale") and layer.w13_input_scale is not None
            )
            assert hasattr(layer, "w2_input_scale") and layer.w2_input_scale is not None
            assert (
                hasattr(layer, "w13_weight_scale")
                and layer.w13_weight_scale is not None
            )
            assert (
                hasattr(layer, "w2_weight_scale") and layer.w2_weight_scale is not None
            )

            input_scale = layer.w13_input_scale.to(torch.float32)
            activation_scale = layer.w2_input_scale.to(torch.float32)
            w13_weight_scale = layer.w13_weight_scale.to(torch.float32)
            w2_weight_scale = layer.w2_weight_scale.to(torch.float32)

            layer.fc1_dequant = Parameter(
                w13_weight_scale * input_scale, requires_grad=False
            )
            layer.fc2_quant = Parameter(
                activation_scale.reciprocal(), requires_grad=False
            )
            layer.fc2_dequant = Parameter(
                activation_scale * w2_weight_scale, requires_grad=False
            )
            layer.fc1_input_dequant = Parameter(input_scale, requires_grad=False)

            # flashinfer_cutlass requires intermediate_size to be a multiple of 16.
            w13, w2 = _pad_modelopt_fp8_moe_weights(
                layer.w13_weight,
                layer.w2_weight,
                is_gated=layer.moe_runner_config.is_gated,
            )
            if w13 is not layer.w13_weight:
                layer.w13_weight = Parameter(w13, requires_grad=False)
                layer.w2_weight = Parameter(w2, requires_grad=False)

            # All-None unless the runner config carries a clamp limit.
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                materialize_swiglu_params_for_cutlass,
            )

            layer._cutlass_swiglu_params = materialize_swiglu_params_for_cutlass(
                layer.moe_runner_config,
                int(layer.num_local_experts),
                layer.w13_weight.device,
            )
        elif self._moe_runner_backend.is_flashinfer_batch_invariant():
            assert self._bi_state is not None
            self._bi_state.prepare_after_loading(layer, layer.moe_runner_config)
        elif self._moe_runner_backend.is_triton():
            # Align FP8 intermediate row strides after TP loading for Triton GEMMs.
            w13, w2 = _pad_modelopt_fp8_moe_weights(
                layer.w13_weight,
                layer.w2_weight,
                is_gated=layer.moe_runner_config.is_gated,
            )
            if w13 is not layer.w13_weight:
                layer.w13_weight = Parameter(w13, requires_grad=False)
                layer.w2_weight = Parameter(w2, requires_grad=False)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if self._bi_state is not None:
            self._bi_state.restore_before_loading(layer, self.moe_runner_config)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_flashinfer_batch_invariant():
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                DIRECT_WEIGHT_UPDATE_ERROR,
                FlashInferBiLayerState,
                flashinfer_bi_layer_unsupported_reason,
            )

            reason = (
                "requires serialized FP8 checkpoint scales"
                if not self.quant_config.is_checkpoint_fp8_serialized
                else flashinfer_bi_layer_unsupported_reason(
                    moe_runner_config=moe_runner_config,
                    mode="fp8_per_tensor",
                    with_bias=False,
                    device=layer.w13_weight.device,
                )
            )
            if reason is None:
                self._bi_state = FlashInferBiLayerState("fp8_per_tensor")
                if moe_runner_config.is_gated:
                    layer._direct_weight_update_error = DIRECT_WEIGHT_UPDATE_ERROR
                self.runner = MoeRunner(
                    MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT, moe_runner_config
                )
                self._moe_runner_backend = MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
                return
            if is_moe_runner_backend_explicit(
                MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            ):
                raise ValueError(
                    "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                    f"this ModelOpt FP8 MoE layer: {reason}"
                )
            logger.warning_once(
                "FlashInfer batch-invariant MoE does not support this ModelOpt FP8 "
                f"layer ({reason}); falling back to the triton MoE runner."
            )
            moe_runner_backend = MoeRunnerBackend.TRITON
        if moe_runner_backend.is_flashinfer_cutlass():
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

            self.runner = MoeRunner(
                MoeRunnerBackend.FLASHINFER_CUTLASS, moe_runner_config
            )
        else:
            self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)
        # This per-tensor TRT-LLM adapter only supports logits routing. An
        # undeclared router keeps Triton's weight layout and local expert IDs.
        self._moe_runner_backend = (
            moe_runner_backend
            if moe_runner_backend.is_flashinfer_trtllm()
            and moe_runner_config.routing_method_type
            not in (None, RoutingMethodType.Unspecified)
            else self.runner.runner_backend
        )

    def get_moe_runner_backend(self, layer):
        return self._moe_runner_backend

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        if self._moe_runner_backend.is_flashinfer_batch_invariant():
            assert self._bi_state is not None
            return self.runner.run(
                dispatch_output, self._bi_state.build_quant_info(layer)
            )

        if self._moe_runner_backend.is_flashinfer_trtllm() and not (
            TopKOutputChecker.format_is_bypassed(topk_output)
        ):
            raise NotImplementedError(
                "TRT-LLM per-tensor FP8 cannot consume materialized routing. "
                "Use --moe-runner-backend triton for this router."
            )

        # Fast path: TRT-LLM FP8 per-tensor MoE using BYPASSED TopK routing

        if (
            self._moe_runner_backend.is_flashinfer_trtllm()
            and TopKOutputChecker.format_is_bypassed(topk_output)
        ):
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmFp8MoeQuantInfo,
                fused_experts_none_to_flashinfer_trtllm_fp8,
                get_activation_type,
            )

            _SUPPORTED_FP8_ACTIVATIONS = {"silu", "relu2"}
            assert self.moe_runner_config.activation in _SUPPORTED_FP8_ACTIVATIONS, (
                f"Only {_SUPPORTED_FP8_ACTIVATIONS} are supported for "
                f"flashinfer trtllm fp8 moe, got '{self.moe_runner_config.activation}'"
            )

            routing_method_type = getattr(
                layer, "routing_method_type", RoutingMethodType.Llama4
            )

            quant_info = FlashInferTrtllmFp8MoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                local_num_experts=layer.num_local_experts,
                intermediate_size=layer.w2_weight.shape[2],
                routing_method_type=routing_method_type,
                block_quant=False,
                w13_input_scale=layer.w13_input_scale,
                output1_scales_scalar=layer.output1_scales_scalar,
                output1_scales_gate_scalar=layer.output1_scales_gate_scalar,
                output2_scales_scalar=layer.output2_scales_scalar,
                use_routing_scales_on_input=True,
                activation_type=get_activation_type(
                    self.moe_runner_config.activation,
                    is_gated=self.moe_runner_config.is_gated,
                ),
            )

            return fused_experts_none_to_flashinfer_trtllm_fp8(
                dispatch_output, quant_info, self.moe_runner_config
            )

        if self._moe_runner_backend.is_flashinfer_cutlass():
            activation_str = self.moe_runner_config.activation
            assert activation_str in _SUPPORTED_ACT_STRS, (
                f"Activation {activation_str!r} is not supported for "
                f"flashinfer cutlass fp8 moe (supported: {_SUPPORTED_ACT_STRS})."
            )
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMoeQuantInfo,
            )

            swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params
            quant_info = FlashInferCutlassMoeQuantInfo(
                quant_type="fp8",
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                quant_scales=[
                    layer.fc1_dequant,
                    layer.fc2_quant,
                    layer.fc2_dequant,
                    layer.fc1_input_dequant,
                ],
                output_dtype=x.dtype,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                apply_routed_scaling_factor=not layer.should_fuse_routed_scaling_factor_in_topk,
            )
            return self.runner.run(dispatch_output, quant_info)

        quant_info = TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_fp8_w8a8=True,
            per_channel_quant=False,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
        )

        return self.runner.run(dispatch_output, quant_info)


class ModelOptFp4Config(ModelOptQuantConfig):
    """Supported ModelOpt FP4 paths:

    - Serialized + per-tensor FP32 activation scales: load packed NVFP4 weights
      and checkpoint-provided scales.
    - Serialized + per-token FP32 activation scales: set
      `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1`; use
      `flashinfer_trtllm`, `flashinfer_trtllm_routed`, or `flashinfer_cutedsl`
      v2 with no A2A or FlashInfer A2A.
    - BF16/FP16/FP8 MoE + per-tensor FP32 activation scales: quantize expert
      weights on load, keep dense weights in source precision or FP8, and use
      1.0 when the checkpoint has no NVFP4 activation scale.
    - BF16/FP16/FP8 MoE + per-token FP32 activation scales: use `nvfp4_online`.
    """

    needs_hf_config_for_sidecar = True

    def __init__(
        self,
        is_checkpoint_nvfp4_serialized: bool = False,
        kv_cache_quant_algo: str = None,
        group_size: int = None,
        exclude_modules: List[str] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        use_per_token_activation: Optional[bool] = None,
        is_awq: bool = False,
        excluded_linear_fp8_config: Optional[Fp8Config] = None,
    ) -> None:
        super().__init__(kv_cache_quant_algo, exclude_modules, packed_modules_mapping)
        self.is_checkpoint_nvfp4_serialized = is_checkpoint_nvfp4_serialized
        if is_checkpoint_nvfp4_serialized:
            logger.info("Detected nvfp4 checkpoint.")
        self.is_awq = is_awq
        self.group_size = group_size
        self.excluded_linear_fp8_config = excluded_linear_fp8_config
        if not is_checkpoint_nvfp4_serialized:
            if use_per_token_activation:
                raise ValueError(
                    "Non-serialized modelopt_fp4 uses per-tensor FP32 "
                    "activation scales. Use nvfp4_online for online per-token "
                    "FP32 activation scales."
                )
            self.use_per_token_activation = False
        else:
            self.use_per_token_activation = (
                envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
                if use_per_token_activation is None
                else use_per_token_activation
            )

    @classmethod
    def override_quantization_method(cls, hf_quant_config, user_quant):
        """Override quantization method based on the model's config."""
        return cls._modelopt_override_quantization_method(hf_quant_config, user_quant)

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def for_online_weight_quantization(
        cls,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
    ) -> QuantizationConfig:
        """Use per-tensor FP32 activation scales for load-time MoE quantization."""
        from sglang.srt.layers.quantization.nvfp4_online import (
            make_modelopt_fp4_online_config,
        )

        return make_modelopt_fp4_online_config(packed_modules_mapping)

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half, torch.float8_e4m3fn]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def can_fuse_shared_expert(self) -> bool:
        # A shared-expert body kept BF16 via exclude_modules cannot share the packed
        # FP4 FusedMoE buffers. The shared_expert_gate is a separate linear (kept
        # BF16 by e.g. Qwen3-Next NVFP4 checkpoints) and must not veto fusion.
        return not any(
            "shared_expert" in name and "shared_expert_gate" not in name
            for name in self.exclude_modules
        )

    @staticmethod
    def common_group_size(cfg: dict) -> int:
        """Return the unique group_size across the config; raise if missing/mismatched."""
        sizes = set()

        # Top-level and 'quantization' block
        v = cfg.get("group_size")
        if isinstance(v, int):
            sizes.add(v)
        q = cfg.get("quantization")
        if isinstance(q, dict):
            v = q.get("group_size")
            if isinstance(v, int):
                sizes.add(v)

        # config_groups: accept group-level or nested dicts (e.g., weights/input_activations)
        for g in (cfg.get("config_groups") or {}).values():
            if isinstance(g, dict):
                v = g.get("group_size")
                if isinstance(v, int):
                    sizes.add(v)
                for sub in g.values():
                    if isinstance(sub, dict):
                        v = sub.get("group_size")
                        if isinstance(v, int):
                            sizes.add(v)

        if not sizes:
            raise ValueError("No group_size found in config.")
        if len(sizes) > 1:
            raise ValueError(f"Inconsistent group_size values: {sorted(sizes)}")
        return next(iter(sizes))

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> QuantizationConfig:
        # Handle two different config formats:
        # 1. hf_quant_config.json format: {"quantization": {"quant_algo": "NVFP4", ...}}
        # 2. config.json quantization_config format: {"quant_algo": "NVFP4", ...}
        # In future modelopt will deprecate hf_quant_config.json, and only keep config.json.
        # For legacy reasons, we keep hf_quant_config.json for now.

        quant_method = str(config.get("quant_method", "")).lower()
        if quant_method == "fp8":
            from sglang.srt.layers.quantization.nvfp4_online import (
                make_modelopt_fp4_online_config_from_fp8,
            )

            return make_modelopt_fp4_online_config_from_fp8(config)

        # Initialize variables
        kv_cache_quant_algo = None
        group_size = None
        exclude_modules = []

        # Try flat format first (config.json quantization_config - preferred format)
        quant_method = config.get("quant_algo")
        if quant_method is not None:
            # Flat format (config.json quantization_config)
            # Derive kv_cache_quant_algo from kv_cache_scheme dict
            kv_cache_scheme = config.get("kv_cache_scheme")
            if isinstance(kv_cache_scheme, dict):
                if (
                    kv_cache_scheme.get("type") == "float"
                    and kv_cache_scheme.get("num_bits") == 8
                ):
                    kv_cache_quant_algo = "FP8"
                else:
                    kv_cache_quant_algo = "auto"
            elif isinstance(kv_cache_scheme, str):
                scheme_name = kv_cache_scheme.strip().upper()
                if scheme_name in ("FP8", "FLOAT8"):
                    kv_cache_quant_algo = "FP8"
                elif scheme_name in ("FP4", "FLOAT4", "NVFP4"):
                    kv_cache_quant_algo = "NVFP4"
                else:
                    kv_cache_quant_algo = "auto"
            else:
                kv_cache_quant_algo = config.get("kv_cache_quant_algo") or "auto"

            group_size = config.get("group_size")
            # If group_size is not at top level, try to extract from config_groups
            if group_size is None:
                config_groups = config.get("config_groups", {})
                if config_groups:
                    # Get group_size from the first group's weights config
                    first_group = next(iter(config_groups.values()), {})
                    weights_config = first_group.get("weights", {})
                    group_size = weights_config.get("group_size")
            # NVFP4 (incl. NVFP4_AWQ) always uses group_size 16
            if group_size is None and quant_method and "NVFP4" in quant_method:
                group_size = 16

            exclude_modules = config.get(
                "ignore",
                config.get("modules_to_not_convert", config.get("exclude_modules", [])),
            )
        else:
            # Fall back to nested format (hf_quant_config.json - legacy format)
            try:
                quant_config = cls.get_from_keys(config, ["quantization"])
                quant_method = quant_config["quant_algo"]
                kv_cache_quant_algo = quant_config.get("kv_cache_quant_algo")
                if not kv_cache_quant_algo:
                    kv_cache_quant_algo = "auto"
                group_size = ModelOptFp4Config.common_group_size(config)
                exclude_modules = quant_config.get("exclude_modules", [])
            except (ValueError, KeyError):
                raise ValueError(
                    "Cannot find 'quant_algo' in the model's quantization config. "
                    "Expected either flat format (config.json) or nested format (hf_quant_config.json)."
                )

        if quant_method not in ["FP8", "NVFP4", "NVFP4_AWQ", "W4A16_NVFP4"]:
            raise ValueError(
                "ModelOpt currently only supports: FP8, NVFP4, NVFP4_AWQ, "
                "W4A16_NVFP4 "
                "quantizations in sglang. Please check the "
                "quantization config for your model's configuration."
            )
        is_checkpoint_nvfp4_serialized = "NVFP4" in quant_method

        if group_size is None or exclude_modules is None:
            logger.warning(
                f"group_size: {group_size},"
                f"kv_cache_quant_algo: {kv_cache_quant_algo},"
                f"exclude_modules: {exclude_modules}"
            )
            raise ValueError(
                "NVFP4 quantization requires group_size and exclude_modules "
                "specified in the quantization config"
            )
        excluded_linear_fp8_config = (
            Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
            if is_checkpoint_nvfp4_serialized
            and is_row_fp8_checkpoint(config.get("hf_config"))
            else None
        )
        quant_config = cls(
            is_checkpoint_nvfp4_serialized,
            kv_cache_quant_algo,
            group_size,
            exclude_modules,
            config.get("packed_modules_mapping"),
            is_awq="AWQ" in quant_method,
            use_per_token_activation=(False if quant_method == "W4A16_NVFP4" else None),
            excluded_linear_fp8_config=excluded_linear_fp8_config,
        )
        quant_config.is_w4a16 = quant_method == "W4A16_NVFP4"
        return quant_config

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if not self.is_checkpoint_nvfp4_serialized:
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                # Load-time quantization applies only to MoE weights.
                return UnquantizedLinearMethod()
            if isinstance(layer, FusedMoE):
                if self.is_layer_excluded(prefix):
                    return None
                return ModelOptNvFp4FusedMoEMethod(self)
            return None

        # Hybrid NVFP4-MLP + per-row FP8 attention/GDN checkpoints store
        # excluded decoder projections as per-row FP8 and run them via native
        # dynamic per-channel FP8 while keeping lm_head and vision BF16.
        if (
            self.excluded_linear_fp8_config is not None
            and isinstance(layer, LinearBase)
            and (
                is_layer_skipped(
                    prefix,
                    self.exclude_modules,
                    self.packed_modules_mapping or {},
                )
                or self.is_layer_excluded(prefix)
            )
            and (".self_attn." in prefix or ".linear_attn." in prefix)
        ):
            return Fp8LinearMethod(self.excluded_linear_fp8_config)

        return self._get_quant_method(
            layer,
            prefix,
            Linear=(
                ModelOptNvFp4A16LinearMethod
                if self.is_w4a16
                else ModelOptFp4LinearMethod
            ),
            Moe=ModelOptNvFp4FusedMoEMethod,
        )


class HybridFp8NvFp4Config(Fp8Config):
    """FP8 (linear/attention/MTP MoE) + NVFP4 (FusedMoE) hybrid quantization.

    For checkpoints like nvidia/DeepSeek-V4-Pro-NVFP4 where
    config.json:quantization_config declares quant_method=fp8 and
    moe_quant_algo=NVFP4. FusedMoE layers route through
    ModelOptNvFp4FusedMoEMethod; linear / attention layers
    delegate to the inherited Fp8Config dispatch.
    """

    def __init__(self, fp8_config: Fp8Config, nvfp4_config: ModelOptFp4Config):
        # Inherit all of fp8_config's state without re-running its
        # validation / logging (already happened at fp8_config build time).
        self.__dict__.update(fp8_config.__dict__)
        self.nvfp4_config = nvfp4_config

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            if not self.nvfp4_config.is_layer_excluded(prefix):
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4_config)
            # Fall back to MXFP4 for draft MoE layers.
            if self.is_fp4_experts:
                platform = get_platform()
                if (
                    platform.is_sm90 or platform.is_sm120
                ) and get_moe_runner_backend().is_marlin():
                    return super().get_quant_method(layer, prefix)

                from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

                # TRT-LLM's MXFP4 MoE ships SM100 cubins only. Ask this worker's
                # GPU; the platform flags describe device 0.
                capability = _worker_device_capability() if is_cuda() else (0, 0)
                if capability[0] in (9, 12):
                    from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
                        Mxfp4FlashinferCutlassMoEMethod,
                    )
                    from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
                        Mxfp4MarlinMoEMethod,
                    )

                    # CUTLASS needs 128-aligned widths (e.g. not 576 at TP4 without
                    # EP); Marlin pads its tiles. FusedMoE pads TRT-LLM-configured
                    # widths to 128 before create_weights.
                    width = layer.intermediate_size_per_partition
                    if layer.use_flashinfer_trtllm_moe:
                        width = round_up(width, 128)
                    if width % 128 != 0:
                        return Mxfp4MarlinMoEMethod(Fp8MoEMethod(self), prefix=prefix)

                    return Mxfp4FlashinferCutlassMoEMethod(
                        Fp8MoEMethod(self), prefix=prefix
                    )

                from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                    Mxfp4FlashinferTrtllmMoEMethod,
                )

                return Mxfp4FlashinferTrtllmMoEMethod(Fp8MoEMethod(self), prefix=prefix)
        return super().get_quant_method(layer, prefix)

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        super().apply_weight_name_mapper(hf_to_sglang_mapper)
        self.nvfp4_config.apply_weight_name_mapper(hf_to_sglang_mapper)


class ModelOptFp4LinearMethod(LinearMethodBase):
    """Linear method for NVFP4.
    Supports loading NVFP4 checkpoints with the following structure:

    |Tensor Name           | datatype      |  shape      |
    |----------------------------------------------------|
    |input_scale           | torch.float32 | scalar      |
    |weight                | NVFP4(SE2M1)  | [1, X, y/2] |
    |weight_scale          | FP8-E4M3      | [X, Y]      |
    |weight_scale_2        | torch.float32 | scalar      |

    The weights are quantized per block of 16 elements.
    Args: quant_config: The ModelOpt quantization config.
    """

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        self.quant_mode = (
            "w4a16"
            if (
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
                and get_fp4_gemm_runner_backend().is_flashinfer_cutedsl()
            )
            else "w4a4"
        )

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
        del input_size, output_size
        if not self.quant_config.is_checkpoint_nvfp4_serialized:
            raise ValueError(
                "NVFP4 quantization was selected, "
                " dynamic quantization is not supported."
            )

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes

        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        if input_size_per_partition % 16 != 0:
            raise ValueError(
                "Unsupported model when in features size is not multiple of 16"
            )

        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_nvfp4_serialized
            else params_dtype
        )

        weight = ModelWeightParameter(
            data=torch.empty(
                # 2 fp4 data is packed in one uint8 in the input dimension
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        input_scale = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            fill_value=1.0,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("input_scale", input_scale)

        # NVFP4_AWQ: per-input-channel activation pre-scale baked into the weights
        # offline. Length == input_size_per_partition; shards along the input dim
        # (input_dim=0) so it splits correctly on row-parallel linears.
        if self.quant_config.is_awq:
            pre_quant_scale = RowvLLMParameter(
                data=torch.ones(input_size_per_partition, dtype=params_dtype),
                input_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("pre_quant_scale", pre_quant_scale)

        weight_scale_2 = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.quant_config.group_size,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        input_scale_2 = layer.input_scale.max().to(torch.float32)
        weight_scale_2 = layer.weight_scale_2.max().to(torch.float32)

        if self.quant_mode == "w4a16":
            from flashinfer import prepare_bf16_fp4_weights

            weight, weight_scale, alpha = prepare_bf16_fp4_weights(
                layer.weight,
                swizzle_blockscale(layer.weight_scale),
                weight_scale_2.reshape(1),
                backend=get_fp4_gemm_runner_backend().get_flashinfer_backend(),
            )
            copy_or_rebind_param(layer, "weight", weight)
            copy_or_rebind_param(layer, "weight_scale_interleaved", weight_scale)
            copy_or_rebind_param(layer, "alpha", alpha)
            return
        elif self.quant_mode != "w4a4":
            raise ValueError(f"Unsupported FP4 GEMM quant mode: {self.quant_mode}")

        # alpha / input_scale_inv stay as scalar Parameters. Aliasing them into
        # the [N_partitions] source slot breaks fused-QKV linears whose
        # downstream kernels assume scalar input scale.
        copy_or_rebind_param(
            layer, "alpha", (input_scale_2 * weight_scale_2).to(torch.float32)
        )
        copy_or_rebind_param(
            layer, "input_scale_inv", (1 / input_scale_2).to(torch.float32)
        )

        # Store original output size before any padding
        layer.output_size_per_partition = layer.weight.shape[0]

        if get_fp4_gemm_runner_backend().is_marlin():
            if self.quant_config.group_size != 16:
                raise ValueError(
                    f"NVFP4 Marlin requires group_size=16, got {self.quant_config.group_size}."
                )
            copy_or_rebind_param(layer, "input_global_scale", input_scale_2)
            copy_or_rebind_param(layer, "weight_global_scale", weight_scale_2)
            layer.quant_config = self.quant_config
            prepare_nvfp4_layer_for_marlin(layer)
            layer.weights_padding_cols = 0
            return

        if not get_platform().is_blackwell:
            raise ValueError(
                "ModelOpt NVFP4 native dense GEMM backends require SM100+. "
                "Use --fp4-gemm-backend marlin on SM80-SM90."
            )

        if get_fp4_gemm_runner_backend().is_flashinfer_trtllm():
            # FlashInfer TRTLLM FP4 GEMM requires a different weight layout.
            # FlashInfer provides nvfp4_quantize to quantize + shuffle the
            # layout but we use our own quantization so we have to call
            # shuffles ourselves.
            #
            # Alignment requirements:
            #   - shuffle_matrix_a: weight.shape[0] (N) % 32 == 0
            #   - shuffle_matrix_sf_a: scale.shape[0] (N) % 128 == 0, scale.shape[1] (K/16) % 4 == 0
            # We pad N to multiple of 128 and K/16 to multiple of 4.
            from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

            # Pad weight N dimension to 128
            weight, _ = pad_nvfp4_weight(
                layer.weight.data, n_alignment=128, k_alignment=0
            )
            # Pad scale N dimension to match weight
            scale = layer.weight_scale
            if scale.shape[0] != weight.shape[0]:
                pad_n = weight.shape[0] - scale.shape[0]
                scale = torch.nn.functional.pad(scale, (0, 0, 0, pad_n))

            # Pad K dimension: scale K/16 must be multiple of 4
            scale_k = scale.shape[1]  # K/16
            weights_padding_cols = 0
            if scale_k % 4 != 0:
                padded_scale_k = round_up_to_multiple(scale_k, 4)
                pad_scale_k = padded_scale_k - scale_k
                # Pad scale K/16 dimension
                scale = torch.nn.functional.pad(scale, (0, pad_scale_k, 0, 0))
                # Pad weight K/2 dimension correspondingly (K/2 = K/16 * 8)
                pad_weight_k = pad_scale_k * 8
                weight = torch.nn.functional.pad(weight, (0, pad_weight_k, 0, 0))
                # Store K padding for activation padding in apply()
                weights_padding_cols = pad_weight_k

            # Shuffle for TRTLLM layout
            epilogue_tile_m = 128
            shuffled_scale_shape = scale.shape
            weight = shuffle_matrix_a(weight.view(torch.uint8), epilogue_tile_m)
            scale = (
                shuffle_matrix_sf_a(scale.view(torch.uint8), epilogue_tile_m)
                .reshape(shuffled_scale_shape)
                .view(torch.float8_e4m3fn)
            )

            alias_or_bind_derived_param(
                layer, "weight_scale", "weight_scale_interleaved", scale
            )
            copy_or_rebind_param(layer, "weight", weight)
            layer.weights_padding_cols = weights_padding_cols
            return

        # Pad weights for CUTLASS/FlashInfer kernel alignment (K and N divisible by 32)
        weight, weights_padding_cols = pad_nvfp4_weight(layer.weight.data)
        layer.weights_padding_cols = weights_padding_cols
        copy_or_rebind_param(layer, "weight", weight)

        # Pad and blockwise interleave weight_scale
        scales = layer.weight_scale
        scale_ndim = scales.ndim
        if scale_ndim == 2:
            scales = scales.unsqueeze(0)
        assert scales.ndim == 3
        B, M, K = scales.shape
        M_padded = round_up_to_multiple(M, 128)
        K_padded = round_up_to_multiple(K, 4)
        padded_scales = torch.zeros((B, M_padded, K_padded), dtype=scales.dtype)
        padded_scales[:B, :M, :K] = scales

        # Snapshot the raw (pre-swizzle) scale BEFORE alias_or_bind_derived_param
        # overwrites layer.weight_scale.data in-place via .copy_() on the broadcast
        # path. Without this, the swiglu side-channel below would read the swizzled
        # bytes when it later re-reads layer.weight_scale.
        raw_scale_snapshot = (
            (scales.squeeze(0) if scale_ndim == 2 else scales).detach().clone()
        )

        batches, rows, cols = padded_scales.shape
        assert rows % 128 == 0
        assert cols % 4 == 0
        padded_scales = padded_scales.reshape(batches, rows // 128, 4, 32, cols // 4, 4)
        padded_scales = padded_scales.permute((0, 1, 4, 3, 2, 5))
        padded_scales = padded_scales.contiguous().cuda()
        padded_scales = (
            padded_scales.reshape(M_padded, K_padded)
            if scale_ndim == 2
            else padded_scales.reshape(B, M_padded, K_padded)
        )
        alias_or_bind_derived_param(
            layer, "weight_scale", "weight_scale_interleaved", padded_scales
        )

        if getattr(layer, "_interleave_for_swiglu_fusion", False):
            from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
                interleave_linear_and_gate,
                swizzle_blockscale_2d,
            )

            w = layer.weight.data
            assert weights_padding_cols == 0, (
                "_interleave_for_swiglu_fusion does not support K-padded weights; "
                f"got weights_padding_cols={weights_padding_cols}."
            )
            assert raw_scale_snapshot.shape[0] == w.shape[0], (
                "_interleave_for_swiglu_fusion requires no N-padding; "
                f"raw_scale rows={raw_scale_snapshot.shape[0]} vs weight rows={w.shape[0]}."
            )
            assert w.shape[0] % 128 == 0, (
                "_interleave_for_swiglu_fusion requires N % 128 == 0 (group_size=64 "
                f"with gate+up halves); got N={w.shape[0]}."
            )

            gate_w, up_w = w.chunk(2, dim=0)
            w_swiglu = interleave_linear_and_gate(
                torch.cat((up_w, gate_w), dim=0), group_size=64, dim=0
            )

            gate_s, up_s = raw_scale_snapshot.chunk(2, dim=0)
            w_scale_swiglu = swizzle_blockscale_2d(
                interleave_linear_and_gate(
                    torch.cat((up_s, gate_s), dim=0), group_size=64, dim=0
                )
            )

            layer.weight_swiglu_interleaved = w_swiglu
            layer.weight_scale_swiglu_interleaved = w_scale_swiglu

            # Keep the Parameter objects alive so weight reload can refill
            # them and re-run this hook; free their storage in the meantime.
            layer.weight.data = torch.empty(
                0, dtype=layer.weight.dtype, device=layer.weight.device
            )
            layer.weight_scale_interleaved.data = torch.empty(
                0,
                dtype=layer.weight_scale_interleaved.dtype,
                device=layer.weight_scale_interleaved.device,
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if get_fp4_gemm_runner_backend().is_marlin():
            if self.quant_config.is_awq:
                x = x * layer.pre_quant_scale
            return apply_fp4_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                weight_global_scale=layer.weight_global_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )

        if self.quant_mode == "w4a4":
            # `_accepts_prequantized_fp4` is the explicit opt-in so an accidental
            # tuple from unrelated code can't silently bypass quantization.
            if getattr(layer, "_accepts_prequantized_fp4", False) and isinstance(
                x, tuple
            ):
                x_fp4, x_scale_interleaved = x
                x_m = x_fp4.shape[0]
                output_dtype = layer.params_dtype
            else:
                # NVFP4_AWQ: apply the per-input-channel pre_quant_scale.
                if self.quant_config.is_awq:
                    x = x * layer.pre_quant_scale
                x_fp4, x_scale_interleaved = fp4_quantize(x, layer.input_scale_inv)
                x_m, _ = x.shape
                output_dtype = x.dtype

            output_size = layer.output_size_per_partition
            w_n, _ = layer.weight.shape
            output_shape = [x_m, output_size]

            assert x_fp4.dtype == torch.uint8
            assert layer.weight.dtype == torch.uint8
            assert layer.weight_scale_interleaved.dtype == torch.float8_e4m3fn
            assert layer.alpha.dtype == torch.float32

            # Pad activations to match weight K-dimension padding
            weights_padding_cols = getattr(layer, "weights_padding_cols", 0)
            x_fp4 = pad_nvfp4_activation_for_cutlass(x_fp4, weights_padding_cols)

            w = layer.weight
            w_scale_interleaved = layer.weight_scale_interleaved
            if enable_flashinfer_fp4_gemm:
                w = layer.weight.T
                w_scale_interleaved = layer.weight_scale_interleaved.T

            out = fp4_gemm(
                x_fp4,
                w,
                x_scale_interleaved,
                w_scale_interleaved,
                layer.alpha,
                output_dtype,
                w_n,
            )

            # Slice output to remove N-dimension padding
            out = slice_nvfp4_output(out, output_size)

            if bias is not None:
                out = out + bias
            return out.view(*output_shape)
        elif self.quant_mode == "w4a16":
            if self.quant_config.is_awq:
                x = x * layer.pre_quant_scale
            out = fp4_gemm(
                x.reshape(-1, x.shape[-1]),
                layer.weight,
                None,
                layer.weight_scale_interleaved,
                layer.alpha,
                torch.bfloat16,
                layer.output_size_per_partition,
                self.quant_mode,
            )
            if bias is not None:
                out = out + bias
            return out.view(*x.shape[:-1], layer.output_size_per_partition)
        else:
            raise ValueError(f"Unsupported FP4 GEMM quant mode: {self.quant_mode}")


def deinterleave_w13(weight: torch.Tensor, *, up_first: bool = False) -> torch.Tensor:
    """De-interleave a checkpoint ``[g0,u0,g1,u1,...]`` fused gate/up tensor.

    Default returns the block layout ``[gate...; up...]`` (gate half first), which
    the CUTLASS NVFP4 prep expects. With ``up_first=True`` it returns
    ``[up...; gate...]``, the layout the FlashInfer TRT-LLM FP4 prep + kernel
    expect (the kernel applies the up/gate GEMM1 scales to the first/second halves
    on that assumption). Operates on the row dim (-2), so it covers both the packed
    weight and its block scale.
    """
    assert weight.shape[-2] % 2 == 0
    grouped = weight.reshape(
        *weight.shape[:-2], weight.shape[-2] // 2, 2, weight.shape[-1]
    )
    if up_first:
        # Flip each [gate, up] pair to [up, gate] before the block transpose.
        grouped = grouped.flip(-2)
    return grouped.transpose(-3, -2).reshape_as(weight).contiguous()


_HUMMING_NVFP4_A16_COMPUTE_CONFIG = '{"use_f16_accum":false,"gemm_type":"dense"}'
_HUMMING_NVFP4_RAW_LOAD_FORMATS = frozenset(
    {
        "auto",
        "pt",
        "safetensors",
        "npcache",
        "fastsafetensors",
        "instanttensor",
        "runai_streamer",
        "dummy",
    }
)


def _humming_nvfp4_a16_gemm_fake(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    locks: torch.Tensor,
    layer_config: str,
    compute_config: str,
    out_features: int,
) -> torch.Tensor:
    del weight, weight_scale, weight_scale_2, locks, layer_config, compute_config
    return inputs.new_empty((inputs.shape[0], out_features))


@register_custom_op(mutates_args=["locks"], fake_impl=_humming_nvfp4_a16_gemm_fake)
def _humming_nvfp4_a16_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    locks: torch.Tensor,
    layer_config: str,
    compute_config: str,
    out_features: int,
) -> torch.Tensor:
    from humming import ops as humming_ops

    if not inputs.is_contiguous() or inputs.data_ptr() % 16 != 0:
        inputs = inputs.clone(memory_format=torch.contiguous_format)
    out = humming_ops.humming_gemm(
        layer_config=layer_config,
        compute_config=compute_config,
        inputs=inputs,
        weight=weight,
        weight_scale=weight_scale,
        weight_scale_2=weight_scale_2,
        locks=locks,
    )
    if out.size(-1) != out_features:
        out = out[:, :out_features].contiguous()
    return out


def _dense_tensor(tensor: torch.Tensor) -> torch.Tensor:
    expected_stride = torch.empty(tensor.shape, device="meta").stride()
    if (
        tensor.stride() != expected_stride
        or tensor.storage_offset() != 0
        or tensor.untyped_storage().nbytes() != tensor.nbytes
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _can_use_humming_nvfp4_a16(
    layer: torch.nn.Module, quant_config: ModelOptFp4Config
) -> bool:
    platform = get_platform()
    if (
        not platform.is_sm120
        or platform.device_sm not in (120, 121)
        or not layer.weight.is_cuda
        or quant_config.is_awq
        or layer.params_dtype not in (torch.float16, torch.bfloat16)
        or layer.input_size_per_partition % 128 != 0
        or layer.output_size_per_partition % 8 != 0
        or is_batch_invariant_mode_enabled()
    ):
        return False

    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("model")
        and ctx.is_config_namespace_published("parallel")
    ):
        return False
    if (
        platform.device_sm == 121
        and process_model_config().hf_config.model_type != "muse_glimmer"
    ):
        return False
    if get_parallel().pp_size != 1:
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    model = get_model()
    if (
        model.load_format not in _HUMMING_NVFP4_RAW_LOAD_FORMATS
        or model.weight_cache_mode != "off"
        or model.remote_instance_weight_loader_start_seed_via_transfer_engine
        or model.checkpoint_engine_wait_weights_before_ready
        or bool(model.custom_weight_loader)
    ):
        return False
    if ctx.is_config_namespace_published("lora"):
        lora = get_lora()
        if lora.enable_lora or lora.lora_paths:
            return False
    if ctx.is_config_namespace_published("spec") and get_spec().uno_lora_path:
        return False
    return True


def _prepare_humming_nvfp4_a16(layer: torch.nn.Module) -> None:
    from humming.layer import HummingInputSchema, HummingMethod
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    device = layer.weight.device
    tensors = {
        "weight": layer.weight.data,
        "weight_scale": layer.weight_scale.data,
        "weight_scale_2": layer.weight_scale_2.data,
    }
    with torch.cuda.device(device):
        weight_schema, tensors = ModeloptNvfp4WeightSchema().convert_humming(
            tensors=tensors,
            shape_n_stacks=list(layer.logical_widths),
            shape_k_stacks=[layer.input_size_per_partition],
            param_dtype=layer.params_dtype,
        )
        tensors = {name: _dense_tensor(tensor) for name, tensor in tensors.items()}

        HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=layer.output_size_per_partition,
            shape_k=layer.input_size_per_partition,
            weight_schema=weight_schema,
            input_schema=HummingInputSchema(),
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=False,
            torch_dtype=layer.params_dtype,
        )
        for name in ("weight", "weight_scale", "weight_scale_2"):
            if name in layer._parameters:
                delattr(layer, name)
        for name, tensor in tensors.items():
            layer.register_parameter(
                name, torch.nn.Parameter(tensor, requires_grad=False)
            )

        sms = torch.cuda.get_device_properties(device).multi_processor_count
        layer.register_buffer(
            "locks",
            torch.zeros(max(2048, sms * 8), dtype=torch.int32, device=device),
            persistent=False,
        )
        layer._weight_checker_ignored_buffers = ("locks",)

        HummingMethod.transform_humming_layer(layer)
        for name, param in layer.named_parameters(recurse=False):
            if name != "bias":
                param.data = _dense_tensor(param.data)

    layer._humming_layer_config = layer.humming_metas[""].to_str()
    layer._humming_compute_config = _HUMMING_NVFP4_A16_COMPUTE_CONFIG
    layer._weight_export_error = (
        "Weight export is not supported for Humming-repacked W4A16 NVFP4 linear layers."
    )
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported for Humming-repacked "
        "W4A16 NVFP4 linear layers."
    )


def _prepare_context_kv(layer: torch.nn.Module, width: int) -> None:
    # Repack from the original rows. The packed format interleaves Q with
    # KV, and different draft layers can have different tensor scales.
    kv = torch.nn.Module()
    kv.input_size_per_partition = layer.input_size_per_partition
    kv.output_size_per_partition = width
    kv.logical_widths = [width]
    kv.params_dtype = layer.params_dtype
    kv.weight = Parameter(layer.weight[-width:], requires_grad=False)
    kv.weight_scale = Parameter(layer.weight_scale[-width:], requires_grad=False)
    kv.weight_scale_2 = Parameter(layer.weight_scale_2[-1:], requires_grad=False)
    _prepare_humming_nvfp4_a16(kv)
    for name, param in list(kv.named_parameters(recurse=False)):
        delattr(kv, name)
        kv.register_buffer(name, param.detach(), persistent=False)
    layer.context_kv_proj = kv


class ModelOptNvFp4A16LinearMethod(LinearMethodBase):
    """Linear method for ModelOpt NVFP4A16 checkpoints.

    Loads packed NVFP4 weights with fp16/bf16 activations. ModelOpt may still
    provide input_scale tensors for fused loader compatibility; they are
    consumed during loading and discarded before runtime.
    """

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config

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
        del input_size, output_size
        if not self.quant_config.is_checkpoint_nvfp4_serialized:
            raise ValueError(
                "W4A16_NVFP4 quantization was selected, "
                "dynamic quantization is not supported."
            )

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        layer._humming_layer_config = None
        layer._humming_compute_config = None

        if input_size_per_partition % 16 != 0:
            raise ValueError(
                "Unsupported model when input feature size is not a multiple of 16"
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale_2 = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.quant_config.group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        # Some ModelOpt checkpoints may still include input_scale entries in
        # fused-loader paths. NVFP4A16 does not use them, but registering the
        # placeholder lets the generic loader consume those tensors harmlessly.
        input_scale = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("input_scale", input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(layer, "input_scale"):
            del layer.input_scale

        if self.quant_config.group_size != 16:
            raise ValueError(
                f"NVFP4A16 requires group_size=16, got {self.quant_config.group_size}."
            )

        scales = layer.weight_scale_2
        scales_1d = scales.reshape(-1)
        equal_scales = scales_1d.numel() > 0 and bool(
            torch.equal(scales_1d, scales_1d[0].expand_as(scales_1d))
        )
        layer.quant_config = self.quant_config

        if equal_scales and _can_use_humming_nvfp4_a16(layer, self.quant_config):
            from sglang.srt.layers.linear import QKVParallelLinear

            if (
                isinstance(layer, QKVParallelLinear)
                and 0 < layer.context_kv_width < layer.output_size_per_partition
                and layer.context_kv_width % 8 == 0
            ):
                _prepare_context_kv(layer, layer.context_kv_width)
            _prepare_humming_nvfp4_a16(layer)
            return

        if not equal_scales:
            logger.warning(
                "In NVFP4A16 linear, weight_scale_2 differs across fused "
                "parallel layers. Accuracy may be degraded."
            )

        copy_or_rebind_param(
            layer,
            "weight_global_scale",
            scales.max().to(torch.float32),
        )
        del layer.weight_scale_2
        layer._humming_layer_config = None
        layer._humming_compute_config = None
        prepare_nvfp4_layer_for_marlin(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer._humming_compute_config is not None:
            out_shape = (*x.shape[:-1], layer.output_size_per_partition)
            if x.numel() == 0:
                return x.new_empty(out_shape)
            out = _humming_nvfp4_a16_gemm(
                x.reshape(-1, x.shape[-1]),
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                layer.locks,
                layer._humming_layer_config,
                layer._humming_compute_config,
                layer.output_size_per_partition,
            )
            if bias is not None:
                out.add_(bias)
            return out.reshape(out_shape)

        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


def _input_scale_to_local_experts(
    input_scale: torch.Tensor,
    num_local_experts: int,
    num_experts: int,
    moe_ep_rank: int,
) -> torch.Tensor:
    """Normalize a checkpoint input scale to this rank's local experts.

    Checkpoints may store the activation scale as a scalar, a per-local-expert
    vector, or a global per-expert vector; return a (num_local_experts,) vector.
    """
    input_scale = input_scale.detach().to(torch.float32)
    if input_scale.dim() == 0:
        return input_scale.expand(num_local_experts).contiguous()
    if input_scale.shape == (num_local_experts,):
        return input_scale.contiguous()
    if input_scale.shape == (num_experts,):
        start = moe_ep_rank * num_local_experts
        return input_scale[start : start + num_local_experts].contiguous()
    raise ValueError(
        f"input scale must be scalar, ({num_local_experts},), or "
        f"({num_experts},); got {tuple(input_scale.shape)}"
    )


def _compute_gemm1_alphas(
    w13_weight_scale_2: torch.Tensor,
    w13_input_scale: torch.Tensor,
    is_gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GEMM1 weight x input alphas for the gate (w1) and up (w3) halves of w13.

    w13 fuses the gate and up projections, which may carry separate NVFP4 weight
    scales stored as [num_experts, 2] (col 0 = gate, col 1 = up). A 1-D (or
    [num_experts, 1]) scale, and any non-gated layer, shares one scale across
    both halves; the col-1 read is guarded so those cases stay in bounds.

    Returns (g1_alphas, g1_alphas_up), equal for a shared scale. Single-alpha
    backends use g1_alphas; the TRT-LLM path also uses g1_alphas_up.
    """
    if is_gated and w13_weight_scale_2.dim() == 2 and w13_weight_scale_2.shape[1] >= 2:
        gate_scale = w13_weight_scale_2[:, 0]
        up_scale = w13_weight_scale_2[:, 1]
    else:
        gate_scale = w13_weight_scale_2.reshape(w13_weight_scale_2.shape[0])
        up_scale = gate_scale
    g1_alphas = (w13_input_scale * gate_scale).to(torch.float32)
    g1_alphas_up = (w13_input_scale * up_scale).to(torch.float32)
    return g1_alphas, g1_alphas_up


_w13_scale_fold_warned = False


def _share_w13_scale(
    layer: torch.nn.Module,
    gate_scale: torch.Tensor,
    up_scale: torch.Tensor,
    *,
    up_first: bool,
) -> torch.Tensor:
    """Fold w13's halves onto one per-expert scale, the larger of
    ``gate_scale`` and ``up_scale``, and return it.

    The smaller half's E4M3 block scales absorb the ratio, which is below 1,
    so none overflows; each takes one more E4M3 rounding, keeps fewer bits
    below E4M3's normal range, and rounds to zero below its smallest subnormal.
    An expert whose two scales are equal, zero included, keeps its block
    scales. ``up_first``: w3's block-scale rows come first.
    """
    global _w13_scale_fold_warned
    shared = torch.maximum(gate_scale, up_scale)
    untied = gate_scale != up_scale
    layer._w13_scales_folded = bool(untied.any())
    if not layer._w13_scales_folded:
        return shared
    experts = untied.nonzero().squeeze(1)
    # Index of the smaller half in each untied expert's block-scale rows.
    small = ((up_scale[experts] < gate_scale[experts]) ^ up_first).long()
    ratios = torch.minimum(gate_scale, up_scale)[experts] / shared[experts]
    if not _w13_scale_fold_warned:
        _w13_scale_fold_warned = True
        smallest = (torch.minimum(gate_scale, up_scale) / shared)[untied].min()
        logger.warning(
            "w1 and w3 scales differ in %d of this rank's %d experts (the smaller "
            "down to %.3g of the larger); they are folded onto one GEMM1 scale, "
            "so the smaller half's E4M3 block scales absorb the ratio.",
            int(untied.sum()),
            untied.numel(),
            smallest.item(),
        )
    # Only the smaller halves change, so only they are copied.
    block_scales = layer.w13_weight_scale.data.unflatten(1, (2, -1))
    folded = block_scales[experts, small].float() * ratios[:, None, None]
    block_scales[experts, small] = folded.to(block_scales.dtype)
    return shared


def _worker_device_capability() -> Tuple[int, int]:
    # The GPU this worker runs on, which is not device 0 under --base-gpu-id.
    return get_device_capability(torch.cuda.current_device())


def _worker_is_blackwell(capability: Tuple[int, int]) -> bool:
    # get_platform().is_blackwell asks the same of device 0.
    return capability[0] in (10, 11, 12) and get_cuda_version() >= (12, 8)


def _keeps_w4a16_activations(backend: MoeRunnerBackend) -> bool:
    """Whether ``backend`` keeps W4A16 NVFP4 MoE layers' 16-bit activations."""
    if backend.is_marlin() or backend.is_lora_marlin():
        return True
    if backend == MoeRunnerBackend.LORA_CUTEDSL:
        # Its W4A16 provider takes these layers (lora/moe/families.py).
        return True
    if not envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
        return False
    # The CuTe DSL masked GEMM behind DeepEP has no W4A16 path.
    return backend.is_flashinfer_megamoe() or (
        backend.is_flashinfer_cutedsl() and not get_moe_a2a_backend().is_deepep()
    )


def _check_implicit_cutlass_gated_rows(intermediate_size_per_partition: int) -> None:
    # swizzle_blockscale pads the 2 x I gate/up rows to a multiple of 128, and
    # CUTLASS weight prep cannot pad a gated layer's halves separately.
    if intermediate_size_per_partition % 64 != 0:
        raise ValueError(
            "NVFP4 MoE layers run on flashinfer_cutlass here without "
            "flashinfer_cutlass being passed for this model (--moe-runner-backend, "
            "or --speculative-moe-runner-backend for a draft model), and it needs "
            "each rank's gate/up rows to be a multiple of 128, so an intermediate "
            "size per rank that is a multiple of 64, not "
            f"{intermediate_size_per_partition}. Padding gated layers for "
            "FlashInfer CUTLASS is a pending fix; until it lands, choose a tensor "
            "parallel size, or an expert parallel size equal to it, that gives a "
            "per-rank intermediate size that is a multiple of 64."
        )


class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):
    """
       MoE Method for FP4 Quantization with Blockscales and PerTensorScales
    Args:
        quant_config: NVFP4 Quant Config
    """

    _bi_state = None

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        moe_runner_backend = get_moe_runner_backend()
        capability = _worker_device_capability() if is_cuda() else None
        if capability is not None and (
            moe_runner_backend.is_auto() or moe_runner_backend.is_lora()
        ):
            use_marlin_fallback = (8, 0) <= capability < (10, 0)
        else:
            use_marlin_fallback = moe_runner_backend.is_marlin()
        is_blackwell = (
            get_platform().is_blackwell
            if capability is None
            else _worker_is_blackwell(capability)
        )
        if not is_blackwell and not use_marlin_fallback:
            raise ValueError(
                "Current platform does not support NVFP4"
                " quantization with the selected MoE backend. Please use "
                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."
            )
        # Weight prep and the runner both follow this one resolution of auto.
        self._moe_runner_backend = self._resolve_moe_runner_backend(moe_runner_backend)
        # A CUTLASS backend the user did not pick for this model, target or
        # draft (auto, the modelopt_fp4 default on SM110/SM120, a model
        # default), must not take layers it cannot run yet.
        self._implicit_cutlass = (
            self._moe_runner_backend.is_flashinfer_cutlass()
            and not is_moe_runner_backend_explicit(backend=self._moe_runner_backend)
        )
        self.enable_flashinfer_trtllm_moe = (
            self._moe_runner_backend.is_flashinfer_trtllm()
            or self._moe_runner_backend.is_flashinfer_trtllm_routed()
        )
        # MegaMoE consumes canonical W13 directly, regardless of the nominal
        # runner.
        self.use_flashinfer_trtllm_weight_layout = (
            self.enable_flashinfer_trtllm_moe and not get_moe_a2a_backend().is_megamoe()
        )
        self._cache_permute_indices = {}
        self._bi_state = None

    def _resolve_moe_runner_backend(
        self, moe_runner_backend: MoeRunnerBackend
    ) -> MoeRunnerBackend:
        """The explicit backend, or what ``auto`` means on this worker's GPU for
        W4A4 and W4A16 layers alike: Marlin on SM80 to SM99, TRT-LLM on
        SM100-family GPUs and FlashInfer CUTLASS on SM11x and SM12x.
        Layers that an unrequested CUTLASS cannot run yet stop at load."""
        backend = moe_runner_backend
        if backend.is_auto():
            capability = _worker_device_capability() if is_cuda() else (0, 0)
            backend = MoeRunnerBackend.FLASHINFER_TRTLLM
            if (8, 0) <= capability < (10, 0):
                backend = MoeRunnerBackend.MARLIN
            elif capability[0] in (11, 12):
                parallel = get_parallel()
                ep, tp = parallel.moe_ep_size, parallel.tp_size
                # moe_hook.py asserts the same for an explicit flashinfer_cutlass.
                if ep not in (1, tp):
                    raise ValueError(
                        f"Under auto, NVFP4 MoE layers on SM{capability[0]}"
                        f"{capability[1]} run on flashinfer_cutlass, which needs an "
                        f"expert parallel size of 1 or {tp} (the tensor parallel "
                        f"size), not {ep}. Pass --moe-runner-backend marlin, and "
                        "--speculative-moe-runner-backend marlin too if it was passed."
                    )
                backend = MoeRunnerBackend.FLASHINFER_CUTLASS
            logger.info_once(f"ModelOpt NVFP4 MoE: auto uses {backend.value}")
        if self.quant_config.is_w4a16 and not _keeps_w4a16_activations(backend):
            logger.warning_once(
                f"The {backend.value} MoE runner quantizes the activations of "
                "W4A16_NVFP4 MoE layers to FP4. marlin keeps them 16-bit, as do "
                "flashinfer_cutedsl (no DeepEP) and MegaMoE on SM100-family GPUs "
                "with SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1."
            )
        return backend

    @property
    def enable_flashinfer_cutlass_moe(self) -> bool:
        """Whether this layer runs FlashInfer CUTLASS (its resolved backend)."""
        return self._moe_runner_backend.is_flashinfer_cutlass()

    @property
    def enable_flashinfer_cutedsl_moe(self) -> bool:
        """Whether this layer runs FlashInfer CuteDSL (its resolved backend)."""
        return self._moe_runner_backend.is_flashinfer_cutedsl()

    # ----- CuteDSL v1 vs v2 path helpers -----
    #
    # "v1": cutedsl + deepep low-latency.
    #   - MoeRunner fused func calls flashinfer_cutedsl_moe_masked
    #     (grouped_gemm_nt_masked).
    #   - Expects W13 in default [Gate, Up] order, NOT interleaved.
    #   - Uses swizzled blockscales directly (w13_blockscale_swizzled).
    #
    # "v2" (standard): cutedsl + none/flashinfer a2a.
    #   - MoeRunner fused func calls CuteDslMoEWrapper kernels.
    #   - Expects W13 in [Up, Gate] order, interleaved in 16-row chunks for
    #     Blackwell swap-AB, or 64-row chunks for the legacy layout.
    #   - Uses MMA-layout blockscales (w13_blockscale_mma).

    @property
    def _is_cutedsl_v1_deepep(self) -> bool:
        """CuteDSL v1 + DeepEP low-latency path (masked grouped GEMM)."""
        return self.enable_flashinfer_cutedsl_moe and get_moe_a2a_backend().is_deepep()

    @property
    def _is_cutedsl_v2_standard(self) -> bool:
        """CuteDSL v2 standard path (a2a=none or flashinfer, uses CuteDslMoEWrapper)."""
        return self.enable_flashinfer_cutedsl_moe and not self._is_cutedsl_v1_deepep

    def prepare_weight_loader(self, layer, weight_loader):
        if self.quant_config.is_checkpoint_nvfp4_serialized:
            return weight_loader
        from sglang.srt.layers.quantization.nvfp4_online import (
            make_nvfp4_online_weight_loader,
        )

        return make_nvfp4_online_weight_loader(
            layer=layer,
            original_weight_loader=weight_loader,
        )

    def _uses_serialized_fp8_source(self) -> bool:
        # nvfp4_online overrides this for serialized FP8 source weights.
        return False

    def _trtllm_hidden_alignment(self, layer) -> int:
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            trtllm_nvfp4_hidden_alignment,
        )

        return trtllm_nvfp4_hidden_alignment(
            use_per_token_activation=self.quant_config.use_per_token_activation,
            is_gated=layer.moe_runner_config.is_gated,
        )

    def _align_fp4_moe_weights_for_flashinfer_trtllm(self, layer) -> None:
        """Align TRT-LLM weights, allowing model-specific storage layouts."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            align_fp4_moe_weights_for_flashinfer_trtllm,
        )

        align_fp4_moe_weights_for_flashinfer_trtllm(
            layer, hidden_alignment=self._trtllm_hidden_alignment(layer)
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.enable_flashinfer_trtllm_moe:
            alignment = (
                64
                if layer.moe_runner_config.is_gated
                and self.use_flashinfer_trtllm_weight_layout
                else 128
            )
            intermediate_size_per_partition = round_up(
                intermediate_size_per_partition, alignment
            )
            layer.moe_runner_config.intermediate_size_per_partition = (
                intermediate_size_per_partition
            )
        if (
            self.quant_config.use_per_token_activation
            and self.enable_flashinfer_cutlass_moe
        ):
            # Weight prep sets the activation scales to ones for per-token
            # scaling, which flashinfer_cutlass would apply as static scales.
            raise ValueError(
                "flashinfer_cutlass does not support per-token NVFP4 activation "
                "scales; unset SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION."
            )
        if self._implicit_cutlass and layer.moe_runner_config.is_gated:
            _check_implicit_cutlass_gated_rows(intermediate_size_per_partition)
        # TODO(ch-wan): check if this is needed
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config

        weight_dtype = torch.uint8
        weight_scale_dtype = torch.float8_e4m3fn
        weight_loader = self.prepare_weight_loader(
            layer, extra_weight_attrs.get("weight_loader")
        )
        moe_runner_backend = self._moe_runner_backend
        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                make_nvfp4_megamoe_weight_loader,
            )

            weight_loader = make_nvfp4_megamoe_weight_loader(layer, weight_loader)
        # GEMM 1
        num_shards = 2 if layer.moe_runner_config.is_gated else 1

        w13_weight = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                # 2 fp4 items are packed in the input dimension
                hidden_size // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        # GEMM 2
        w2_weight = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                # 2 fp4 items are packed in the input dimension
                intermediate_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                hidden_size // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        # Weight prep binds the swizzled scales for every backend that reads
        # them; only an offloader, which registers them by name, needs them now.
        skip_swizzled_blockscales = (
            isinstance(get_offloader(), NoopOffloader)
            or self.enable_flashinfer_trtllm_moe
            or moe_runner_backend.is_flashinfer_megamoe()
            or moe_runner_backend.is_flashinfer_cutedsl()
            or moe_runner_backend.is_marlin()
            or moe_runner_backend.is_lora()
        )
        if skip_swizzled_blockscales:
            layer.w13_blockscale_swizzled = None
        else:
            layer.w13_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False
            )

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                intermediate_size_per_partition // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        if skip_swizzled_blockscales:
            layer.w2_blockscale_swizzled = None
        else:
            layer.w2_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w2_weight_scale), requires_grad=False
            )

        w13_weight_scale_shape = (
            (layer.num_local_experts, 2)
            if layer.moe_runner_config.is_gated
            else (layer.num_local_experts,)
        )
        w13_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(w13_weight_scale_shape, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale_2", w13_weight_scale_2)

        w2_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(layer.num_local_experts, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale_2", w2_weight_scale_2)

        if self._uses_serialized_fp8_source():
            # FP8 checkpoints usually store expert scales as weight_scale_inv.
            # Online NVFP4 consumes them in the loader and writes the generated
            # NVFP4 scales into w*_weight_scale / w*_weight_scale_2 instead.
            w13_source_weight_scale_inv = PerTensorScaleParameter(
                data=torch.empty(0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter(
                "w13_weight_scale_inv", w13_source_weight_scale_inv
            )
            w2_source_weight_scale_inv = PerTensorScaleParameter(
                data=torch.empty(0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter("w2_weight_scale_inv", w2_source_weight_scale_inv)

        is_nvfp4_online = self.quant_config.get_name() == "nvfp4_online"
        # nvfp4_online installs per-token activation scales after loading;
        # per-tensor paths default to 1.0 here.
        input_scale_fill = 1.0 if not is_nvfp4_online else None
        w13_input_scale = _make_per_tensor_scale_parameter(
            (layer.num_experts, num_shards),
            weight_loader=weight_loader,
            fill_value=input_scale_fill,
        )
        w13_input_scale._sglang_require_global_experts = True
        layer.register_parameter("w13_input_scale", w13_input_scale)

        w2_input_scale = _make_per_tensor_scale_parameter(
            (layer.num_experts,),
            weight_loader=weight_loader,
            fill_value=input_scale_fill,
        )
        w2_input_scale._sglang_require_global_experts = True
        layer.register_parameter("w2_input_scale", w2_input_scale)
        # Set when weight prep rescaled w13's E4M3 block scales in place.
        layer._w13_scales_folded = False

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if self._bi_state is not None:
            self._bi_state.restore_before_loading(layer, self.moe_runner_config)
            return
        # The fold's E4M3 rounding has no inverse, so its blocks stay folded.
        if getattr(layer, "_w13_scales_folded", False):
            logger.warning_once(
                "w1 and w3 global scales differ, so weight prep rescaled w13's "
                "block scales in place and cannot restore them before a weight "
                "update: experts the update does not rewrite are folded twice. "
                "Update every expert tensor."
            )

    def _build_mega_moe_weights(self, layer: torch.nn.Module) -> None:
        assert not self.use_flashinfer_trtllm_weight_layout, (
            "MegaMoE NVFP4 weights must use canonical W13 layout"
        )
        # Activations are quantized per token at dispatch, so w13_input_scale
        # is not used.
        import deep_gemm
        from deep_gemm.utils.math import transform_ue4m3_sf_into_required_layout

        from sglang.srt.layers.moe.mega_moe import check_mega_moe_shapes

        assert layer.moe_runner_config.is_gated, "MegaMoE NVFP4 needs a gated MLP"
        n1 = layer.w13_weight.shape[1]
        n2 = layer.w2_weight.shape[1]
        check_mega_moe_shapes(
            hidden=layer.w13_weight.shape[2] * 2,
            intermediate=n1 // 2,
            mma_type="nvfp4xnvfp4",
        )
        w13_sf = transform_ue4m3_sf_into_required_layout(
            layer.w13_weight_scale.data.view(torch.float8_e4m3fn), n1
        )
        w2_sf = transform_ue4m3_sf_into_required_layout(
            layer.w2_weight_scale.data.view(torch.float8_e4m3fn), n2
        )
        l1_pair, l2_pair = deep_gemm.transform_weights_for_mega_moe(
            (layer.w13_weight.data.view(torch.int8), w13_sf),
            (layer.w2_weight.data.view(torch.int8), w2_sf),
            mma_type="nvfp4xnvfp4",
        )

        num_local = layer.num_local_experts
        ones = torch.ones(num_local, dtype=torch.float32, device=l1_pair[0].device)
        g1_gate, g1_up = _compute_gemm1_alphas(layer.w13_weight_scale_2, ones, True)
        l1_alphas = torch.stack([g1_gate, g1_up], dim=1).contiguous()
        w2_input_scale = _input_scale_to_local_experts(
            layer.w2_input_scale, num_local, layer.num_experts, layer.moe_ep_rank
        )
        l2_act_scales = (1.0 / w2_input_scale).contiguous()
        l2_alphas = (
            w2_input_scale * layer.w2_weight_scale_2.to(torch.float32)
        ).contiguous()

        layer.mega_l1_weights = l1_pair
        layer.mega_l2_weights = l2_pair
        # Parameters, so EPLB moves each expert's values with its weights.
        for name, value in (
            ("mega_l1_alphas", l1_alphas),
            ("mega_l2_alphas", l2_alphas),
            ("mega_l2_act_scales", l2_act_scales),
        ):
            layer.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
        # Free the checkpoint layout.
        layer.w13_weight.data = l1_pair[0]
        layer.w13_weight_scale.data = l1_pair[1]
        layer.w2_weight.data = l2_pair[0]
        layer.w2_weight_scale.data = l2_pair[1]
        layer._mega_moe_nvfp4 = True
        layer._mega_moe_weights_built = True

    def _w3_rows_first(self, w13_interleaved: bool) -> bool:
        """Whether w3's block-scale rows come first in w13 at weight prep: the
        de-interleave's order, or where the loader put the w1 and w3 shards.

        Read only where a fold runs: Muse Spark builds its FP4 experts without
        create_moe_runner, so the method may have no runner config here.
        """
        if w13_interleaved:
            return self.use_flashinfer_trtllm_weight_layout
        return self.load_up_proj_weight_first

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Transform packed FP4 MoE weights and scales for the selected backend."""
        w13_interleaved = getattr(layer, "inference_moe_w13_interleaved", False)
        if w13_interleaved and not getattr(layer, "_w13_deinterleaved", False):
            up_first = self.use_flashinfer_trtllm_weight_layout
            layer.w13_weight.data = deinterleave_w13(
                layer.w13_weight.data, up_first=up_first
            )
            layer.w13_weight_scale.data = deinterleave_w13(
                layer.w13_weight_scale.data, up_first=up_first
            )
            layer._w13_deinterleaved = True

        if get_moe_a2a_backend().is_megamoe():
            self._build_mega_moe_weights(layer)
            return

        # GEMM1 scale processing is deferred until the input scale is known;
        # see _compute_gemm1_alphas, which splits w13's gate/up weight scales.
        moe_runner_backend = self._moe_runner_backend
        if moe_runner_backend.is_lora_marlin():
            moe_runner_backend = MoeRunnerBackend.MARLIN
        elif moe_runner_backend.is_lora():
            if moe_runner_backend == MoeRunnerBackend.LORA_CUTEDSL:
                from sglang.srt.lora.moe.quant_info import bind_swizzled_blockscales

                bind_swizzled_blockscales(layer)
            return
        if self._bi_state is not None:
            layer.dispatcher.set_quant_config({"input_global_scale": None})
            self._bi_state.prepare_after_loading(layer, layer.moe_runner_config)
            return
        use_nvfp4_dispatch = _use_nvfp4_dispatch()
        if moe_runner_backend.is_marlin():
            # Marlin supports only a single shared w1/w3 weight scale, so collapse
            # the gate/up columns to the gate scale here (a shard Marlin pads
            # refuses columns that are not exactly equal instead). FlashInfer
            # CUTLASS and CuTe DSL fold the halves onto one scale below
            # (_share_w13_scale); TRT-LLM keeps both (see _compute_gemm1_alphas)
            # and folds them only under a GEMM1 clamp.
            if layer.moe_runner_config.is_gated:
                if layer.w13_weight_scale_2.dim() == 1:
                    # Some checkpoints store a shared scale for w1/w3.
                    w13_weight_scale_2 = layer.w13_weight_scale_2
                else:
                    if layer.w13_weight_scale_2.shape[1] >= 2:
                        check_gated_w13_scale_collapse_for_marlin(
                            intermediate_size=layer.w13_weight.shape[1] // 2,
                            w1_global_scale=layer.w13_weight_scale_2[:, 0],
                            w3_global_scale=layer.w13_weight_scale_2[:, 1],
                        )
                        if not torch.allclose(
                            layer.w13_weight_scale_2[:, 0],
                            layer.w13_weight_scale_2[:, 1],
                        ):
                            logger.warning_once(
                                "w1_weight_scale_2 must match w3_weight_scale_2. "
                                "Accuracy may be affected."
                            )

                    w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0]
            else:
                w13_weight_scale_2 = layer.w13_weight_scale_2[:]
            copy_or_rebind_param(
                layer,
                "w13_weight_scale_2",
                w13_weight_scale_2.contiguous(),
            )
            prepare_moe_nvfp4_layer_for_marlin(layer)
            return

        w13_weight_scale_2 = layer.w13_weight_scale_2
        if (
            layer.moe_runner_config.is_gated
            and (
                self.enable_flashinfer_cutlass_moe or self.enable_flashinfer_cutedsl_moe
            )
            and w13_weight_scale_2.dim() == 2
            and w13_weight_scale_2.shape[1] >= 2
        ):
            # These runners take one GEMM1 scale (g1_alphas) for w1 and w3.
            # Fold before the CuTe DSL interleave, while the halves are contiguous.
            # The checkpoint's two columns stay as loaded; the alphas carry the
            # folded scale. A 1-D or single-column scale is already shared
            # (_compute_gemm1_alphas).
            w13_weight_scale_2 = _share_w13_scale(
                layer,
                w13_weight_scale_2[:, 0],
                w13_weight_scale_2[:, 1],
                up_first=self._w3_rows_first(w13_interleaved),
            )

        # Calculate input scales based on strategy
        if self.enable_flashinfer_cutlass_moe or self.enable_flashinfer_trtllm_moe:
            w13_input_scale = layer.w13_input_scale.max().to(torch.float32)
            w2_input_scale = layer.w2_input_scale.max().to(torch.float32)
        elif moe_runner_backend.is_flashinfer_megamoe():
            # MegaMOE folds a scalar w13 input scale into input_norm_const but keeps
            # per-expert w2 scales, so g2_alphas / w2_input_scale_quant stay
            # per-expert to feed the mega kernel's fc2_alpha / fc1_norm_const (keeps
            # FC1-output renorm and FC2 dequant on the same per-expert scale).
            w13_input_scale = layer.w13_input_scale.max().to(torch.float32)
            w2_input_scale = _input_scale_to_local_experts(
                layer.w2_input_scale,
                layer.num_local_experts,
                layer.num_experts,
                layer.moe_ep_rank,
            )
        elif self.enable_flashinfer_cutedsl_moe:
            # CuteDSL standard path uses a single scalar input scale (all experts).
            w13_input_scale = (
                layer.w13_input_scale.max()
                .to(torch.float32)
                .repeat(layer.w13_input_scale.shape[0])
            )
            w2_input_scale = layer.w2_input_scale

            def _slice_scale(w):
                assert w.shape == (layer.num_experts,)
                assert layer.moe_ep_size * layer.num_local_experts == layer.num_experts
                return w[
                    layer.moe_ep_rank * layer.num_local_experts : (
                        layer.moe_ep_rank + 1
                    )
                    * layer.num_local_experts
                ]

            w13_input_scale = _slice_scale(w13_input_scale)
            w2_input_scale = _slice_scale(w2_input_scale)

            if use_nvfp4_dispatch:
                assert torch.all(w13_input_scale == w13_input_scale[0])
                w13_input_scale = w13_input_scale[0]
        else:
            w13_input_scale = layer.w13_input_scale.max(dim=-1).values.to(torch.float32)
            w2_input_scale = layer.w2_input_scale

        use_w4a16 = _keeps_w4a16_activations(moe_runner_backend)
        if self.quant_config.use_per_token_activation or use_w4a16:
            # FlashInfer computes activation scales dynamically per token, so
            # the static checkpoint activation scale is intentionally neutral.
            # CuTe DSL W4A16 keeps activations in BF16, so its GEMM alphas must
            # likewise contain only the NVFP4 weight decode scales.
            w13_input_scale = torch.ones_like(w13_input_scale, dtype=torch.float32)
            w2_input_scale = torch.ones_like(w2_input_scale, dtype=torch.float32)

        # Create shared parameters. g1_alphas / g1_alphas_up are the gate (w1)
        # and up (w3) GEMM1 scales (equal for shared-scale checkpoints and
        # after the CUTLASS / CuTe DSL fold above).
        g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
            w13_weight_scale_2,
            w13_input_scale,
            layer.moe_runner_config.is_gated,
        )
        copy_or_rebind_param(layer, "g1_alphas", g1_alphas)
        copy_or_rebind_param(layer, "g1_alphas_up", g1_alphas_up)
        copy_or_rebind_param(
            layer,
            "g2_alphas",
            (w2_input_scale * layer.w2_weight_scale_2).to(torch.float32),
        )
        copy_or_rebind_param(
            layer,
            "w13_input_scale_quant",
            (1 / w13_input_scale).to(torch.float32),
        )
        copy_or_rebind_param(
            layer,
            "w2_input_scale_quant",
            (1 / w2_input_scale).to(torch.float32),
        )

        if layer.moe_runner_config.is_gated and self.enable_flashinfer_trtllm_moe:
            runner_config = layer.moe_runner_config
            is_situ = runner_config.activation == "situ"
            gemm1_clamp_limit = (
                None
                if is_situ
                else (runner_config.gemm1_clamp_limit or runner_config.swiglu_limit)
            )
            if gemm1_clamp_limit is not None:
                # The kernel clamps both raw halves with one limit, so move both onto
                # the larger alpha. Both alphas carry w13_input_scale, so their
                # ratio is the w1 and w3 weight scales' ratio.
                shared_alphas = _share_w13_scale(
                    layer,
                    layer.g1_alphas,
                    layer.g1_alphas_up,
                    up_first=self._w3_rows_first(w13_interleaved),
                )
                copy_or_rebind_param(layer, "g1_alphas", shared_alphas)
                copy_or_rebind_param(layer, "g1_alphas_up", shared_alphas)
                copy_or_rebind_param(
                    layer,
                    "gemm1_clamp_limit",
                    (gemm1_clamp_limit / layer.g1_alphas).to(torch.float32),
                )

            if runner_config.gemm1_alpha is not None:
                copy_or_rebind_param(
                    layer,
                    "gemm1_alpha",
                    torch.full_like(
                        layer.g1_alphas,
                        runner_config.gemm1_alpha,
                        dtype=torch.float32,
                    ),
                )
                # SwiGLU adds beta to the raw up half before dequantization.
                gemm1_beta = (
                    torch.full_like(
                        layer.g1_alphas,
                        runner_config.gemm1_clamp_limit,
                        dtype=torch.float32,
                    )
                    if is_situ
                    else (1.0 / layer.g1_alphas_up).to(torch.float32)
                )
                copy_or_rebind_param(layer, "gemm1_beta", gemm1_beta)

        if self.enable_flashinfer_cutlass_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                materialize_swiglu_params_for_cutlass,
            )

            layer._cutlass_swiglu_params = materialize_swiglu_params_for_cutlass(
                layer.moe_runner_config,
                int(layer.num_local_experts),
                layer.w13_weight.device,
            )

        # The TRT-LLM runner pads a misaligned hidden dim and so needs BF16
        # activations; FP4 dispatch would quantize them at the unpadded size.
        trtllm_pads_hidden = (
            self.enable_flashinfer_trtllm_moe
            and layer.hidden_size % self._trtllm_hidden_alignment(layer) != 0
        )
        # TODO: for flashinfer always do MOE_NVFP4_DISPATCH
        # flashinfer_cutlass scales a router-on-input layer's input (Llama 4) by
        # the router weight before quantizing it, so that layer dispatches BF16.
        cutlass_scales_input = (
            self._moe_runner_backend.is_flashinfer_cutlass()
            and layer.moe_runner_config.apply_router_weight_on_input
        )
        use_dispatch_fp4 = (
            not self.quant_config.use_per_token_activation
            and not use_w4a16
            and not trtllm_pads_hidden
            and not cutlass_scales_input
            and (
                use_nvfp4_dispatch or should_use_flashinfer_cutlass_moe_fp4_allgather()
            )
        )

        layer.dispatcher.set_quant_config(
            {
                "input_global_scale": (
                    layer.w13_input_scale_quant if use_dispatch_fp4 else None
                )
            }
        )
        block_size = 16
        # Validate weight scales
        assert_dim = 2 if layer.moe_runner_config.is_gated else 1
        for name, weight_scale in [
            ("w13", layer.w13_weight_scale),
            ("w2", layer.w2_weight_scale),
        ]:
            # For NVFP4 TRTLLM we require one scale per 16 inputs (last dim == expected_blocks[name]).
            if self._moe_runner_backend.is_flashinfer_trtllm():
                expected_blocks = {
                    "w13": layer.w13_weight.shape[2] * 2 // block_size,
                    "w2": layer.w2_weight.shape[2] * 2 // block_size,
                }
                assert weight_scale.shape[-1] == expected_blocks[name], (
                    f"Expected {name}_weight_scale.dim(2) == {expected_blocks[name]}, got {weight_scale.shape[-1]}"
                )
            else:
                if weight_scale.shape[assert_dim] % 4 != 0:
                    logger.warning(
                        "NVFP4 %s_weight_scale K' not multiple of 4: shape=%s, group_size=%s",
                        name,
                        tuple(weight_scale.shape),
                        getattr(self.quant_config, "group_size", None),
                    )
            assert weight_scale.dtype == torch.float8_e4m3fn, (
                f"{name} Weight Blockscale must be represented as FP8-E4M3"
            )

        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                prepare_nvfp4_moe_weights_for_flashinfer_megamoe,
            )

            prepare_nvfp4_moe_weights_for_flashinfer_megamoe(layer)
            return

        # Weight processing based on strategy
        if (
            self.enable_flashinfer_trtllm_moe
            and reorder_rows_for_gated_act_gemm is not None
            and shuffle_matrix_sf_a is not None
        ):
            # FlashInfer TRTLLM processing - handles both w13 and w2
            self._align_fp4_moe_weights_for_flashinfer_trtllm(layer)
            # TRTLLM doesn't read *_blockscale_swizzled; alias to free the
            # placeholders from create_weights.
            layer.w13_blockscale_swizzled = layer.w13_weight_scale
            layer.w2_blockscale_swizzled = layer.w2_weight_scale
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                reserve_trtllm_moe_workspace,
            )

            reserve_trtllm_moe_workspace(
                layer=layer,
                hidden_size=layer.w2_weight.size(-2),
                intermediate_size=layer.w2_weight.size(-1) * 2,
                quant_mode="nvfp4",
                use_per_token_scale=bool(self.quant_config.use_per_token_activation),
                weight_scale_1=layer.w13_weight_scale.view(torch.float8_e4m3fn),
                weight_scale_2=layer.w2_weight_scale.view(torch.float8_e4m3fn),
            )

        else:
            # CUTLASS processing - handle w13 and w2 separately

            if self._is_cutedsl_v2_standard and layer.moe_runner_config.is_gated:
                # Prepare paired [up, gate] weights/scales before swizzling,
                # using the same layout as CuteDslMoEWrapper. The v1 (deepep)
                # masked GEMM keeps plain contiguous halves.
                from flashinfer.fused_moe import interleave_cute_dsl_moe_weights

                from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                    use_cutedsl_moe_swap_ab,
                )

                w13_weight, w13_weight_scale = interleave_cute_dsl_moe_weights(
                    layer.w13_weight.view(torch.uint8),
                    layer.w13_weight_scale,
                    swap_ab=use_cutedsl_moe_swap_ab(layer.w13_weight.device),
                )
                copy_or_rebind_param(layer, "w13_weight", w13_weight.contiguous())
                copy_or_rebind_param(
                    layer, "w13_weight_scale", w13_weight_scale.contiguous()
                )

            # Process w13 weights
            w13_blockscale_swizzled = swizzle_blockscale(layer.w13_weight_scale)
            alias_or_bind_derived_param(
                layer,
                "w13_weight_scale",
                "w13_blockscale_swizzled",
                w13_blockscale_swizzled,
            )

            w13_weight = layer.w13_weight
            intermediate_size_pad = w13_blockscale_swizzled.size(1) - w13_weight.size(1)
            if intermediate_size_pad:
                # padding gated activations will require to split w1 and w3
                # and pad them individually
                assert not layer.moe_runner_config.is_gated, (
                    "The intermediate size required padding, "
                    "but padding is also implemented for gated activations"
                )

                copy_or_rebind_param(
                    layer,
                    "w13_weight",
                    torch.nn.functional.pad(
                        w13_weight, (0, 0, 0, intermediate_size_pad)
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_weight",
                    torch.nn.functional.pad(
                        layer.w2_weight, (0, intermediate_size_pad // 2, 0, 0)
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_weight_scale",
                    torch.nn.functional.pad(
                        layer.w2_weight_scale, (0, intermediate_size_pad // 16)
                    ),
                )
                # The padded copies are larger than the blocks they replace, so
                # the caching allocator cannot reuse those blocks for the next
                # layer's padded copies. Without a release the reserved pool grows
                # by the whole MoE weight footprint while weights are processed.
                torch.cuda.empty_cache()

            # Process w2 weights
            w2_blockscale_swizzled = swizzle_blockscale(layer.w2_weight_scale)
            alias_or_bind_derived_param(
                layer,
                "w2_weight_scale",
                "w2_blockscale_swizzled",
                w2_blockscale_swizzled,
            )

            if self._is_cutedsl_v2_standard:
                # CuteDSL v2 only: convert blockscales to MMA layout for
                # CuteDslMoEWrapper.  The v1 (deepep) path uses the
                # swizzled blockscales directly via flashinfer_cutedsl_moe_masked.
                from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

                from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                    _FP4_SF_VEC_SIZE,
                    refresh_cutedsl_standard_scales_for_weight_update,
                )

                sf_vec_size = _FP4_SF_VEC_SIZE
                num_local_experts = layer.w13_weight.shape[0]
                w13_m = layer.w13_weight.shape[1]
                w13_k = layer.w13_weight.shape[2] * 2
                w2_m = layer.w2_weight.shape[1]
                w2_k = layer.w2_weight.shape[2] * 2
                copy_or_rebind_param(
                    layer,
                    "w13_blockscale_mma",
                    convert_sf_to_mma_layout(
                        layer.w13_blockscale_swizzled.contiguous()
                        .view(torch.uint8)
                        .reshape(-1),
                        m=w13_m,
                        k=w13_k,
                        num_groups=num_local_experts,
                        sf_vec_size=sf_vec_size,
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_blockscale_mma",
                    convert_sf_to_mma_layout(
                        layer.w2_blockscale_swizzled.contiguous()
                        .view(torch.uint8)
                        .reshape(-1),
                        m=w2_m,
                        k=w2_k,
                        num_groups=num_local_experts,
                        sf_vec_size=sf_vec_size,
                    ),
                )
                if layer._cutedsl_wrapper is not None:
                    refresh_cutedsl_standard_scales_for_weight_update(layer)

    @property
    def load_up_proj_weight_first(self) -> bool:
        # Only weights and block scales follow the kernel's physical row order;
        # per-tensor global scales always remain [Gate, Up]. MegaMoE and
        # CuteDSL v1 (deepep) consume canonical [Gate, Up] weights as well.
        return self.moe_runner_config.is_gated and (
            self.use_flashinfer_trtllm_weight_layout
            or self.enable_flashinfer_cutlass_moe
            or self._is_cutedsl_v2_standard
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        # Resolved in __init__, so paged-expert rebuilds keep the weight layout.
        moe_runner_backend = self._moe_runner_backend

        if get_moe_a2a_backend().is_megamoe():
            # FusedMoE.forward is never reached under megamoe.
            self.runner = None
            return

        if moe_runner_backend.is_lora():
            self.runner = None
            return

        if moe_runner_backend.is_flashinfer_batch_invariant():
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                DIRECT_WEIGHT_UPDATE_ERROR,
                FlashInferBiLayerState,
                flashinfer_bi_layer_unsupported_reason,
            )

            bi_mode = (
                "nvfp4_per_token"
                if (
                    self.quant_config.use_per_token_activation
                    or self.quant_config.is_w4a16
                    or self.quant_config.get_name() == "nvfp4_online"
                )
                else "nvfp4_static"
            )
            reason = flashinfer_bi_layer_unsupported_reason(
                moe_runner_config=moe_runner_config,
                mode=bi_mode,
                with_bias=False,
                device=layer.w13_weight.device,
            )
            if reason is None:
                self._bi_state = FlashInferBiLayerState(bi_mode)
                if moe_runner_config.is_gated:
                    layer._direct_weight_update_error = DIRECT_WEIGHT_UPDATE_ERROR
                self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
                return
            if is_moe_runner_backend_explicit(
                MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            ):
                raise ValueError(
                    "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                    f"this NVFP4 MoE layer: {reason}"
                )
            raise ValueError(
                "Deterministic inference selected flashinfer_batch_invariant, "
                f"which cannot serve this NVFP4 MoE layer ({reason}); no other "
                "batch-invariant NVFP4 MoE runner is available on CUDA. Set "
                "SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=0 or choose "
                "a non-deterministic --moe-runner-backend."
            )

        if moe_runner_backend.is_flashinfer_cutedsl():
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401 – triggers @register_fused_func

            layer._cutedsl_wrapper = None

        if moe_runner_backend.is_flashinfer_cutlass():
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

        if moe_runner_backend.is_cutlass():
            raise NotImplementedError(
                "moe_runner_backend=cutlass is not supported for NVFP4 MoE. "
                "Use --moe-runner-backend flashinfer_cutlass instead."
            )

        self.runner = MoeRunner(moe_runner_backend, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self._moe_runner_backend

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        """Marlin payload for the fp4-marlin (W4A16) fallback; the weights were
        repacked by prepare_moe_nvfp4_layer_for_marlin. Also consumed by
        FusedMoEWithLoRA's marlin branch."""
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        expert_map = None
        global_num_experts = -1
        if hasattr(layer, "dispatcher") and hasattr(
            layer.dispatcher, "local_expert_mapping"
        ):
            expert_map = layer.dispatcher.local_expert_mapping
            if expert_map is not None:
                global_num_experts = self.moe_runner_config.num_experts

        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight,
            w2_qweight=layer.w2_weight,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            w13_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )

    def apply(
        self,
        layer: FusedMoE,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if layer._mega_moe_nvfp4:
            raise RuntimeError(
                "NVFP4 MegaMoE experts cannot fall back to the fused MoE path; "
                "the model block must route every forward through "
                "run_mega_routed_experts (check the MegaMoE token budget)."
            )
        # Note: dispatch_output may be a DeepEPLLDispatchOutput (no topk_output
        # attribute -- topk_ids/topk_weights live directly on the dispatch
        # tuple). Defer per-attribute access to the branches that actually
        # consume them.
        activation = self.moe_runner_config.activation
        # Resolved at build time; speculative decoding swaps the global.
        moe_runner_backend = self._moe_runner_backend

        assert activation in _SUPPORTED_ACT_STRS or (
            activation == "situ"
            and (
                moe_runner_backend.is_flashinfer_trtllm()
                or moe_runner_backend.is_flashinfer_megamoe()
                or moe_runner_backend.is_flashinfer_batch_invariant()
                or self._is_cutedsl_v2_standard
            )
        ), f"{activation=} is unsupported by {moe_runner_backend}"

        if moe_runner_backend.is_flashinfer_batch_invariant():
            assert self._bi_state is not None
            return self.runner.run(
                dispatch_output, self._bi_state.build_quant_info(layer)
            )

        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                FlashInferMegaMoeQuantInfo,
                ensure_nvfp4_moe_layer_for_flashinfer_megamoe,
            )

            mega = ensure_nvfp4_moe_layer_for_flashinfer_megamoe(layer)
            use_w4a16 = _keeps_w4a16_activations(moe_runner_backend)
            quant_info = FlashInferMegaMoeQuantInfo(
                mega=mega,
                mega_forward=layer._flashinfer_megamoe_forward,
                fc1_alpha=layer.g1_alphas,
                fc2_alpha=layer.g2_alphas,
                fc1_norm_const=None if use_w4a16 else layer.w2_input_scale_quant,
                apply_routed_scaling_factor=(
                    not layer.should_fuse_routed_scaling_factor_in_topk
                ),
            )
            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_marlin():
            quant_info = self.get_marlin_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

        # FlashInfer TRTLLM FP4 path (routed shares the weight prep and the runner)
        if (
            moe_runner_backend.is_flashinfer_trtllm()
            or moe_runner_backend.is_flashinfer_trtllm_routed()
        ):
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmFp4MoeQuantInfo,
            )

            # Determine routing method type based on layer configuration
            routing_method_type = getattr(
                layer, "routing_method_type", RoutingMethodType.Default
            )

            gemm1_clamp = getattr(layer, "gemm1_clamp_limit", None)
            gemm1_alpha = getattr(layer, "gemm1_alpha", None)
            gemm1_beta = getattr(layer, "gemm1_beta", None)
            quant_info = FlashInferTrtllmFp4MoeQuantInfo(
                w13_weight=layer.w13_weight.data,
                w2_weight=layer.w2_weight.data,
                w13_weight_scale=layer.w13_weight_scale.data,
                w2_weight_scale=layer.w2_weight_scale.data,
                g1_scale_c=layer.g1_scale_c.data,
                g1_alphas=layer.g1_alphas.data,
                g2_alphas=layer.g2_alphas.data,
                w13_input_scale_quant=layer.w13_input_scale_quant,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                local_num_experts=layer.num_local_experts,
                intermediate_size_per_partition=layer.intermediate_size_per_partition,
                routing_method_type=routing_method_type,
                use_per_token_activation=self.quant_config.use_per_token_activation,
                padded_hidden_size=layer.trtllm_padded_hidden_size,
                gemm1_alpha=gemm1_alpha.data if gemm1_alpha is not None else None,
                gemm1_beta=gemm1_beta.data if gemm1_beta is not None else None,
                gemm1_clamp_limit=gemm1_clamp.data if gemm1_clamp is not None else None,
            )

            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_flashinfer_cutedsl():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                CuteDslFp4MoeQuantInfo,
                ensure_cutedsl_wrapper,
            )

            if self._is_cutedsl_v1_deepep:
                if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
                    raise ValueError(
                        "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16 does not support "
                        "the CuTe DSL v1 DeepEP masked MoE path."
                    )
                # v1 path: DeepEP low-latency + flashinfer_cutedsl_moe_masked.
                # Weights are [Gate, Up] (non-interleaved) with swizzled blockscales.
                quant_info = CuteDslFp4MoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    w13_weight_sf=layer.w13_blockscale_swizzled,
                    w2_weight_sf=layer.w2_blockscale_swizzled,
                    w1_alpha=layer.g1_alphas,
                    w2_alpha=layer.g2_alphas,
                    a1_scale=layer.w13_input_scale_quant,
                    a2_scale=layer.w2_input_scale_quant,
                    use_nvfp4_dispatch=MOE_NVFP4_DISPATCH,
                    down_gemm_overlap_args=getattr(
                        self.runner, "down_gemm_overlap_args", None
                    ),
                )
                return self.runner.run(dispatch_output, quant_info)

            # v2 standard path (a2a=none/flashinfer): uses CuteDslMoEWrapper
            # with [Up, Gate] interleaved weights and MMA blockscales.
            ensure_cutedsl_wrapper(layer)
            w1_alpha, fc2_input_scale, w2_alpha = layer._cutedsl_scales
            quant_mode = layer._cutedsl_wrapper.quant_mode
            quant_info = CuteDslFp4MoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                w13_weight_sf=getattr(
                    layer, "w13_blockscale_mma", layer.w13_blockscale_swizzled
                ),
                w2_weight_sf=getattr(
                    layer, "w2_blockscale_mma", layer.w2_blockscale_swizzled
                ),
                w1_alpha=w1_alpha,
                w2_alpha=w2_alpha,
                a1_scale=layer._cutedsl_input_scale,
                a2_scale=fc2_input_scale,
                wrapper=layer._cutedsl_wrapper,
                use_per_token_activation=(
                    self.quant_config.use_per_token_activation and quant_mode == "w4a4"
                ),
                quant_mode=quant_mode,
            )
            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_flashinfer_cutlass():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMoeQuantInfo,
            )

            swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params
            slot = getattr(layer, "_nvfp4_layout_slot", None)
            pair_weight = slot[0].pair[slot[1]] if slot and slot[0].is_pair else None
            quant_info = FlashInferCutlassMoeQuantInfo(
                pair_w2_weight=pair_weight,
                quant_type="fp4",
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                output_dtype=torch.bfloat16,
                quant_scales=[
                    layer.w13_input_scale_quant,
                    layer.w13_blockscale_swizzled,
                    layer.g1_alphas,
                    layer.w2_input_scale_quant,
                    layer.w2_blockscale_swizzled,
                    layer.g2_alphas,
                ],
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                apply_routed_scaling_factor=False,
            )
            return self.runner.run(dispatch_output, quant_info)

        raise NotImplementedError(
            f"Unsupported moe_runner_backend for NVFP4 MoE: {moe_runner_backend}. "
            "Use --moe-runner-backend flashinfer_cutlass instead."
        )
