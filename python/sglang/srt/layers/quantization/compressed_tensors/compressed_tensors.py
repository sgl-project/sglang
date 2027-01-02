# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import suppress
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    cast,
)

import torch
from compressed_tensors.config import (
    CompressionFormat,
    SparsityCompressionConfig,
    SparsityStructure,
)
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from pydantic import BaseModel

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe import MoeRunnerConfig, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
    SchemeLinearMethodMixin,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    WNA16_SUPPORTED_BITS,
    CompressedTensorsLinearScheme,
    CompressedTensorsMoEScheme,
    CompressedTensorsMxInt4MoE,
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A4Nvfp4MoE,
    CompressedTensorsW4A16Fp4,
    CompressedTensorsW4A16Mxfp4,
    CompressedTensorsW4A16Mxfp4MoE,
    CompressedTensorsW4A16Nvfp4MoE,
    CompressedTensorsW4AFP8,
    CompressedTensorsW4AFP8MoE,
    CompressedTensorsW8A8Fp8,
    CompressedTensorsW8A8Fp8MoE,
    CompressedTensorsW8A8Int8,
    CompressedTensorsW8A8MXFp8,
    CompressedTensorsW8A16Fp8,
    CompressedTensorsW8A16Fp8MoE,
    CompressedTensorsWNA16,
    CompressedTensorsWNA16DeepGemmMoE,
    CompressedTensorsWNA16MoE,
    CompressedTensorsWNA16TritonMoE,
    NPUCompressedTensorsW4A8Int8DynamicMoE,
    NPUCompressedTensorsW4A8mxfp4MoE,
    NPUCompressedTensorsW4A16Int4DynamicMoE,
    NPUCompressedTensorsW8A8Int8,
    NPUCompressedTensorsW8A8Int8DynamicMoE,
    XPUCompressedTensorsW4A4Mxfp4,
    XPUCompressedTensorsW4A4Mxfp4MoE,
    XPUCompressedTensorsW8A8Int8,
    XPUCompressedTensorsWNA16,
    XPUCompressedTensorsWNA16MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import (
    check_equal_or_regex_match,
    find_matched_target,
    is_activation_quantization_format,
    should_ignore_layer,
)
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.platforms.device_mixin import DeviceCapability
from sglang.srt.runtime_context import get_exec, get_lora, get_platform
from sglang.srt.utils import is_cpu, is_hip, is_npu, is_sail, is_xpu

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_sail = is_sail()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.model_loader.auto_loader import WeightsMapper

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsLinearMethod"]

SPARSITY_CONFIG_NAME: Literal["sparsity_config"] = "sparsity_config"
QUANTIZATION_SCHEME_MAP_TYPE = Dict[str, Optional[Dict[str, QuantizationArgs]]]


# The MLP prefix of a plain `ignore` entry that names its layer.
_LAYER_MLP_PREFIX = re.compile(r"^(?!re:)(.*\.layers\.\d+\.mlp)\.")
# Layers probed for `ignore` entries that name none (regexes, bare suffixes).
_FUSION_PROBE_LAYERS = 256
_EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
_SHARED_EXPERT_NAMES = ("shared_experts", "shared_expert")
_EXPERT_PROBE_TAILS = tuple(
    f"mlp.{expert}.{proj}"
    for expert in ("experts.0", *_SHARED_EXPERT_NAMES)
    for proj in _EXPERT_PROJS
)


def _iter_config_groups(groups: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Visit parents before their children. Group names are local to each parent."""
    for group in groups.values():
        if not isinstance(group, Mapping):
            continue
        if "targets" in group:
            yield group
        yield from _iter_config_groups(group)


def _lm_head_supports_block_quant(layer: torch.nn.Module, block_n: int) -> bool:
    """Whether ``layer`` is a ParallelLMHead whose vocab shards align to ``block_n``."""
    org_vocab_size = getattr(layer, "org_vocab_size", None)
    num_embeddings = getattr(layer, "num_embeddings", None)
    num_embeddings_padded = getattr(layer, "num_embeddings_padded", None)
    tp_size = getattr(layer, "tp_size", None)
    if None in (org_vocab_size, num_embeddings, num_embeddings_padded, tp_size):
        return False
    if num_embeddings != org_vocab_size or num_embeddings_padded != org_vocab_size:
        return False
    if num_embeddings_padded % tp_size != 0:
        return False
    return (num_embeddings_padded // tp_size) % block_n == 0


class CompressedTensorsConfig(QuantizationConfig):
    def __init__(
        self,
        target_scheme_map: Dict[str, Any],
        ignore: List[str],
        quant_format: str,
        sparsity_scheme_map: Dict[str, SparsityCompressionConfig],
        sparsity_ignore_list: List[str],
        kv_cache_scheme: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        linear_fp8_config: Optional[Any] = None,
    ):
        super().__init__()
        self.ignore = ignore
        self.quant_format = quant_format
        # Map from [target -> scheme]
        self.target_scheme_map = target_scheme_map
        self.kv_cache_scheme = kv_cache_scheme
        self.sparsity_scheme_map = sparsity_scheme_map
        self.sparsity_ignore_list = sparsity_ignore_list
        self.config = config
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.linear_fp8_config = linear_fp8_config
        # Model adapters set these when their checkpoints name only quantized
        # modules in `targets`, when layer prefixes differ from those names, or
        # when every routed expert of a fused bank must resolve one scheme.
        self.ignore_unmatched_layers = False
        self.checkpoint_layer_name: Optional[Callable[[str], str]] = None
        self.check_all_experts = False

    @property
    def kv_cache_quant_algo(self) -> Optional[str]:
        """Duck-typed by configure_kv_cache_dtype to resolve --kv-cache-dtype
        auto: loaded scales need the fp8 pool they calibrate, never bf16."""
        if (
            self.kv_cache_scheme is not None
            and CompressedTensorsKVCacheMethod.is_supported_scheme(self.kv_cache_scheme)
        ):
            return "FP8"
        return None

    @property
    def quant_description(self) -> list:
        names = []
        for targets in self.target_scheme_map:
            names.extend(targets if isinstance(targets, (list, tuple)) else [targets])
        names.extend(self.ignore)
        return names

    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def get_name(self) -> str:
        return "compressed_tensors"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def can_fuse_shared_expert(self) -> bool:
        """Whether shared experts can fuse into the routed-expert FusedMoE.

        Not where `ignore` gives any projection of a layer's shared expert a
        different precision from the same projection of its routed experts,
        in either direction: fusion would load BF16 weights into quantized
        expert buffers, or quantized weights into BF16 ones. Each projection
        is resolved per MoE layer with should_ignore_layer, so names and
        regexes match alike.
        """
        prefixes = set()
        for name in self.ignore:
            match = _LAYER_MLP_PREFIX.match(name)
            if match is not None:
                prefixes.add(match.group(1))
            elif name.startswith("re:") or any(
                f".{tail}".endswith(f".{name}") for tail in _EXPERT_PROBE_TAILS
            ):
                # Names no layer but may match expert modules: probe them all.
                prefixes.update(
                    f"model.layers.{i}.mlp" for i in range(_FUSION_PROBE_LAYERS)
                )

        def ignored(layer_name: str) -> bool:
            return should_ignore_layer(
                layer_name,
                ignore=self.ignore,
                fused_mapping=self.packed_modules_mapping,
            )

        for prefix in prefixes:
            for proj in _EXPERT_PROJS:
                routed = ignored(f"{prefix}.experts.0.{proj}")
                # A model names its shared expert one way, so an ignored
                # projection under either name counts as ignored.
                shared = any(
                    ignored(f"{prefix}.{name}.{proj}") for name in _SHARED_EXPERT_NAMES
                )
                if shared != routed:
                    return False
        return True

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        non_path_mapper = WeightsMapper(
            orig_to_new_substr=hf_to_sglang_mapper.orig_to_new_substr,
            orig_to_new_prefix={
                k: v for k, v in hf_to_sglang_mapper.orig_to_new_prefix.items() if k
            },
            orig_to_new_suffix=hf_to_sglang_mapper.orig_to_new_suffix,
        )

        def map_target(name: str) -> Optional[str]:
            mapper = (
                hf_to_sglang_mapper
                if "." in name and not name.startswith("re:")
                else non_path_mapper
            )
            mapped = mapper.apply_list([name])
            return mapped[0] if mapped else None

        self.target_scheme_map = {
            new: value
            for name, value in self.target_scheme_map.items()
            if (new := map_target(name)) is not None
        }
        self.ignore = [
            new for name in self.ignore if (new := map_target(name)) is not None
        ]
        self.sparsity_scheme_map = {
            new: value
            for name, value in self.sparsity_scheme_map.items()
            if (new := map_target(name)) is not None
        }
        self.sparsity_ignore_list = [
            new
            for name in self.sparsity_ignore_list
            if (new := map_target(name)) is not None
        ]
        # kv_cache_scheme is deliberately not remapped: it holds schema fields
        # (type/num_bits/strategy), never module names, and apply_dict drops
        # keys a mapper deletion rule happens to match.

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase

        if self.checkpoint_layer_name is not None:
            prefix = self.checkpoint_layer_name(prefix)

        if isinstance(layer, LinearBase):
            # If linear_fp8_config is set, use FP8 for linear layers
            # This allows mixed quantization: experts with int4, linear layers with fp8
            if self.linear_fp8_config is not None:
                return Fp8LinearMethod(self.linear_fp8_config)
            scheme = self.get_linear_scheme(layer=layer, layer_name=prefix)
            if scheme is None:
                return UnquantizedLinearMethod()
            layer.scheme = scheme
            return CompressedTensorsLinearMethod(self)

        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, ParallelLMHead):
            scheme = self.get_lm_head_scheme(layer=layer, layer_name=prefix)
            if scheme is None:
                # Unquantized head: fall back to the embedding default.
                return None
            layer.scheme = scheme
            return CompressedTensorsLinearMethod(self)

        from sglang.srt.layers.radix_attention import RadixAttention

        if isinstance(layer, RadixAttention):
            if self.kv_cache_scheme is None:
                return None
            if not CompressedTensorsKVCacheMethod.is_supported_scheme(
                self.kv_cache_scheme
            ):
                # Degrade, don't refuse to boot: unquantized-scale KV serves fine.
                logger.warning_once(
                    f"Ignoring compressed-tensors kv_cache_scheme "
                    f"{self.kv_cache_scheme}: only static symmetric "
                    f"per-tensor FP8 scales are supported."
                )
                return None
            return CompressedTensorsKVCacheMethod(self)

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            scheme_dict = self._get_moe_scheme_dict(layer, prefix)
            config = self.config or {}
            expert_layout = config.get("expert_layout")
            is_split_mxfp4 = (
                _is_xpu
                and scheme_dict is not None
                and (scheme_dict.get("format") or self.quant_format)
                == CompressionFormat.mxfp4_pack_quantized.value
                and (
                    expert_layout == "split"
                    or (
                        expert_layout is None
                        and str(config.get("provider", "")).lower()
                        in {"auto-round", "autoround", "auto_round"}
                    )
                )
            )
            # Detect MXFP4 before the scheme-based path: MXFP4 uses a
            # dedicated FusedMoEMethodBase (Mxfp4MoEMethod) that already
            # handles all MoE backends, bypassing the scheme abstraction.
            # On NPU the dedicated Mxfp4MoEMethod does not apply, so fall
            # through to the scheme-based path and let get_moe_scheme select
            # NPUCompressedTensorsW4A8mxfp4MoE. A model that keeps the
            # `weight_packed` expert names falls through too: Mxfp4MoEMethod
            # registers the fused `w13_weight`/`w2_weight` instead.
            if (
                scheme_dict is not None
                and self._is_mxfp4_linear(scheme_dict.get("weights"))
                and not is_split_mxfp4
                and layer.serves_fused_mxfp4
                and not _is_npu
            ):
                from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

                logger.info_once(
                    "Using Mxfp4MoEMethod for MXFP4 compressed-tensors MoE"
                )
                if _is_sail:
                    from sglang.srt.hardware_backend.sail.quantization.moe import (
                        make_mxfp4_moe_method,
                    )

                    return make_mxfp4_moe_method(prefix)
                return Mxfp4MoEMethod(prefix=prefix)

            layer.scheme = self._get_moe_scheme_from_dict(
                scheme_dict, getattr(layer, "moe_runner_config", None)
            )
            if layer.scheme is None:  # ignored layer
                use_flashinfer_trtllm_moe = (
                    get_moe_runner_backend().is_flashinfer_trtllm()
                )
                use_deep_gemm = get_moe_runner_backend().is_deep_gemm()
                return UnquantizedFusedMoEMethod(
                    use_flashinfer_trtllm_moe, use_deep_gemm
                )
            return CompressedTensorsFusedMoEMethod(self)
        return None

    def _add_fused_moe_to_target_scheme_map(self):
        """
        Helper function to update target_scheme_map
        since linear layers get fused into FusedMoE
        targeting 'Linear' needs to also match
        FusedMoE modules.
        """
        if (
            "Linear" not in self.target_scheme_map
            or "FusedMoE" in self.target_scheme_map
        ):
            return
        self.target_scheme_map["FusedMoE"] = self.target_scheme_map["Linear"]
        self.target_scheme_map["DeepEPMoE"] = self.target_scheme_map["Linear"]

    @property
    def weight_block_size(self) -> Optional[List[int]]:
        """Get the weight block size from the quantization config."""
        if "Linear" in self.target_scheme_map:
            weights_config = self.target_scheme_map["Linear"].get("weights")
            if weights_config and hasattr(weights_config, "block_structure"):
                return weights_config.block_structure
            return None
        # Name-targeted configs publish a block size only when every weighted
        # group shares it; a non-block group must not inherit another's blocks.
        block_structures = {
            tuple(weights.block_structure) if weights.block_structure else None
            for scheme in self.target_scheme_map.values()
            if (weights := scheme.get("weights")) is not None
        }
        if len(block_structures) == 1 and (block := block_structures.pop()):
            return list(block)
        return None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> CompressedTensorsConfig:
        ignore: List[str] = cast(List[str], config.get("ignore", []))
        quant_format = cast(str, config.get("format"))
        target_scheme_map = cls._quantization_scheme_map_from_config(config=config)
        sparsity_scheme_map, sparsity_ignore_list = cls._parse_sparsity_config(
            config=config
        )
        packed_modules_mapping = config.get("packed_modules_mapping", {})

        # Parse linear_fp8_config if present (for mixed quantization scenarios)
        # Format: {"activation_scheme": "dynamic", "fmt": "e4m3",
        #          "quant_method": "fp8", "weight_block_size": [128, 128]}
        linear_fp8_config = None
        if "linear_fp8_config" in config:
            from sglang.srt.layers.quantization.fp8 import Fp8Config

            fp8_cfg = config["linear_fp8_config"]
            # Check if it's fp8 format based on quant_method field
            is_fp8 = fp8_cfg.get("quant_method") == "fp8"
            linear_fp8_config = Fp8Config(
                is_checkpoint_fp8_serialized=is_fp8,
                activation_scheme=fp8_cfg.get("activation_scheme", "dynamic"),
                ignored_layers=fp8_cfg.get("ignored_layers"),
                weight_block_size=fp8_cfg.get("weight_block_size"),
            )

        return cls(
            target_scheme_map=target_scheme_map,
            ignore=ignore,
            quant_format=quant_format,
            sparsity_scheme_map=sparsity_scheme_map,
            sparsity_ignore_list=sparsity_ignore_list,
            kv_cache_scheme=config.get("kv_cache_scheme"),
            config=config,
            packed_modules_mapping=packed_modules_mapping,
            linear_fp8_config=linear_fp8_config,
        )

    @classmethod
    def _parse_sparsity_config(
        cls, config: Dict[str, Any]
    ) -> Tuple[Dict[str, SparsityCompressionConfig], List[str]]:
        """
        :param config: The `quantization_config` dictionary from config.json
        :return: A tuple with two elements
            1. A dictionary mapping target layer names to their corresponding
                sparsity_config
            2. A list of layer names to ignore for sparsity
        """
        if not (sparsity_config := config.get(SPARSITY_CONFIG_NAME)):
            return dict(), []

        sparsity_config = SparsityCompressionConfig.model_validate(sparsity_config)
        sparse_scheme_map: Dict[str, SparsityCompressionConfig] = {
            target: sparsity_config for target in sparsity_config.targets or list()
        }
        sparsity_ignore_list = sparsity_config.ignore or list()
        return sparse_scheme_map, sparsity_ignore_list

    @classmethod
    def _quantization_scheme_map_from_config(
        cls, config: Dict[str, Any]
    ) -> QUANTIZATION_SCHEME_MAP_TYPE:
        """
        :param config: The `quantization_config` dictionary from config.json
        :return: A dictionary mapping target layer names to their corresponding
            quantization_args for weights and input activations
        """
        target_scheme_map: Dict[str, Any] = dict()
        quant_format = cast(str, config.get("format"))

        # The quant_config has multiple config_groups, each containing
        # an input_activations key with details about how the activations are
        # quantized, a weights key indicating how the weights are quantized,
        # and a list of targets under the `targets` key, dictating which
        # layers are impacted by the quantization details. The quantization
        # details follow the structure defined by the QuantizationArgs
        # pydantic model, which is used to verify the structure of the
        # quant_config and also store the details for later use.

        for quant_config in _iter_config_groups(config.get("config_groups", {})):
            targets = quant_config.get("targets")
            for target in targets:
                target_scheme_map[target] = {}
                target_scheme_map[target]["weights"] = QuantizationArgs.model_validate(
                    quant_config.get("weights")
                )

                target_scheme_map[target]["input_activations"] = None

                # A config_group may carry its own format. When several groups
                # use different formats, compressed-tensors sets the top-level
                # format to "mixed-precision" and the real format lives on each
                # group, so the per-group value must win.
                group_format = quant_config.get("format")
                target_scheme_map[target]["format"] = group_format
                act_quant_format = is_activation_quantization_format(
                    group_format if group_format is not None else quant_format
                )

                if act_quant_format:
                    input_activations = quant_config.get("input_activations")
                    # When activation quant format is set but no
                    # input_activations provided: valid for w8a16fp8 (FLOAT
                    # weights) and pack-quantized without activation quant
                    # (INT weights, W4A16 style).
                    if not input_activations:
                        weight_type = target_scheme_map[target]["weights"].type
                        if weight_type == QuantizationType.INT:
                            pass
                        else:
                            assert weight_type == QuantizationType.FLOAT
                    else:
                        target_scheme_map[target]["input_activations"] = (
                            QuantizationArgs.model_validate(  # noqa: E501
                                quant_config.get("input_activations")
                            )
                        )
        return target_scheme_map

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    def _check_scheme_supported(self, min_capability: int, error: bool = True) -> bool:
        if _is_cpu:
            if error:
                raise RuntimeError(
                    f"Quantization scheme requiring compute capability "
                    f"{min_capability} is not supported on CPU."
                )
            return False
        if _is_xpu:
            # TODO: torch.xpu.get_device_capability
            device = torch.xpu.current_device()
            device_capability = torch.ops.sgl_kernel.query_device.default(device)
        else:
            device_capability = torch.cuda.get_device_capability()

        capability = DeviceCapability(*device_capability).to_int()
        supported = capability >= min_capability
        if error and not supported:
            raise RuntimeError(
                "Quantization scheme is not supported for "
                f"the current GPU. Min capability: {min_capability}. "
                f"Current capability: {capability}."
            )
        return supported

    def _is_dynamic_token_w4a8(
        self, weight_quant: BaseModel, input_quant: BaseModel
    ) -> bool:
        is_weight_4_bits = weight_quant.num_bits == 4
        is_activation_8_bits = input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.GROUP.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic

        return (
            is_weight_4_bits
            and is_activation_8_bits
            and is_token
            and weight_quant.symmetric
            and is_dynamic
        )

    def _is_wint4afp8(
        self,
        weight_quant: BaseModel,
        input_quant: BaseModel,
        quant_format: Optional[str] = None,
    ) -> bool:
        """Detect W4AFP8: packed INT4 weights + 8-bit dynamic per-token activations."""
        if weight_quant is None or input_quant is None:
            return False
        effective_format = (
            quant_format if quant_format is not None else self.quant_format
        )
        return (
            effective_format == CompressionFormat.pack_quantized.value
            and weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.symmetric
            and not weight_quant.dynamic
            and input_quant.num_bits == 8
            and input_quant.type in [QuantizationType.FLOAT, QuantizationType.INT]
            and input_quant.dynamic  # currently not support static input scales
        )

    def _is_wint4abf16(
        self,
        weight_quant: BaseModel,
        input_quant: BaseModel,
        quant_format: Optional[str] = None,
    ) -> bool:
        """Detect W4A16: packed INT4 weights with no activation quantization (activations stay BF16)."""
        if weight_quant is None or input_quant is not None:
            return False
        effective_format = (
            quant_format if quant_format is not None else self.quant_format
        )
        return (
            effective_format == CompressionFormat.pack_quantized.value
            and weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.symmetric
            and not weight_quant.dynamic
        )

    def _is_static_tensor_w8a8(
        self, weight_quant: BaseModel, input_quant: BaseModel
    ) -> bool:
        # A weight-only checkpoint has no input_activations at all; without
        # this guard the num_bits read below raises AttributeError instead of
        # falling through to the weight-only branches.
        if weight_quant is None or input_quant is None:
            return False

        is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_tensor = (
            weight_strategy
            and input_quant.strategy == QuantizationStrategy.TENSOR.value
        )
        is_static = not weight_quant.dynamic and not input_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return is_8_bits and is_tensor and weight_quant.symmetric and is_static

    def _is_dynamic_token_w8a8(
        self, weight_quant: BaseModel, input_quant: BaseModel
    ) -> bool:
        # A weight-only checkpoint has no input_activations at all; without
        # this guard the num_bits read below raises AttributeError instead of
        # falling through to the weight-only branches.
        if weight_quant is None or input_quant is None:
            return False

        is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return is_8_bits and is_token and weight_quant.symmetric and is_dynamic

    def _is_mxfp8_w8a8(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs,
        quant_format: Optional[str],
    ) -> bool:
        """OCP MXFP8: e4m3 weights and dynamic e4m3 activations, both with
        UE8M0 (uint8) scales over 32-element groups along K."""
        if weight_quant is None or input_quant is None:
            return False
        # FLOAT/GROUP/32 alone also describes ordinary grouped FP8, whose scales are
        # floating point; only this format stores UE8M0 exponent bytes.
        if quant_format != CompressionFormat.mxfp8_quantized.value:
            return False
        args = (weight_quant, input_quant)
        return (
            all(a.num_bits == 8 for a in args)
            and all(a.type == QuantizationType.FLOAT for a in args)
            and all(a.strategy == QuantizationStrategy.GROUP for a in args)
            and all(a.group_size == 32 for a in args)
            and all(a.symmetric for a in args)
            # Configs written before scale_dtype existed omit it; the format is
            # then the only record of the UE8M0 encoding.
            and all(a.scale_dtype in (None, torch.uint8) for a in args)
            and not weight_quant.dynamic
            and input_quant.dynamic is True
        )

    def _is_fp8_w8a8(
        self, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        # Confirm weights and activations quantized.
        if weight_quant is None or input_quant is None:
            return False

        # Confirm weight scheme is supported.
        is_floating_point = (
            weight_quant.type == QuantizationType.FLOAT
            and input_quant.type == QuantizationType.FLOAT
        )
        is_symmetric_weight = weight_quant.symmetric
        is_static_weight = not weight_quant.dynamic
        is_tensor_or_channel_or_block_weight = weight_quant.strategy in [
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.CHANNEL,
            QuantizationStrategy.BLOCK,
        ]
        if not (
            is_floating_point
            and is_symmetric_weight
            and is_static_weight
            and is_tensor_or_channel_or_block_weight
        ):
            return False

        # Dynamic quantization is always supported if weights supported.
        if input_quant.dynamic:
            return True

        # Confirm activation scheme is supported.
        is_symmetric_activation = input_quant.symmetric
        is_per_tensor_activation = input_quant.strategy == QuantizationStrategy.TENSOR
        return is_symmetric_activation and is_per_tensor_activation

    def _is_xpu_mxfp4_w4a4(self, input_quant: QuantizationArgs | None) -> bool:
        if not (
            _is_xpu
            and self._is_mxfp4_linear(input_quant)
            and input_quant.dynamic is True
        ):
            return False
        from sgl_kernel import is_xe3_arch

        try:
            return is_xe3_arch()
        except RuntimeError as error:
            if "Unsupported XPU architecture" not in str(error):
                raise
            raise RuntimeError(
                "AutoRound MXFP4 requires an sglang-kernel-xpu build for the "
                "current device (a CRI-enabled build for Xe3P)."
            ) from error

    def _is_fp8_w8a16(self, weight_quant: BaseModel) -> bool:
        # Confirm weights quantized.
        if weight_quant is None:
            return False

        # Confirm we have floating points.
        if weight_quant.type != QuantizationType.FLOAT:
            return False

        # Confirm weight scheme is supported.
        is_symmetric_weight = weight_quant.symmetric
        is_static_weight = not weight_quant.dynamic
        is_per_tensor_or_channel_weight = weight_quant.strategy in [
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.CHANNEL,
        ]
        if not (
            is_symmetric_weight
            and is_static_weight  # noqa: SIM103
            and is_per_tensor_or_channel_weight
        ):
            return False

        # All conditions satisfied.
        return True

    def _is_fp4a4_nvfp4(
        self, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ):
        if weight_quant is None or input_quant is None:
            return False

        is_tensor_group_quant = (
            weight_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
            and input_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
        )
        is_symmetric = weight_quant.symmetric and input_quant.symmetric

        is_group_size_16 = (
            weight_quant.group_size == 16 and input_quant.group_size == 16
        )
        is_float_type = (
            weight_quant.type == QuantizationType.FLOAT
            and input_quant.type == QuantizationType.FLOAT
        )
        is_4_bits = weight_quant.num_bits == 4 and input_quant.num_bits == 4

        return (
            is_tensor_group_quant
            and is_float_type
            and is_4_bits
            and is_group_size_16
            and is_symmetric
        )

    def _is_fp4a16_nvfp4(
        self, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ):
        """Weight-only NVFP4: fp4 weights, unquantized activations."""
        if weight_quant is None or input_quant is not None:
            return False

        return (
            weight_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
            and weight_quant.type == QuantizationType.FLOAT
            and weight_quant.num_bits == 4
            and weight_quant.group_size == 16
            and weight_quant.symmetric
        )

    def _is_mxfp4_linear(self, weight_quant: QuantizationArgs) -> bool:
        """Recognize the group-32 FP4 layout shared by W4A16 and W4A4."""
        if weight_quant is None:
            return False

        return (
            weight_quant.strategy == QuantizationStrategy.GROUP.value
            and weight_quant.type == QuantizationType.FLOAT
            and weight_quant.num_bits == 4
            and weight_quant.group_size == 32
            and weight_quant.symmetric
        )

    def _is_wNa16_group_channel(
        self, weight_quant: BaseModel, input_quant: BaseModel
    ) -> bool:
        input_quant_none = input_quant is None
        is_channel_group = (
            weight_quant.strategy == QuantizationStrategy.CHANNEL.value
            or weight_quant.strategy == QuantizationStrategy.GROUP.value
        )
        is_static = not weight_quant.dynamic
        # GROUP strategy alone does not imply integer weights: the float4
        # weight-only formats (nvfp4a16, mxfp4a16) also match it, and routing
        # them here reports a misleading W4A16Sparse24 error instead of falling
        # through to the fp4 branches below.
        is_int_type = weight_quant.type == QuantizationType.INT

        # Both symmetric and asymmetric weight quant are handled by
        # CompressedTensorsWNA16 via the Marlin kernel path; asymmetric
        # checkpoints carry a weight zero-point.
        return is_channel_group and input_quant_none and is_static and is_int_type

    def _is_wna16_triton_moe_supported(self, weight_quant: BaseModel) -> bool:
        return (
            weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.strategy == QuantizationStrategy.GROUP.value
            and weight_quant.group_size in (32, 128)
            and weight_quant.symmetric
            and not weight_quant.actorder
        )

    def _is_xpu_native_wna16_moe_supported(self, weight_quant: BaseModel) -> bool:
        # Zero-points and actorder are not wired into XPUCompressedTensorsWNA16MoE yet.
        return (
            weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.strategy == QuantizationStrategy.GROUP.value
            and weight_quant.group_size in (32, 64, 128, 256)
            and weight_quant.symmetric
            and not weight_quant.actorder
        )

    def _is_mxint4a16(self, weight_quant: BaseModel, input_quant: BaseModel) -> bool:
        input_quant_none = input_quant is None
        is_symmetric = weight_quant.symmetric
        is_mxint4 = (
            weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.INT
            and weight_quant.strategy == QuantizationStrategy.GROUP.value
            and weight_quant.group_size == 32
        )
        is_static = not weight_quant.dynamic

        return is_mxint4 and input_quant_none and is_symmetric and is_static

    def _is_dynamic_token_w4(
        self, weight_quant: BaseModel, input_quant: BaseModel
    ) -> bool:
        is_w4 = weight_quant.num_bits == 4
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
            or weight_quant.strategy == QuantizationStrategy.GROUP.value
        )
        if input_quant is not None:
            is_token = (
                weight_strategy
                and input_quant.strategy == QuantizationStrategy.TOKEN.value
            )
            is_dynamic = not weight_quant.dynamic and input_quant.dynamic
        else:
            is_token = weight_strategy
            is_dynamic = not weight_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return is_w4 and weight_quant.symmetric and is_token and is_dynamic

    def _get_scheme_from_parts(
        self,
        weight_quant: BaseModel,
        input_quant: BaseModel,
        format: Optional[str] = None,
    ) -> CompressedTensorsLinearScheme:
        # The format of the config_group this layer matched, when it declares
        # one. Falls back to the top-level format, which is "mixed-precision"
        # (i.e. meaningless on its own) for multi-group checkpoints.
        quant_format = format if format is not None else self.quant_format

        # Detect If Mixed Precision
        if self._is_wNa16_group_channel(weight_quant, input_quant):
            if (
                quant_format == CompressionFormat.pack_quantized.value
                and weight_quant.num_bits in WNA16_SUPPORTED_BITS
            ):
                scheme_cls = (
                    XPUCompressedTensorsWNA16 if _is_xpu else CompressedTensorsWNA16
                )
                return scheme_cls(
                    num_bits=weight_quant.num_bits,
                    strategy=weight_quant.strategy,
                    group_size=weight_quant.group_size,
                    symmetric=weight_quant.symmetric,
                    actorder=weight_quant.actorder,
                )
            else:
                raise ImportError(
                    "Other method (CompressedTensorsW4A16Sparse24) is not supported now"
                )

        # Dispatched ahead of the fp4 branches below: a w4a4 MXFP4 checkpoint
        # would otherwise reach the non-nvfp4 NotImplementedError, which reports
        # an unsupported group_size rather than selecting the weight-only path.
        if self._is_mxfp4_linear(weight_quant):
            if self._is_xpu_mxfp4_w4a4(input_quant):
                return XPUCompressedTensorsW4A4Mxfp4()
            if _is_xpu:
                raise NotImplementedError(
                    "Dense MXFP4 on Intel XPU requires Xe3P and dynamic "
                    "group-32 MXFP4 activations. BMG W4A16 supports MXFP4 experts only."
                )
            if input_quant is not None:
                logger.warning_once(
                    "MXFP4 w4a4 has no native kernel; serving this checkpoint "
                    "weight-only via FP4 Marlin instead. Activation "
                    "quantization is ignored."
                )
            return CompressedTensorsW4A16Mxfp4(
                has_input_activations=input_quant is not None
            )

        if is_activation_quantization_format(quant_format):
            if (
                self._is_wint4afp8(weight_quant, input_quant, quant_format)
                and input_quant.type == QuantizationType.FLOAT
                and not _is_npu
                and not _is_xpu
            ):
                return CompressedTensorsW4AFP8(
                    weight_quant=weight_quant,
                    input_quant=input_quant,
                )

            if self._is_fp4a16_nvfp4(weight_quant, input_quant):
                return CompressedTensorsW4A16Fp4()

            if self._is_fp4a4_nvfp4(weight_quant, input_quant):
                is_fp4a4_nvfp4_supported = self._check_scheme_supported(
                    CompressedTensorsW4A4Fp4.get_min_capability(), error=False
                )
                # FP4 Marlin is weight-only and FlashInfer mm_fp4 has no marlin
                # backend, so a marlin request takes the weight-only path on SM100 too.
                if (
                    is_fp4a4_nvfp4_supported
                    and not get_fp4_gemm_runner_backend().is_marlin()
                ):
                    return CompressedTensorsW4A4Fp4()
                # note: input_global_scale will be present for w4a4 checkpoints;
                # it is dropped post loading and activations stay unquantized.
                if is_fp4a4_nvfp4_supported:
                    logger.warning_once(
                        "--fp4-gemm-backend marlin is weight-only; serving NVFP4 "
                        "w4a4 dense linears weight-only via FP4 Marlin, so their "
                        "activation quantization is ignored. MoE layers follow "
                        "--moe-runner-backend and stay w4a4."
                    )
                else:
                    logger.warning_once(
                        "NVFP4 w4a4 requires compute capability >= 10.0; serving "
                        "this checkpoint weight-only via FP4 Marlin instead. "
                        "Activation quantization is ignored."
                    )
                return CompressedTensorsW4A16Fp4(has_input_global_scale=True)

            # Activation-quantized float4 that is not the nvfp4 layout: the
            # branch above returns for every nvfp4 case, native or downgraded,
            # so reaching here means the strategy or group_size is unsupported.
            # Reported explicitly rather than falling through to the generic
            # "no scheme found", which hides which field is at fault.
            is_non_nvfp4_fp4a4 = (
                weight_quant is not None
                and input_quant is not None
                and weight_quant.num_bits == 4
                and weight_quant.type == QuantizationType.FLOAT
            )
            if is_non_nvfp4_fp4a4:
                raise NotImplementedError(
                    "Activation-quantized float4 is only supported in the NVFP4 "
                    "layout (tensor_group, group_size 16); got "
                    f"strategy={weight_quant.strategy}, "
                    f"group_size={weight_quant.group_size}."
                )

            if self._is_mxfp8_w8a8(weight_quant, input_quant, quant_format):
                _is_mxfp8_w8a8_supported = self._check_scheme_supported(
                    CompressedTensorsW8A8MXFp8.get_min_capability(), error=False
                )
                if _is_mxfp8_w8a8_supported:
                    return CompressedTensorsW8A8MXFp8(
                        weight_quant=weight_quant,
                        input_quant=input_quant,
                    )
                else:
                    raise NotImplementedError(
                        "Current platform does not support w8a8 mxfp8 quantization."
                    )

            if self._is_fp8_w8a8(weight_quant, input_quant):
                is_fp8_w8a8_supported = self._check_scheme_supported(
                    CompressedTensorsW8A8Fp8.get_min_capability(), error=False
                )
                if is_fp8_w8a8_supported:
                    return CompressedTensorsW8A8Fp8(
                        weight_quant=weight_quant,
                        is_static_input_scheme=(
                            input_quant and not input_quant.dynamic
                        ),
                    )
                else:
                    # note: input_quant will be present for converted models;
                    # will be ignored during inference post loading
                    return CompressedTensorsW8A16Fp8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=not input_quant.dynamic,
                    )

            # note: input_quant can be None
            if self._is_fp8_w8a16(weight_quant):
                is_static_input_scheme = input_quant and not input_quant.dynamic
                return CompressedTensorsW8A16Fp8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=is_static_input_scheme,
                )

            if self._is_static_tensor_w8a8(weight_quant, input_quant):
                if not _is_npu:
                    return CompressedTensorsW8A8Int8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=True,
                        input_symmetric=input_quant.symmetric,
                    )
                else:
                    return NPUCompressedTensorsW8A8Int8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=True,
                        input_symmetric=input_quant.symmetric,
                    )

            if self._is_dynamic_token_w8a8(weight_quant, input_quant):
                if _is_xpu:
                    return XPUCompressedTensorsW8A8Int8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=False,
                        input_symmetric=input_quant.symmetric,
                    )
                if not _is_npu:
                    return CompressedTensorsW8A8Int8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=False,
                        input_symmetric=input_quant.symmetric,
                    )
                else:
                    return NPUCompressedTensorsW8A8Int8(
                        strategy=weight_quant.strategy,
                        is_static_input_scheme=False,
                        input_symmetric=input_quant.symmetric,
                    )

        raise NotImplementedError("No compressed-tensors compatible scheme was found.")

    def get_moe_scheme(
        self, layer: torch.nn.Module, layer_name: Optional[str] = None
    ) -> Optional[CompressedTensorsMoEScheme]:
        return self._get_moe_scheme_from_dict(
            self._get_moe_scheme_dict(layer, layer_name),
            getattr(layer, "moe_runner_config", None),
        )

    def _get_moe_scheme_dict(
        self,
        layer: torch.nn.Module | type[torch.nn.Module],
        layer_name: str | None,
        num_experts_to_check: int | None = None,
    ) -> dict[str, QuantizationArgs | str | None] | None:
        """
        compressed-tensors supports non uniform in the following way:

        targets of config_groups: There can be N config_groups which each
            have a quantization scheme. Each config_group has a list of targets
            which can be a full layer_name, a regex for a layer_name, or
            an nn.Module name.

        Detect whether a layer_name is found in any target and
        use the quantization scheme corresponding to the matched target
        to select the CompressedTensorsMoEScheme used for infernece.
        """

        # FusedMoE was made by combining multiple Linears so need to
        # make sure quantization config for Linear can target it
        self._add_fused_moe_to_target_scheme_map()
        # One scheme serves the whole bank: under unmatched-layer fallback, or
        # when a model opts in, every routed expert must resolve to it.
        if num_experts_to_check is not None:
            # Before construction, resolve the same projections from model metadata.
            expert_ids = range(num_experts_to_check)
        else:
            expert_ids = (
                range(layer.num_global_routed_experts)
                if self.ignore_unmatched_layers or self.check_all_experts
                else (0,)
            )
        unfused_names = [
            f"{layer_name or ''}.{expert_id}.{proj_name}"
            for expert_id in expert_ids
            for proj_name in ("gate_proj", "up_proj", "down_proj")
        ]
        # TODO: refactor this to use expert_mapping and check all layer numbers
        all_scheme_dicts = [self.get_scheme_dict(layer, name) for name in unfused_names]
        scheme_dict = all_scheme_dicts[0] if all_scheme_dicts else None

        # multiple schemes found
        if not all(d == scheme_dict for d in all_scheme_dicts):
            raise ValueError(
                "All MoE projections need to have same "
                f"quantization scheme but found multiple in {layer_name}"
            )

        return scheme_dict

    def _get_moe_scheme_from_dict(
        self,
        scheme_dict: dict[str, QuantizationArgs | str | None] | None,
        runner_config: MoeRunnerConfig | None = None,
    ) -> CompressedTensorsMoEScheme | None:
        if scheme_dict is None:
            return None

        weight_quant = scheme_dict.get("weights")
        input_quant = scheme_dict.get("input_activations")
        scheme_format = scheme_dict.get("format")

        # MXFP4 MoE on NPU is served by NPUCompressedTensorsW4A8mxfp4MoE. Detect
        # it before the WNA16 branch: MXFP4 weights are FP4 (float) group-32 so
        # `_is_wNa16_group_channel` / `_is_dynamic_token_w4a8` would otherwise
        # misroute them to the INT4 WNA16 or W4A8-int8 schemes.
        if self._is_mxfp4_linear(weight_quant):
            if _is_npu:
                logger.info_once("Using NPUCompressedTensorsW4A8mxfp4MoE")
                return NPUCompressedTensorsW4A8mxfp4MoE()
            has_input_global_scale = input_quant is not None and (
                not _is_xpu or not input_quant.dynamic
            )
            if self._is_xpu_mxfp4_w4a4(input_quant):
                if runner_config is None or runner_config.swiglu_limit is None:
                    return XPUCompressedTensorsW4A4Mxfp4MoE()
                logger.info_once(
                    "Using Intel XPU MXFP4 W4A16 MoE to preserve SwiGLU clamping"
                )
            elif _is_xpu and input_quant is not None:
                logger.warning_once(
                    "Serving MXFP4 MoE weight-only; activation quantization is ignored."
                )
            elif input_quant is not None:
                logger.warning_once(
                    "MXFP4 w4a4 MoE is served weight-only via FP4 Marlin. "
                    "Activation quantization is ignored."
                )
            return CompressedTensorsW4A16Mxfp4MoE(
                has_input_global_scale=has_input_global_scale
            )

        if self._is_wNa16_group_channel(weight_quant, input_quant):
            if not _is_npu:
                if (
                    self._is_mxint4a16(weight_quant, input_quant)
                    and get_moe_runner_backend().is_flashinfer_trtllm()
                ):
                    return CompressedTensorsMxInt4MoE(self, weight_quant=weight_quant)
                elif _is_hip:
                    # The Triton runner gets no zero points (get_triton_quant_info), so an
                    # asymmetric checkpoint would be dequantized with an implicit -8.
                    if not weight_quant.symmetric:
                        raise ValueError(
                            "The ROCm Triton WNA16 MoE path only supports symmetric INT4 "
                            "group quantization; this checkpoint has zero points."
                        )
                    logger.info_once("Using CompressedTensorsWNA16TritonMoE (ROCm)")
                    return CompressedTensorsWNA16TritonMoE(
                        self, weight_quant=weight_quant, scheme_format=scheme_format
                    )
                elif _is_xpu:
                    moe_runner_backend = get_moe_runner_backend()
                    if (
                        (
                            moe_runner_backend.is_auto()
                            or moe_runner_backend.is_intel_xpu()
                        )
                        and XPUCompressedTensorsWNA16MoE.is_device_supported()
                        and (
                            runner_config is None
                            or XPUCompressedTensorsWNA16MoE.supports_runner_config(
                                runner_config
                            )
                        )
                        and not get_lora().enable_lora
                        and not get_lora().lora_paths
                        and not get_exec().moe.enable_eplb
                    ):
                        if not self._is_xpu_native_wna16_moe_supported(weight_quant):
                            raise ValueError(
                                "WNA16 MoE on XPU supports only symmetric INT4 group "
                                "quantization with group_size=32, 64, 128 or 256 and "
                                "no actorder."
                            )
                        logger.info_once("Using XPUCompressedTensorsWNA16MoE")
                        return XPUCompressedTensorsWNA16MoE(
                            self, weight_quant=weight_quant
                        )
                    if not self._is_wna16_triton_moe_supported(weight_quant):
                        raise ValueError(
                            "WNA16 MoE on XPU uses the Triton scheme here (off Xe2, "
                            "with a moe_runner_backend other than auto or intel_xpu, "
                            "LoRA, EPLB or a runner option the native kernel lacks), "
                            "which supports only symmetric INT4 group quantization "
                            "with group_size=32 or 128 and no actorder."
                        )
                    logger.info_once("Using CompressedTensorsWNA16TritonMoE (XPU)")
                    return CompressedTensorsWNA16TritonMoE(
                        self, weight_quant=weight_quant
                    )
                else:
                    moe_backend = get_moe_runner_backend()
                    triton_supported = self._is_wna16_triton_moe_supported(weight_quant)
                    use_blackwell_triton = (
                        moe_backend.is_auto()
                        and get_platform().is_sm100
                        and triton_supported
                    )
                    if moe_backend.is_triton() and not triton_supported:
                        raise ValueError(
                            "The Triton WNA16 MoE backend only supports symmetric "
                            "INT4 group quantization with group_size=32 or 128 and no "
                            "actorder."
                        )
                    if moe_backend.is_triton() or use_blackwell_triton:
                        reason = (
                            "SM100/SM103 auto default"
                            if use_blackwell_triton
                            else "moe_runner_backend=triton"
                        )
                        logger.info_once(
                            f"Using CompressedTensorsWNA16TritonMoE ({reason})"
                        )
                        return CompressedTensorsWNA16TritonMoE(
                            self,
                            weight_quant=weight_quant,
                            scheme_format=scheme_format,
                        )
                    if (
                        _is_sail
                        and envs.SGLANG_SAIL_DEEPGEMM_MOE.get()
                        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                        and weight_quant.type == QuantizationType.INT
                        and weight_quant.num_bits == 4
                        and weight_quant.group_size == 32
                    ):
                        if weight_quant.symmetric and not weight_quant.actorder:
                            logger.info_once(
                                "Using CompressedTensorsWNA16DeepGemmMoE "
                                "(moe_runner_backend=deep_gemm)"
                            )
                            return CompressedTensorsWNA16DeepGemmMoE(
                                self,
                                weight_quant=weight_quant,
                                scheme_format=scheme_format,
                            )
                        # The DeepGEMM W4A16 kernel receives only the packed
                        # weights and scales: asymmetric zero points and the
                        # act-order permutation have nowhere to go, so keep the
                        # Marlin path that carries both.
                        logger.warning_once(
                            "SAIL DeepGEMM W4A16 MoE only supports symmetric INT4 "
                            "with no act-order; this checkpoint falls back to "
                            "Marlin."
                        )
                    logger.info_once("Using CompressedTensorsWNA16MarlinMoEMethod")
                    return CompressedTensorsWNA16MoE(
                        self, weight_quant=weight_quant, scheme_format=scheme_format
                    )
            else:
                if (
                    self._is_dynamic_token_w4(weight_quant, input_quant)
                    and input_quant is None
                ):
                    logger.info_once("Using NPUCompressedTensorsW4A16Int4DynamicMoE")
                    return NPUCompressedTensorsW4A16Int4DynamicMoE(self)
        elif self._is_fp4a16_nvfp4(weight_quant, input_quant):
            logger.info_once("Using CompressedTensorsW4A16Nvfp4MoE")
            return CompressedTensorsW4A16Nvfp4MoE()
        elif self._is_fp4a4_nvfp4(weight_quant, input_quant):
            if self._check_scheme_supported(
                CompressedTensorsW4A4Nvfp4MoE.get_min_capability(), error=False
            ):
                logger.info_once("Using CompressedTensorsW4A4Nvfp4MoE")
                return CompressedTensorsW4A4Nvfp4MoE()
            # input_global_scale is present for w4a4 checkpoints; it is dropped
            # post loading and activations stay unquantized.
            logger.warning_once(
                "NVFP4 w4a4 MoE requires compute capability >= 10.0; serving "
                "this checkpoint weight-only via FP4 Marlin instead. "
                "Activation quantization is ignored."
            )
            return CompressedTensorsW4A16Nvfp4MoE(has_input_global_scale=True)
        elif self._is_fp8_w8a8(weight_quant, input_quant):
            if _is_cpu:
                logger.info_once("Using CompressedTensorsW8A16Fp8MoE (CPU fallback)")
                return CompressedTensorsW8A16Fp8MoE(weight_quant, input_quant)
            if _is_sail:
                from sglang.srt.hardware_backend.sail.quantization.moe import (
                    make_compressed_fp8_moe_scheme,
                )

                return make_compressed_fp8_moe_scheme(weight_quant, input_quant)
            logger.info_once("Using CompressedTensorsW8A8Fp8MoE")
            return CompressedTensorsW8A8Fp8MoE(weight_quant, input_quant)
        elif self._is_dynamic_token_w8a8(weight_quant, input_quant):
            if _is_npu:
                logger.info_once("Using NPUCompressedTensorsW8A8Int8DynamicMoE")
                return NPUCompressedTensorsW8A8Int8DynamicMoE(weight_quant, input_quant)
            elif _is_sail:
                # SAIL uses the generic Triton/DeepGEMM W8A8 INT8 MoE scheme (the
                # weight layout matches the NPU scheme, only the runner differs).
                # Imported here so that no other platform loads the SAIL package.
                from sglang.srt.hardware_backend.sail.quantization.compressed_tensors_w8a8_int8 import (
                    CompressedTensorsW8A8Int8MoE,
                )

                logger.info_once("Using CompressedTensorsW8A8Int8MoE (SAIL)")
                return CompressedTensorsW8A8Int8MoE(weight_quant, input_quant)
            else:
                raise NotImplementedError(
                    "The W8A8Int8 Fused MoE scheme is implemented only for "
                    "NPU and SAIL for now."
                )
        elif self._is_wint4afp8(weight_quant, input_quant, scheme_format) and (
            _is_npu or input_quant.type == QuantizationType.FLOAT
        ):
            # On NPU prefer the dedicated NPU W4A8Int8 path when activations are INT8.
            if _is_npu and self._is_dynamic_token_w4a8(weight_quant, input_quant):
                logger.info_once("Using NPUCompressedTensorsW4A8Int8DynamicMoE")
                return NPUCompressedTensorsW4A8Int8DynamicMoE(self)
            logger.info_once("Using CompressedTensorsW4AFP8MoE")
            return CompressedTensorsW4AFP8MoE(
                self, weight_quant, input_quant, scheme_format=scheme_format
            )
        elif self._is_dynamic_token_w4a8(weight_quant, input_quant):
            if _is_npu:
                logger.info_once("Using NPUCompressedTensorsW4A8Int8DynamicMoE")
                return NPUCompressedTensorsW4A8Int8DynamicMoE(self)
            else:
                raise NotImplementedError(
                    "The W4A8Int8 Fused MoE scheme is implemented only for NPU for now."
                )
        else:
            raise RuntimeError(
                f"Unsupported FusedMoe scheme: {weight_quant}, {input_quant}"
            )

    def get_linear_scheme(
        self,
        layer: torch.nn.Module,
        layer_name: Optional[str] = None,
        matched_target: Optional[str] = None,
    ) -> Optional[CompressedTensorsLinearScheme]:
        """
        compressed-tensors supports non uniform in the following way:

        targets of config_groups: There can be N config_groups which each
            have a quantization scheme. Each config_group has a list of targets
            which can be a full layer_name, a regex for a layer_name, or
            an nn.Module name.

        Detect whether a layer_name is found in any target and
        use the quantization scheme corresponding to the matched target
        to select the CompressedTensorsScheme used for infernece.
        """

        # Find the "target" in the compressed-tensors config
        # that our layer conforms to.
        # TODO : add compressed-tensors as dep
        # so we do not have to re-write these functions
        # need to make accelerate optional in ct to do this

        # Use the new get_scheme_dict method to extract QuantizationArgs
        scheme_dict = self.get_scheme_dict(layer, layer_name, matched_target)
        weight_quant = None
        input_quant = None
        scheme_format = None
        if scheme_dict:
            weight_quant = scheme_dict.get("weights")
            input_quant = scheme_dict.get("input_activations")
            scheme_format = scheme_dict.get("format")

        # Find the sparsity scheme of the layer
        # assume that fused layers inerhit first component's sparsity scheme
        sparsity_targets = self.sparsity_scheme_map.keys() - set(
            self.sparsity_ignore_list
        )
        sparsity_scheme: Optional[SparsityCompressionConfig] = None
        with suppress(ValueError):
            matched_target = find_matched_target(
                layer_name=layer_name,
                module=layer,
                targets=sparsity_targets,
                fused_mapping=self.packed_modules_mapping,
            )
            sparsity_scheme = self.sparsity_scheme_map[matched_target]

        if self.supports_cutlass_24(
            weight_quant=weight_quant,
            input_quant=input_quant,
            sparsity_scheme=sparsity_scheme,
        ):
            raise ImportError("CompressedTensors24 is not supported now")
        elif weight_quant is None:
            logger.warning_once(
                "Acceleration for non-quantized schemes is "
                "not supported by Compressed Tensors. "
                "Falling back to UnquantizedLinearMethod"
            )
            return None

        else:
            # Find the quant_scheme
            scheme = self._get_scheme_from_parts(  # type: ignore
                weight_quant=weight_quant,
                input_quant=input_quant,
                format=scheme_format,
            )

        # Raise error if device does not support the scheme
        # (e.g. fp8 needs ada lovelace)
        # Note: NPU devices do not support min_capability function
        if _is_cpu:
            if not isinstance(
                scheme, (CompressedTensorsW8A16Fp8, CompressedTensorsW8A8Int8)
            ):
                raise RuntimeError(
                    f"{scheme.__class__.__name__} is not supported on CPU "
                    "(no CPU kernel implementation)."
                )
        elif not _is_npu:
            self._check_scheme_supported(scheme.get_min_capability())
        logger.debug("Using scheme: %s for %s", scheme.__class__.__name__, layer_name)
        return scheme

    def get_lm_head_scheme(
        self, layer: torch.nn.Module, layer_name: Optional[str] = None
    ) -> Optional[CompressedTensorsLinearScheme]:
        """Resolve the scheme for a ParallelLMHead, or None if the checkpoint
        stores the head unquantized.

        The head is treated as quantized only when a config target names it by
        layer name (exact or ``re:`` regex, e.g. ``re:.*lm_head``). Module-type
        targets like ``Linear`` are not consulted: llm-compressor emits those
        for decoder linears, and checkpoints following the common convention
        leave the head out of both ``targets`` and ``ignore`` — matching by
        name keeps such heads on the unquantized path instead of tripping
        ``find_matched_target``'s unmatched-layer error.
        """
        if layer_name is None or not self.target_scheme_map:
            return None
        if should_ignore_layer(
            layer_name, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            return None
        # check_equal_or_regex_match also accepts dotted-suffix targets
        # (e.g. target "lm_head" for a "language_model.lm_head" prefix), which
        # find_matched_target's exact/regex name pass would miss — so the match
        # made here is carried through instead of being re-derived downstream.
        # When several config groups name the head, the first target in config
        # order wins — the same first-match rule find_matched_target applies
        # to every other layer.
        matched_target = next(
            (
                target
                for target in self.target_scheme_map
                if check_equal_or_regex_match(layer_name=layer_name, targets=[target])
            ),
            None,
        )
        if matched_target is None:
            return None
        weights = self.target_scheme_map[matched_target].get("weights")
        if (
            weights is not None
            and weights.block_structure
            and not _lm_head_supports_block_quant(layer, weights.block_structure[0])
        ):
            # The vocab-parallel weight loader can only shard a block
            # weight_scale when every TP rank's vocab slice aligns to block_n.
            raise NotImplementedError(
                "Block-quantized lm_head requires unpadded vocab shards aligned "
                "to the weight block size; otherwise use channel or tensor "
                "weight scales for the head."
            )
        return self.get_linear_scheme(
            layer=layer, layer_name=layer_name, matched_target=matched_target
        )

    # Calibration-only QuantizationArgs fields; the loader never reads them.
    _CALIBRATION_ONLY_ARGS = frozenset({"observer", "observer_kwargs"})

    # What the loader builds for a target: the group format with its top-level
    # fallback resolved, and the args without calibration-only fields.
    def _loaded_scheme_key(self, target: str) -> tuple:
        scheme = self.target_scheme_map[target]

        def args_key(args: Optional[QuantizationArgs]):
            if args is None:
                return None
            return args.model_dump(exclude=self._CALIBRATION_ONLY_ARGS)

        group_format = scheme.get("format")
        return (
            group_format if group_format is not None else self.quant_format,
            args_key(scheme.get("weights")),
            args_key(scheme.get("input_activations")),
        )

    def get_scheme_dict(
        self,
        layer: torch.nn.Module | type[torch.nn.Module],
        layer_name: str | None = None,
        matched_target: str | None = None,
    ) -> dict[str, QuantizationArgs | str | None] | None:
        """
        Extract the QuantizationArgs for a given layer.

        A caller that already resolved the layer's target (e.g. via
        suffix-aware matching) passes it as ``matched_target`` to skip
        ``find_matched_target``'s stricter exact/regex lookup.

        Returns:
            dict with {
                "weights": QuantizationArgs,
                "input_activations": QuantizationArgs | None,
                "format": str | None
            } | None
        """
        if should_ignore_layer(
            layer_name, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            return None

        # Will be empty for models with only sparsity
        if self.target_scheme_map:
            if matched_target is None:
                try:
                    matched_target = find_matched_target(
                        layer_name=layer_name,
                        module=layer,
                        targets=self.target_scheme_map.keys(),
                        fused_mapping=self.packed_modules_mapping,
                        scheme_key=self._loaded_scheme_key,
                    )
                except ValueError as err:
                    if (
                        self.ignore_unmatched_layers
                        and "Unable to find matching target" in str(err)
                    ):
                        return None
                    raise

            return self.target_scheme_map[matched_target]

        return None

    def get_cache_scale(self, name: str) -> Optional[str]:
        """
        Check whether the param name matches the format for k/v cache scales
        in compressed-tensors. If this is the case, return its equivalent
        param name expected by vLLM

        :param name: param name
        :return: matching param name for KV cache scale in vLLM
        """
        if name.endswith(".output_scale") and ".k_proj" in name:
            return name.replace(".k_proj.output_scale", ".attn.k_scale")
        if name.endswith(".output_scale") and ".v_proj" in name:
            return name.replace(".v_proj.output_scale", ".attn.v_scale")
        # If no matches, return None
        return None

    @staticmethod
    def supports_cutlass_24(
        weight_quant: Optional[QuantizationArgs],
        input_quant: Optional[QuantizationArgs],
        sparsity_scheme: Optional[SparsityCompressionConfig] = None,
    ) -> bool:
        """
        Check if the layer is supported by the Cutlass 2:4 Kernel
        Conditions:
            - Overarching condition: Sparsity Structure is 2:4
            - Unquantized cases are supported
            - Weight only quantization is not-supported
            - Supported weight quantization strategies are TENSOR and CHANNEL
            - Supported input quantization strategies are TENSOR and TOKEN
            - Only 8 bit quantization is supported

        :return: True if the layer is supported by the Cutlass 2:4 Kernel
            False otherwise
        """
        if sparsity_scheme is None:
            return False

        is_valid_sparsity_structure: bool = (
            sparsity_scheme.sparsity_structure == SparsityStructure.TWO_FOUR.value
        )

        valid_compressors = {
            CompressionFormat.dense.value,
            CompressionFormat.sparse_24_bitmask.value,
        }

        is_valid_sparsity = (
            is_valid_sparsity_structure and sparsity_scheme.format in valid_compressors
        )

        if not is_valid_sparsity:
            return False

        # Unquantized cases are supported
        if weight_quant is None and input_quant is None:
            return True

        # Weight only quantization is not-supported
        if weight_quant is not None and input_quant is None:
            return False

        supported_weight_quant_strategies = [
            QuantizationStrategy.TENSOR.value,
            QuantizationStrategy.CHANNEL.value,
        ]

        assert weight_quant is not None
        assert input_quant is not None
        if weight_quant.strategy not in supported_weight_quant_strategies:
            return False

        supported_input_quant_strategies = [
            QuantizationStrategy.TENSOR.value,
            QuantizationStrategy.TOKEN.value,
        ]

        if input_quant.strategy not in supported_input_quant_strategies:
            return False

        return weight_quant.num_bits == input_quant.num_bits == 8


class CompressedTensorsKVCacheMethod(BaseKVCacheMethod):
    """Load calibrated k_scale / v_scale from a compressed-tensors checkpoint
    that declares a ``kv_cache_scheme`` (static per-tensor FP8)."""

    def __init__(self, quant_config: CompressedTensorsConfig):
        assert self.is_supported_scheme(quant_config.kv_cache_scheme)
        super().__init__(quant_config)

    @staticmethod
    def is_supported_scheme(kv_cache_scheme: Dict[str, Any]) -> bool:
        """Static symmetric per-tensor FP8 — all BaseKVCacheMethod can
        represent. Dynamic schemes serialize no k_scale/v_scale tensors."""
        return (
            kv_cache_scheme.get("type") == "float"
            and kv_cache_scheme.get("num_bits") == 8
            and kv_cache_scheme.get("strategy") == "tensor"
            and kv_cache_scheme.get("symmetric", True)
            and not kv_cache_scheme.get("dynamic", False)
        )


class CompressedTensorsLinearMethod(SchemeLinearMethodMixin, LinearMethodBase):
    def __init__(self, quantization_config: CompressedTensorsConfig):
        self.quantization_config = quantization_config
        self.quant_config = quantization_config

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the linear into the caller-owned ``output`` (RowParallelLinear's
        ``output_tensor``). Schemes with ``apply_weights_into`` may write it
        directly; the others compute normally and copy."""
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        # layer.output_size, not weight.shape[0]: per-tensor / per-channel FP8
        # transpose the weight to [K, N] after loading
        rows = (x[0] if isinstance(x, tuple) else x).shape[:-1]
        expected = (*rows, layer.output_size)
        if output.shape != expected:
            raise ValueError(
                f"caller-owned linear output has shape {tuple(output.shape)}, "
                f"expected {expected}"
            )
        apply_weights_into = getattr(scheme, "apply_weights_into", None)
        if apply_weights_into is not None:
            return apply_weights_into(layer, x, output, bias=bias)
        return output.copy_(scheme.apply_weights(layer, x, bias=bias))


class CompressedTensorsFusedMoEMethod(FusedMoEMethodBase):
    def __init__(self, quantization_config: CompressedTensorsConfig):
        self.quantization_config = quantization_config
        self.quant_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.restore_weights_before_loading(layer)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """
        Use the CompressedTensorsScheme associated with each layer to create
        the necessary parameters for the layer. See LinearMethodBase for param
        details
        """
        self.load_up_proj_weight_first = layer.scheme.load_up_proj_weight_first
        layer.scheme.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        result = layer.scheme.create_moe_runner(layer, moe_runner_config)
        # Read by FusedMoE once the runner exists.
        self.fuse_routed_scaling_factor_in_topk = (
            layer.scheme.fuse_routed_scaling_factor_in_topk
        )
        self.runner = layer.scheme.runner
        return result

    def get_moe_runner_backend(self, layer):
        return layer.scheme.get_moe_runner_backend(layer)

    def get_triton_quant_info(self, layer: torch.nn.Module):
        return layer.scheme.get_triton_quant_info(layer)

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        return layer.scheme.get_marlin_quant_info(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        """
        Use the output of create_weights and the CompressedTensorsScheme
        associated with the layer to apply the forward pass with the
        layer input.  See LinearMethodBase for param details

        """
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights(layer, dispatch_output)

    def apply_weights_with_router_logits(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> torch.Tensor:
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights_with_router_logits(layer, dispatch_output)

    def apply_without_routing_weights(
        self,
        layer,
        hidden_states,
        hidden_states_scale,
        group_list_type,
        group_list,
        output_dtype,
    ):
        return layer.scheme.apply_without_routing_weights(
            layer,
            hidden_states,
            hidden_states_scale,
            group_list_type,
            group_list,
            output_dtype,
        )
