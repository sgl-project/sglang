# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/base_config.py
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

import torch
from torch import nn

from sglang.srt.layers.modelopt_utils import canonicalize_modelopt_quant_algo

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackendLike, RoutingMethodType
    from sglang.srt.model_loader.auto_loader import WeightsMapper


class QuantizeMethodBase(ABC):
    """Base class for different quantized methods."""

    def create_weights(
        self, layer: torch.nn.Module, *weight_args, **extra_weight_attrs
    ):
        """Create weights for a layer.

        The weights will be set as attributes of the layer."""
        raise NotImplementedError()

    @abstractmethod
    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.

        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError()

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Process the weight after loading.

        This can be used for example, to transpose weights for computation.
        """
        return

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        """Undo an in-place repack so checkpoint-format weights can be loaded again.

        Needed only when `process_weights_after_loading` changes parameter shapes.
        """
        return


class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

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
        """Create weights for a linear layer.
           The weights will be set as attributes of the layer.

        Args:
            layer: The layer that is using the LinearMethodBase factory.
            input_size_per_partition: Size of the weight input dim on rank X.
            output_partition_sizes: Sizes of the output dim of each logical
                weight on rank X. E.g., output_partition_sizes for QKVLinear
                is a list contains the width of Wq, Wk, Wv on rank X.
            input_size: Size of the input dim of the weight across all ranks.
            output_size: Size of the output dim of the weight across all ranks.
            params_dtype: Datatype of the parameters.
        """
        raise NotImplementedError()

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.
        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError()


class SchemeLinearMethodMixin:
    """Linear methods whose quantization scheme is attached to each layer."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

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
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.scheme.create_weights(
            layer=layer,
            input_size=input_size,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights(layer, x, bias=bias)


class FusedMoEMethodBase(QuantizeMethodBase):
    runner: MoeRunner | None = None
    _bi_state: Optional[object] = None

    def maybe_restore_flashinfer_bi_w13_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
    ) -> None:
        if self._bi_state is not None:
            self._bi_state.maybe_restore_for_param_load(
                layer, param, layer.moe_runner_config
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
        raise NotImplementedError

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        raise NotImplementedError

    def get_moe_runner_backend(
        self, layer: torch.nn.Module
    ) -> MoeRunnerBackendLike | None:
        """Return the execution contract after create_moe_runner.

        None declares a direct kernel consuming standard TopK with local IDs.
        Override when apply uses a different path from the owned runner.
        """
        return self.runner.runner_backend if self.runner is not None else None

    def get_moe_routing_method_type(
        self, layer: torch.nn.Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        """Return the routing policy consumed by the selected execution path."""
        return requested_method

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        raise NotImplementedError

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        """Return a ``TritonMoeQuantInfo`` describing the quantisation state
        stored on *layer*.

        The LoRA MoE runner calls this so that ``invoke_fused_moe_kernel``
        receives the correct flags / scales / block-shape for the base
        weights.  Each quantisation method must override this with the
        same construction it already uses inside ``apply()``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement get_triton_quant_info()"
        )

    def get_moe_quant_info(
        self, layer: torch.nn.Module, runner_backend: MoeRunnerBackendLike
    ) -> MoeQuantInfo:
        if runner_backend.is_triton():
            return self.get_triton_quant_info(layer)
        raise NotImplementedError(
            f"{type(self).__name__} does not expose quant info for {runner_backend.value!r}"
        )


@dataclass(frozen=True)
class QuantizationModeCapabilities:
    """Mode capabilities for a quantization method registration."""

    supports_offline: bool = True
    supports_online: bool = False
    requantization_sources: frozenset[str] = frozenset()

    @property
    def is_online_only_requantizer(self) -> bool:
        return not self.supports_offline and bool(self.requantization_sources)

    def supports_requantization_from(self, source_format: str) -> bool:
        return source_format.lower() in self.requantization_sources


class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    mode_capabilities = QuantizationModeCapabilities()
    weight_block_size: Optional[List[int]] = None
    # None means the global default applies; a config sets it to decide for
    # itself whether its MXFP8 weights are converted to block-FP8 at load.
    convert_mxfp8_to_block_fp8: Optional[bool] = None
    # Set by the model loader from the model class's ``quantize_while_loading``: the
    # model neither reads nor rewrites its linear weights between construction and
    # ``process_weights_after_loading`` (no packing in ``__init__``, no folding or
    # absorption in ``load_weights`` / ``post_load_weights``), so a method may
    # quantize each weight as soon as it is loaded.
    model_quantize_while_loading: bool = False
    # Why a model built with this config rejects online weight updates; None
    # means it accepts them.
    derived_weight_cache_error: Optional[str] = None

    def __init__(self):
        super().__init__()
        # mapping is updated by models as they initialize
        self.packed_modules_mapping: Dict[str, List[str]] = dict()

    def update_packed_modules_mapping(self, mapping: Dict[str, List[str]]) -> None:
        self.packed_modules_mapping = mapping

    def can_fuse_shared_expert(self) -> bool:
        """Whether shared experts can fuse into the routed-expert FusedMoE."""
        return True

    @abstractmethod
    def get_name(self) -> str:
        """Name of the quantization method."""
        raise NotImplementedError()

    @abstractmethod
    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        """List of supported activation dtypes."""
        raise NotImplementedError()

    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        """Minimum GPU capability to support the quantization method.

        E.g., 70 for Volta, 75 for Turing, 80 for Ampere.
        This requirement is due to the custom CUDA kernels used by the
        quantization method.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def get_config_filenames() -> List[str]:
        """List of filenames to search for in the model directory."""
        raise NotImplementedError()

    @classmethod
    def get_mode_capabilities(
        cls, method: Optional[str] = None
    ) -> QuantizationModeCapabilities:
        """Declare offline, online, and requantization mode capabilities."""
        return cls.mode_capabilities

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> QuantizationConfig:
        """Create a config class from the model's quantization config."""
        raise NotImplementedError()

    @classmethod
    def from_online_config(
        cls,
        method: str,
        *,
        model_config: Optional[ModelConfig] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        source_quant_config: Optional[Dict[str, Any]] = None,
    ) -> QuantizationConfig:
        """Build a runtime config. Requantizers override this to parse source metadata."""
        if not cls.get_mode_capabilities(method).supports_online:
            raise NotImplementedError(
                f"{cls.__name__} does not support online weight quantization for method {method!r}."
            )
        config = cls._new_online_config(method)
        if packed_modules_mapping:
            config.update_packed_modules_mapping(packed_modules_mapping)
        return config

    @classmethod
    def _new_online_config(cls, method: str) -> QuantizationConfig:
        """Default constructor for methods with a single registered name."""
        config = cls()
        if method != config.get_name():
            raise ValueError(
                f"Unsupported online method {method!r} for {cls.__name__}."
            )
        return config

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> Optional[str]:
        """
        Detects if this quantization method can support a given checkpoint
        format by overriding the user specified quantization method --
        this method should only be overwritten by subclasses in exceptional
        circumstances
        """
        return None

    @classmethod
    def _modelopt_override_quantization_method(
        cls, hf_quant_config, user_quant
    ) -> Optional[str]:
        """Shared ModelOpt quantization method override logic."""
        if hf_quant_config is None:
            return None

        # If the user explicitly requested an online-only requantization (e.g.
        # quark_mxfp4 on top of an NVFP4 checkpoint), do not override it back
        # to the source format.
        from sglang.srt.layers.quantization import (
            QUANTIZATION_METHODS,
            get_quantization_capabilities,
        )

        if user_quant in QUANTIZATION_METHODS:
            if get_quantization_capabilities(user_quant).is_online_only_requantizer:
                return None

        # Check if this is a ModelOpt config
        quant_algo = hf_quant_config.get("quant_algo", "").upper()

        # If user specified generic "modelopt", auto-detect the specific method
        if user_quant == "modelopt":
            canonical_method = canonicalize_modelopt_quant_algo(quant_algo)
            if canonical_method is not None:
                return canonical_method

        # The hf_quant_config may be a parsed quant config, so we need to check the
        # quant_method.
        if hf_quant_config.get("quant_method", "") == "modelopt_fp8":
            return "modelopt_fp8"
        elif hf_quant_config.get("quant_method", "") == "modelopt_fp4":
            return "modelopt_fp4"

        return None

    @staticmethod
    def get_from_keys(config: Dict[str, Any], keys: List[str]) -> Any:
        """Get a value from the model's quantization config."""
        for key in keys:
            if key in config:
                return config[key]
        raise ValueError(
            f"Cannot find any of {keys} in the model's quantization config."
        )

    @staticmethod
    def get_from_keys_or(config: Dict[str, Any], keys: List[str], default: Any) -> Any:
        """Get a optional value from the model's quantization config."""
        try:
            return QuantizationConfig.get_from_keys(config, keys)
        except ValueError:
            return default

    @abstractmethod
    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        """Get the quantize method to use for the quantized layer.

        Args:
            layer: The layer for the quant method.
            prefix: The full name of the layer in the state dict
        Returns:
            The quantize method. None if the given layer doesn't support quant
            method.
        """
        raise NotImplementedError()

    def is_linear_unquantized(self, prefix: str) -> bool:
        """Whether a linear layer at ``prefix`` keeps its checkpoint precision.

        A query for deciding module layouts before layers are built, so an
        override must not register ``prefix`` as a quantized layer.
        """
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return isinstance(
            self.get_quant_method(LinearBase(1, 1), prefix=prefix),
            UnquantizedLinearMethod,
        )

    @abstractmethod
    def get_scaled_act_names(self) -> List[str]:
        """Returns the activation function names that should be post-scaled.

        For now, this is only used by AWQ.
        """
        raise NotImplementedError()

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):  # noqa: B027
        """
        Interface for models to update module names referenced in
        quantization configs in order to reflect the sglang model structure
        :param hf_to_sglang_mapper: maps from hf model structure (the assumed
            structure of the qconfig) to sglang model structure
        """
        pass


def method_has_implemented_embedding(method_class: Type[QuantizeMethodBase]) -> bool:
    """
    Not all quant methods have embedding implemented, so we need to check that
    it exists for our given method. We check this by making sure the function
    has been changed from the base implementation.
    """
    base_embedding = inspect.getattr_static(QuantizeMethodBase, "embedding", None)
    class_embedding = inspect.getattr_static(method_class, "embedding", None)

    return class_embedding is not None and class_embedding is not base_embedding
