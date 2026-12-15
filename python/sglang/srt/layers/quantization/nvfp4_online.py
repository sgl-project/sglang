# Implementation details for online NVFP4 model serving from:
# - https://humansand.ai/blog/nvfp4-rl#a-pleasant-side-effect-online-nvfp4-serving
# - https://www.lmsys.org/blog/2026-07-29-mxfp8-nvfp4-rl#online-nvfp4-model-serving

from __future__ import annotations

import logging
import re
import threading
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.modelopt_utils import canonicalize_modelopt_quant_algo
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationModeCapabilities,
)
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    inverse_transform_scale_ue8m0,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    FP4_GEMM_ALIGNMENT,
    ModelOptFp4Config,
    ModelOptNvFp4FusedMoEMethod,
    ModelOptQuantConfig,
    fp4_gemm,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import (
    _module_path_match,
    is_layer_skipped,
    per_tensor_dequantize,
)
from sglang.srt.layers.utils.common import copy_or_rebind_param
from sglang.srt.utils.common import temp_set_env

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)
_nvfp4_weight_quantization_lock = threading.Lock()
_nvfp4_weight_quantization_users = 0
_nvfp4_weight_quantization_env = ExitStack()


@contextmanager
def _nvfp4_weight_quantization_scope():
    """Share the exact-math override across concurrent weight quantizers."""
    global _nvfp4_weight_quantization_users
    with _nvfp4_weight_quantization_lock:
        if _nvfp4_weight_quantization_users == 0:
            _nvfp4_weight_quantization_env.enter_context(
                temp_set_env(FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH="1")
            )
        _nvfp4_weight_quantization_users += 1
    # Quantizer work runs outside the lock.
    try:
        yield
    finally:
        with _nvfp4_weight_quantization_lock:
            _nvfp4_weight_quantization_users -= 1
            if _nvfp4_weight_quantization_users == 0:
                _nvfp4_weight_quantization_env.close()


NVFP4_MAX = float(torch.finfo(torch.float8_e4m3fn).max) * 6.0


class NvFp4OnlineConfig(ModelOptQuantConfig):
    """Load-time NVFP4 expert weights with online activation handling.

    `--quantization nvfp4_online` uses per-token FP32 activation scales by
    default. With `SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1`, the flashinfer_cutedsl
    and flashinfer_megamoe backends keep activations in BF16. Use `modelopt_fp4`
    for per-tensor FP32 activation scales or serialized NVFP4 checkpoints.
    This path converts BF16/FP16/FP8 MoE expert weights as they load, and BF16/FP16
    dense linear weights for dense models (MoE models opt in with
    SGLANG_NVFP4_ONLINE_DENSE_LINEAR).
    """

    # Marker consumed by the ModelOpt FP4 layout and the model loader. Serialized
    # NVFP4 checkpoints use ModelOptFp4Config instead.
    is_nvfp4_online = True
    is_checkpoint_nvfp4_serialized = False
    group_size = 16
    _use_per_token_activation = True

    @staticmethod
    def _normalize_ignored_layers(
        ignored_layers: Optional[List[str]],
    ) -> List[str]:
        if not ignored_layers:
            return []
        normalized_ignored_layers = []
        for layer in ignored_layers:
            base = layer.removeprefix("model.")
            normalized_ignored_layers.append(base)
            normalized_ignored_layers.append(f"model.{base}")
        return list(dict.fromkeys(normalized_ignored_layers))

    def __init__(
        self,
        exclude_modules: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        is_checkpoint_fp8_serialized: bool = False,
        activation_scheme: str = "dynamic",
        weight_block_size: Optional[List[int]] = None,
        use_mxfp8: bool = False,
    ) -> None:
        source_ignored_layers = self._normalize_ignored_layers(exclude_modules)
        fp4_ignored_layers = (
            [] if self._use_per_token_activation else list(source_ignored_layers)
        )
        if ignored_layers_str := envs.SGLANG_FP4_IGNORED_LAYERS.get():
            fp4_ignored_layers.extend(
                layer.strip()
                for layer in ignored_layers_str.split(",")
                if layer.strip()
            )
        fp4_ignored_layers = self._normalize_ignored_layers(fp4_ignored_layers)
        super().__init__(
            kv_cache_quant_algo=None,
            exclude_modules=source_ignored_layers,
            packed_modules_mapping=packed_modules_mapping or {},
        )
        self.fp4_ignored_layers = fp4_ignored_layers
        # NVFP4 weight scales are fixed at load time; FlashInfer computes one
        # FP32 activation scale per token at runtime.
        self.use_per_token_activation = self._use_per_token_activation
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.is_fp4_experts = False
        self.dequant_fp4_to_fp8 = False
        self.activation_scheme = activation_scheme
        self.weight_block_size = weight_block_size
        self.use_mxfp8 = use_mxfp8
        self.set_quantize_dense_linears(True)

    def set_quantize_dense_linears(self, quantize_dense_linears: bool) -> None:
        self.quantize_dense_linears = (
            quantize_dense_linears or envs.SGLANG_NVFP4_ONLINE_DENSE_LINEAR.get()
        )

    def converts_dense_linears(self) -> bool:
        return (
            self.use_per_token_activation
            and self.quantize_dense_linears
            and not self.is_checkpoint_fp8_serialized
        )

    def _is_fp4_ignored(self, prefix: str) -> bool:
        return any(
            _module_path_match(ignored, prefix) for ignored in self.fp4_ignored_layers
        ) or is_layer_skipped(
            prefix, self.fp4_ignored_layers, self.packed_modules_mapping
        )

    @classmethod
    def get_name(cls) -> str:
        return "nvfp4_online"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @classmethod
    def get_mode_capabilities(
        cls, method: Optional[str] = None
    ) -> QuantizationModeCapabilities:
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
            requantization_sources=frozenset({"fp8", "modelopt_fp8"}),
        )

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> NvFp4OnlineConfig:
        quant_method = str(config.get("quant_method", "")).lower()
        use_mxfp8 = "mxfp8" in quant_method
        is_checkpoint_fp8_serialized = "fp8" in quant_method or use_mxfp8
        ignored_layers = (
            config.get("ignore")
            or config.get("ignored_layers")
            or config.get("modules_to_not_convert")
        )
        if isinstance(ignored_layers, str):
            ignored_layers = [ignored_layers]
        return cls(
            exclude_modules=ignored_layers,
            packed_modules_mapping=config.get("packed_modules_mapping"),
            is_checkpoint_fp8_serialized=is_checkpoint_fp8_serialized,
            activation_scheme=config.get("activation_scheme", "dynamic"),
            weight_block_size=config.get("weight_block_size"),
            use_mxfp8=use_mxfp8,
        )

    @classmethod
    def from_online_config(
        cls,
        method: str,
        *,
        model_config: Optional[ModelConfig] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        source_quant_config: Optional[Dict[str, Any]] = None,
    ) -> NvFp4OnlineConfig:
        if method not in ("nvfp4", "nvfp4_online"):
            raise ValueError(
                f"{cls.__name__} does not support online quantization method {method!r}."
            )
        if source_quant_config is not None:
            config = dict(source_quant_config)
            quant_method = str(config.get("quant_method", "")).lower()
            if quant_method in ("", "modelopt"):
                canonical = canonicalize_modelopt_quant_algo(config.get("quant_algo"))
                if canonical is not None:
                    config["quant_method"] = canonical
                    quant_method = canonical
            is_embedded_draft_source = bool(
                getattr(model_config, "is_draft_model", False)
                and quant_method in ("modelopt_fp4", "modelopt_mixed")
            )
            if is_embedded_draft_source:
                return cls(packed_modules_mapping=packed_modules_mapping)
            if not cls.get_mode_capabilities(method).supports_requantization_from(
                quant_method
            ):
                raise NotImplementedError(
                    f"Online {method} requantization from {quant_method!r} is not supported."
                )
            if packed_modules_mapping is not None:
                config["packed_modules_mapping"] = packed_modules_mapping
            return cls.from_config(config)
        return cls(packed_modules_mapping=packed_modules_mapping)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod

        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return UnquantizedLinearMethod()
            if self._is_fp4_ignored(prefix):
                if self.is_checkpoint_fp8_serialized:
                    return Fp8LinearMethod(self)
                return UnquantizedLinearMethod()
            if self.converts_dense_linears():
                return NvFp4OnlineLinearMethod()
            if self.is_checkpoint_fp8_serialized:
                return Fp8LinearMethod(self)
            return UnquantizedLinearMethod()
        if isinstance(layer, FusedMoE):
            source_layer_ignored = is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix)
            if source_layer_ignored and not self.use_per_token_activation:
                return None
            if self._is_fp4_ignored(prefix):
                if self.is_checkpoint_fp8_serialized and not source_layer_ignored:
                    return Fp8MoEMethod(self)
                return None
            return ModelOptNvFp4OnlineFusedMoEMethod(self, prefix)
        return None


class NvFp4OnlineLinearMethod(LinearMethodBase):
    def __init__(self) -> None:
        backend = get_fp4_gemm_runner_backend()
        if not backend.is_flashinfer_cutedsl():
            raise ValueError(
                "--quantization nvfp4_online converts dense linear layers with "
                "per-token activation scales, which only --fp4-gemm-backend "
                f"flashinfer_cutedsl (or auto) supports; got {backend.value}. "
                "For MoE models, unset SGLANG_NVFP4_ONLINE_DENSE_LINEAR to keep "
                "dense linears in source precision."
            )
        self.fallback = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.nvfp4_online_quantized = (
            params_dtype in (torch.bfloat16, torch.float16)
            and sum(output_partition_sizes) % FP4_GEMM_ALIGNMENT == 0
            and input_size_per_partition % FP4_GEMM_ALIGNMENT == 0
        )
        if not layer.nvfp4_online_quantized:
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
        weight_shape = (sum(output_partition_sizes), input_size_per_partition)
        layer._orig_weight_shape = weight_shape
        layer._orig_weight_dtype = params_dtype
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(*weight_shape, dtype=params_dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=extra_weight_attrs.get("weight_loader"),
            ),
        )

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if not layer.nvfp4_online_quantized:
            return
        if (
            layer.weight.data.shape == layer._orig_weight_shape
            and layer.weight.data.dtype == layer._orig_weight_dtype
        ):
            return
        layer._packed_weight_buf = layer.weight.data
        layer.weight.data = torch.empty(
            *layer._orig_weight_shape,
            dtype=layer._orig_weight_dtype,
            device=layer.weight.device,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not layer.nvfp4_online_quantized:
            self.fallback.process_weights_after_loading(layer)
            return
        if layer.weight.data.dtype == torch.uint8:
            return

        from flashinfer import NVFP44Over6Config, SfLayout, nvfp4_quantize

        weight = layer.weight.data
        nvfp4_4over6_config = NVFP44Over6Config(
            e4m3_max=448, err_mode="MSE", err_use_fast_math=True
        )
        weight_amax = weight.abs().nan_to_num().amax().float()
        weight_scale_2 = torch.where(
            weight_amax > 0, weight_amax / NVFP4_MAX, torch.ones_like(weight_amax)
        )
        with _nvfp4_weight_quantization_scope():
            weight_fp4, weight_scale = nvfp4_quantize(
                weight,
                1.0 / weight_scale_2,
                sfLayout=SfLayout.layout_128x4,
                backend="cute-dsl",
                nvfp4_4over6=nvfp4_4over6_config,
            )

        packed_buf = getattr(layer, "_packed_weight_buf", None)
        if (
            packed_buf is not None
            and packed_buf.shape == weight_fp4.shape
            and packed_buf.dtype == weight_fp4.dtype
            and packed_buf.device == weight_fp4.device
        ):
            packed_buf.copy_(weight_fp4)
            layer.weight.data = packed_buf
            layer._packed_weight_buf = None
        else:
            copy_or_rebind_param(layer, "weight", weight_fp4)
        copy_or_rebind_param(layer, "weight_scale", weight_scale)
        copy_or_rebind_param(layer, "weight_scale_2", weight_scale_2.reshape(1))
        copy_or_rebind_param(
            layer,
            "input_global_scale_inv",
            torch.full(
                (1,), 1.0 / NVFP4_MAX, dtype=torch.float32, device=weight.device
            ),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not layer.nvfp4_online_quantized:
            return self.fallback.apply(layer, x, bias)

        from flashinfer import SfLayout, nvfp4_quantize

        out_features = layer.weight.shape[0]
        x_2d = x.reshape(-1, x.shape[-1])
        x_fp4, x_scale, alpha = nvfp4_quantize(
            x_2d,
            layer.input_global_scale_inv,
            sfLayout=SfLayout.layout_128x4,
            per_token_activation=True,
            backend="cute-dsl",
            out_scale=layer.weight_scale_2,
            # FlashInfer < 0.7.6 (flashinfer#7288): scalar-alpha PDL race on bs=1 CUDA graph.
            enable_pdl=False if x_2d.shape[0] == 1 else None,
        )
        out = fp4_gemm(
            x_fp4,
            layer.weight.T,
            x_scale,
            layer.weight_scale.T,
            alpha,
            x.dtype,
            out_features,
        )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], out_features)


class _ModelOptFp4OnlineConfig(NvFp4OnlineConfig):
    """`modelopt_fp4` adapter for online per-tensor activation scaling."""

    is_nvfp4_online = False
    _use_per_token_activation = False

    @classmethod
    def get_mode_capabilities(
        cls, method: Optional[str] = None
    ) -> QuantizationModeCapabilities:
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
            requantization_sources=frozenset({"fp8"}),
        )

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return ModelOptFp4Config.get_supported_act_dtypes()

    @classmethod
    def get_min_capability(cls) -> int:
        return ModelOptFp4Config.get_min_capability()

    @classmethod
    def from_online_config(
        cls,
        method: str,
        *,
        model_config: Optional[ModelConfig] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        source_quant_config: Optional[Dict[str, Any]] = None,
    ) -> _ModelOptFp4OnlineConfig:
        if method != "modelopt_fp4":
            raise ValueError(
                f"{cls.__name__} does not support online quantization method {method!r}."
            )
        if source_quant_config is not None:
            quant_method = str(source_quant_config.get("quant_method", "")).lower()
            if quant_method != "fp8":
                raise NotImplementedError(
                    f"Online modelopt_fp4 requantization from {quant_method!r} is not supported."
                )
            config = dict(source_quant_config)
            if packed_modules_mapping is not None:
                config["packed_modules_mapping"] = packed_modules_mapping
            return cls.from_config(config)
        return cls(packed_modules_mapping=packed_modules_mapping)


def make_modelopt_fp4_online_config(
    packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
) -> ModelOptQuantConfig:
    return _ModelOptFp4OnlineConfig(
        packed_modules_mapping=packed_modules_mapping,
    )


def make_modelopt_fp4_online_config_from_fp8(
    config: Dict[str, Any],
) -> ModelOptQuantConfig:
    return _ModelOptFp4OnlineConfig.from_config(config)


class ModelOptNvFp4OnlineFusedMoEMethod(ModelOptNvFp4FusedMoEMethod):
    """MoE method that converts source expert weights to NVFP4 during loading."""

    def __init__(self, quant_config: NvFp4OnlineConfig, layer_prefix: str):
        super().__init__(quant_config)
        self.layer_prefix = layer_prefix
        layer_match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_prefix)
        self.layer_log_name = (
            f"layer {layer_match.group(1)} ({layer_prefix})"
            if layer_match is not None
            else layer_prefix
        )
        if quant_config.use_per_token_activation and not (
            self.enable_flashinfer_trtllm_moe
            or self._is_cutedsl_v2_standard
            or (
                get_moe_runner_backend().is_flashinfer_megamoe()
                and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
            )
        ):
            raise ValueError(
                "--quantization nvfp4_online supports flashinfer_trtllm, "
                "flashinfer_trtllm_routed, or flashinfer_cutedsl with no A2A "
                "or FlashInfer A2A, or flashinfer_megamoe with "
                "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1. "
                "Use --quantization modelopt_fp4 for "
                "per-tensor FP32 activation scales."
            )

    def prepare_weight_loader(self, layer, weight_loader):
        """Wrap the MoE weight loader with load-time NVFP4 conversion."""
        fp8_dequantizer = (
            self._dequantize_fp8_weight
            if self.quant_config.is_checkpoint_fp8_serialized
            else None
        )
        return self.get_online_weight_loader(
            layer,
            weight_loader,
            layer_log_name=self.layer_log_name,
            fp8_dequantizer=fp8_dequantizer,
        )

    def _uses_serialized_fp8_source(self) -> bool:
        return self.quant_config.is_checkpoint_fp8_serialized

    @staticmethod
    def _quantize_weight_nvfp4(
        weight: torch.Tensor,
        weight_scale_2: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return packed NVFP4 weight, block scales, and per-tensor decode scale.

        The weight scale is static and per tensor. Callers pass an existing
        scale when multiple shards must share one global scale, for example the
        gated w1/w3 pair.
        """
        from flashinfer import NVFP44Over6Config, SfLayout, nvfp4_quantize

        if weight.ndim != 2:
            raise ValueError(
                "Online NVFP4 weight conversion expects 2D expert weights, "
                f"got shape {tuple(weight.shape)}."
            )
        if not weight.is_floating_point():
            raise ValueError(
                "Online NVFP4 weight conversion expects floating-point source "
                f"expert weights, got dtype {weight.dtype}. Serialized packed "
                "FP4 weights must use --quantization modelopt_fp4."
            )
        if weight.shape[-1] % 16 != 0:
            raise ValueError(
                "Online NVFP4 weight conversion requires expert weight K to be "
                f"a multiple of 16, got shape {tuple(weight.shape)}."
            )

        # Pin the weight recipe independently of the activation quantization
        # environment, including the E4M3 maximum used by the global scale.
        nvfp4_4over6_config = NVFP44Over6Config(
            e4m3_max=448, err_mode="MSE", err_use_fast_math=True
        )
        if weight_scale_2 is None:
            # weight_scale_2 is the NVFP4 decode scale. FlashInfer consumes its
            # reciprocal as the global encode scale, matching 448 * 6 / amax.
            weight_amax = (
                weight.abs()
                .nan_to_num()
                .amax()
                .to(device=weight.device, dtype=torch.float32)
            )
            fp8_fp4_max = nvfp4_4over6_config.e4m3_max * 6.0
            weight_scale_2 = torch.where(
                weight_amax > 0,
                weight_amax / fp8_fp4_max,
                torch.ones_like(weight_amax),
            )
        else:
            weight_scale_2 = weight_scale_2.to(
                device=weight.device, dtype=torch.float32
            )
        # FlashInfer still uses an environment flag for exact FP4 math.
        with _nvfp4_weight_quantization_scope():
            fp4_weight, weight_sf = nvfp4_quantize(
                weight.contiguous(),
                1.0 / weight_scale_2,
                sfLayout=SfLayout.layout_linear,
                backend="cute-dsl",
                nvfp4_4over6=nvfp4_4over6_config,
            )
        rows, cols = weight.shape
        weight_sf = weight_sf.view(torch.float8_e4m3fn).reshape(rows, cols // 16)
        return (
            fp4_weight.reshape(rows, cols // 2),
            weight_sf.contiguous(),
            weight_scale_2,
        )

    @staticmethod
    def _is_fp8_weight(weight: torch.Tensor) -> bool:
        fp8_dtypes = {
            dtype
            for dtype in (
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "float8_e5m2", None),
            )
            if dtype is not None
        }
        return weight.dtype in fp8_dtypes

    @staticmethod
    def _is_fp8_weight_scale_name(weight_name: str) -> bool:
        return "weight_scale" in weight_name and "weight_scale_2" not in weight_name

    def _dequantize_fp8_weight(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        if self.quant_config.use_mxfp8:
            raise ValueError(
                "Online NVFP4 weight conversion does not support "
                "requantization from MXFP8 expert checkpoints."
            )

        weight = weight.to(device).contiguous()
        weight_scale = weight_scale.to(device=device).contiguous()
        if weight_scale.dtype == torch.int32:
            weight_scale = inverse_transform_scale_ue8m0(
                weight_scale, mn=weight.shape[-2]
            )
        weight_scale = weight_scale.to(dtype=torch.float32).contiguous()

        if weight_scale.numel() == 1 or self.quant_config.weight_block_size is None:
            return (
                per_tensor_dequantize(weight, weight_scale)
                .to(torch.bfloat16)
                .contiguous()
            )

        return block_quant_dequant(
            weight,
            weight_scale,
            self.quant_config.weight_block_size,
            torch.bfloat16,
        ).contiguous()

    @staticmethod
    def _should_skip_loaded_expert(
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
        expert_id: Optional[int],
    ) -> bool:
        if expert_id is None:
            return False
        if getattr(param, "_sglang_require_global_experts", False):
            return False
        # With EPLB or explicit expert placement, logical expert IDs can map to
        # one or more physical experts. Let the canonical MoE loader do that
        # mapping instead of pre-skipping from the trivial EP layout.
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

        if get_global_expert_location_metadata() is not None:
            return False
        return layer._map_global_expert_id_to_local_expert_id(expert_id) == -1

    @staticmethod
    def _scale_weight_name(weight_name: str) -> str:
        if "weight" in weight_name:
            prefix, suffix = weight_name.rsplit("weight", 1)
            return f"{prefix}weight_scale{suffix}"
        return f"{weight_name}.weight_scale"

    @staticmethod
    def _scale_2_weight_name(weight_name: str) -> str:
        if "weight" in weight_name:
            prefix, suffix = weight_name.rsplit("weight", 1)
            return f"{prefix}weight_scale_2{suffix}"
        return f"{weight_name}.weight_scale_2"

    @classmethod
    def get_online_weight_loader(
        cls,
        layer,
        original_weight_loader,
        *,
        layer_log_name: str,
        fp8_dequantizer: Optional[Callable],
    ):
        """Wrap the normal MoE loader with load-time NVFP4 conversion.

        The wrapper quantizes each eligible expert shard as soon as the loader
        sees enough source data, which avoids materializing and then converting
        the full checkpoint. FP8 checkpoints stream weight and scale tensors
        separately, so those pairs are staged until both sides have arrived.
        """
        from sglang.srt.model_loader.weight_utils import RUNAI_STREAMER_TENSOR_ATTR

        def own_pending_tensor(tensor: torch.Tensor) -> torch.Tensor:
            # RunAI reuses its buffers between yields; paired tensors can cross files.
            if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False) or getattr(
                tensor.untyped_storage(), RUNAI_STREAMER_TENSOR_ATTR, False
            ):
                return tensor.detach().to("cpu", copy=True)
            return tensor

        pending_w13_weights = {}
        pending_w13_lock = threading.Lock()
        pending_fp8_weights = {}
        pending_fp8_weight_scales = {}
        pending_fp8_lock = threading.Lock()
        quantization_log_lock = threading.Lock()
        did_log_quantization = False

        def log_quantization_start() -> None:
            nonlocal did_log_quantization
            if did_log_quantization:
                return
            with quantization_log_lock:
                if did_log_quantization:
                    return
                logger.info(
                    "Running online NVFP4 quantization for MoE expert weights in %s.",
                    layer_log_name,
                )
                did_log_quantization = True

        def store_quantized_weight(
            param: torch.nn.Parameter,
            fp4_weight: torch.Tensor,
            weight_scale: torch.Tensor,
            weight_scale_2: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: Optional[int],
        ) -> None:
            original_weight_loader(
                param,
                fp4_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )

            scale_param = (
                layer.w13_weight_scale
                if shard_id in ("w1", "w3")
                else layer.w2_weight_scale
            )
            original_weight_loader(
                scale_param,
                weight_scale,
                weight_name=cls._scale_weight_name(weight_name),
                shard_id=shard_id,
                expert_id=expert_id,
            )
            scale_2_param = (
                layer.w13_weight_scale_2
                if shard_id in ("w1", "w3")
                else layer.w2_weight_scale_2
            )
            original_weight_loader(
                scale_2_param,
                weight_scale_2,
                weight_name=cls._scale_2_weight_name(weight_name),
                shard_id=shard_id,
                expert_id=expert_id,
            )

        def process_loaded_weight(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: Optional[int],
        ) -> None:
            log_quantization_start()
            if shard_id == "w2" or not layer.moe_runner_config.is_gated:
                loaded_weight = loaded_weight.to(param.device)
                fp4_weight, weight_scale, weight_scale_2 = cls._quantize_weight_nvfp4(
                    loaded_weight
                )
                store_quantized_weight(
                    param,
                    fp4_weight,
                    weight_scale,
                    weight_scale_2,
                    weight_name,
                    shard_id,
                    expert_id,
                )
                return

            pending_key = expert_id
            with pending_w13_lock:
                pending = pending_w13_weights.pop(pending_key, None)
                if pending is None:
                    pending_w13_weights[pending_key] = (
                        param,
                        own_pending_tensor(loaded_weight),
                        weight_name,
                        shard_id,
                        expert_id,
                    )
                    return

            (
                pending_param,
                pending_weight,
                pending_name,
                pending_shard_id,
                pending_eid,
            ) = pending
            if pending_shard_id == shard_id:
                raise ValueError(
                    "Online NVFP4 weight conversion expects paired w1/w3 expert "
                    f"weights, got two {shard_id} tensors for expert {expert_id}."
                )
            pending_weight = pending_weight.to(param.device)
            loaded_weight = loaded_weight.to(param.device)
            pending_rows = pending_weight.shape[0]
            loaded_rows = loaded_weight.shape[0]
            # Quantize the gated pair together so w1/w3 share one amax-derived
            # per-tensor FP32 scale, matching the serialized NVFP4 convention.
            fp4_weight, weight_scale, weight_scale_2 = cls._quantize_weight_nvfp4(
                torch.cat([pending_weight, loaded_weight], dim=0)
            )
            pending_fp4_weight, loaded_fp4_weight = fp4_weight.split(
                [pending_rows, loaded_rows], dim=0
            )
            pending_weight_scale, loaded_weight_scale = weight_scale.split(
                [pending_rows, loaded_rows], dim=0
            )
            store_quantized_weight(
                pending_param,
                pending_fp4_weight.contiguous(),
                pending_weight_scale.contiguous(),
                weight_scale_2,
                pending_name,
                pending_shard_id,
                pending_eid,
            )
            store_quantized_weight(
                param,
                loaded_fp4_weight.contiguous(),
                loaded_weight_scale.contiguous(),
                weight_scale_2,
                weight_name,
                shard_id,
                expert_id,
            )

        def process_fp8_weight(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: Optional[int],
        ) -> None:
            if not cls._is_fp8_weight(loaded_weight):
                process_loaded_weight(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )
                return
            if fp8_dequantizer is None:
                raise ValueError(
                    "Online NVFP4 weight conversion received an FP8 expert "
                    "weight, but the checkpoint quantization config does not "
                    "declare serialized FP8 weights."
                )

            key = (expert_id, shard_id)
            with pending_fp8_lock:
                weight_scale = pending_fp8_weight_scales.pop(key, None)
                if weight_scale is None:
                    pending_fp8_weights[key] = (
                        param,
                        own_pending_tensor(loaded_weight),
                        weight_name,
                        shard_id,
                        expert_id,
                    )
                    return

            log_quantization_start()
            loaded_weight = fp8_dequantizer(loaded_weight, weight_scale, param.device)
            process_loaded_weight(
                param, loaded_weight, weight_name, shard_id, expert_id
            )

        def process_fp8_weight_scale(
            loaded_weight: torch.Tensor,
            shard_id: str,
            expert_id: Optional[int],
        ) -> None:
            key = (expert_id, shard_id)
            with pending_fp8_lock:
                pending = pending_fp8_weights.pop(key, None)
                if pending is None:
                    pending_fp8_weight_scales[key] = own_pending_tensor(loaded_weight)
                    return

            log_quantization_start()
            (
                pending_param,
                pending_weight,
                pending_name,
                pending_shard_id,
                pending_eid,
            ) = pending
            if fp8_dequantizer is None:
                raise ValueError(
                    "Online NVFP4 weight conversion received an FP8 expert "
                    "weight, but the checkpoint quantization config does not "
                    "declare serialized FP8 weights."
                )
            loaded_weight = fp8_dequantizer(
                pending_weight, loaded_weight, pending_param.device
            )
            process_loaded_weight(
                pending_param,
                loaded_weight,
                pending_name,
                pending_shard_id,
                pending_eid,
            )

        def nvfp4_online_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: Optional[int],
        ):
            if shard_id not in ("w1", "w2", "w3"):
                original_weight_loader(
                    param,
                    loaded_weight,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
                return
            if cls._should_skip_loaded_expert(layer, param, expert_id):
                return

            # FP8 activation scales do not describe the requantized NVFP4 input.
            if fp8_dequantizer is not None and "input_scale" in weight_name:
                return

            if cls._is_fp8_weight_scale_name(weight_name):
                process_fp8_weight_scale(loaded_weight, shard_id, expert_id)
                return

            if "weight" in weight_name:
                process_fp8_weight(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )
                return

            original_weight_loader(
                param,
                loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )

        return nvfp4_online_weight_loader


def make_nvfp4_online_weight_loader(
    *,
    layer: torch.nn.Module,
    original_weight_loader: Callable,
) -> Callable:
    """Wrap a MoE weight loader with load-time NVFP4 conversion."""
    return ModelOptNvFp4OnlineFusedMoEMethod.get_online_weight_loader(
        layer,
        original_weight_loader,
        layer_log_name="MoE layer",
        fp8_dequantizer=None,
    )
