"""Config-driven quantized FusedMoE methods for NPU.

The kernels quantize BF16/FP16 experts at load time or reuse serialized
MXFP8 weights. ModelSlim checkpoints use the same kernels via separate schemes.

Kept out of ``moe_methods.py`` because ``unquant.py`` imports that module at
module scope, so subclassing ``UnquantizedFusedMoEMethod`` there would be a
circular import.
"""

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUMXFP8MoEMethod,
    NPUW4A4MXFP4MoEMethod,
    NPUW4A8MXFP4MoEMethod,
)
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.quantization.online_weight_loader import (
    NPUOnlineMoEWeightLoader,
)
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


class NPUMXFP8OnlineMoEMethod(UnquantizedFusedMoEMethod):
    """Quantize BF16 experts to MXFP8 after loading."""

    def __init__(self, quant_config: Optional["QuantizationConfig"] = None):
        super().__init__()
        self.quant_config = quant_config

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            # Not merely a wrong-runner check. Because this method subclasses
            # UnquantizedFusedMoEMethod it matches FusedMoE's shard-swap list, so
            # a flashinfer backend would make the weight loader exchange the
            # w1/w3 shards ("flashinfer assumes w31 format"). Every expert would
            # then load with gate and up swapped, and gmm1's fused swiglu would
            # compute silu(up) * gate — no error, just degenerate output.
            raise ValueError(
                "MXFP8 MoE on Ascend requires --moe-runner-backend 'auto' or "
                f"'ascend', got {backend.value!r}."
            )

        self.moe_runner_config = moe_runner_config
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=NPUMXFP8MoEMethod("w13"),
            w2_kernel=NPUMXFP8MoEMethod("w2"),
        )
        # Inherited apply() consults this; aiter is CUDA/ROCm-only.
        self._aiter_runner = None


class NPUMXFP8SerializedMoEMethod(NPUMXFP8OnlineMoEMethod):
    """Load E4M3 experts and their per-block E8M0 scales directly."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        Fp8MoEMethod.create_fp8_moe_weight_(
            block_quant=True,
            quant_config=self.quant_config,
            use_mxfp8=True,
            is_checkpoint_fp8_serialized=True,
            is_fp4_expert=False,
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            with_bias=with_bias,
            **extra_weight_attrs,
        )
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported for packed Ascend MXFP8 "
            "experts. Restart the server with the new checkpoint."
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The shared NPU kernels consume ModelSlim scale names.
        layer.w13_weight_scale = layer.w13_weight_scale_inv
        layer.w2_weight_scale = layer.w2_weight_scale_inv
        del layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
        super().process_weights_after_loading(layer)


class _NPUOnlineMXFP4MoEMethodBase(UnquantizedFusedMoEMethod):
    """Shared online MXFP4 loading; each scheme selects its per-matmul kernels."""

    scheme_name: str

    def _make_kernel(self, weight_prefix: str):
        raise NotImplementedError

    def __init__(self, quant_config: Optional["QuantizationConfig"] = None):
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        load_device = torch.get_default_device()
        original_loader = extra_weight_attrs["weight_loader"]
        loader = NPUOnlineMoEWeightLoader(layer, params_dtype, original_loader)
        # Reuse native weight shapes and attributes without allocating storage.
        with torch.device("meta"):
            super().create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                with_bias=with_bias,
                **{**extra_weight_attrs, "weight_loader": loader.weight_loader},
            )
        if with_bias:
            for prefix in ("w13", "w2"):
                name = f"{prefix}_weight_bias"
                bias = getattr(layer, name)
                materialized = torch.nn.Parameter(
                    torch.empty_like(bias, device=load_device), requires_grad=False
                )
                materialized.__dict__.update(bias.__dict__)
                materialized.weight_loader = original_loader
                setattr(layer, name, materialized)
        loader.register_sources()
        layer._npu_online_moe_loader = loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._npu_online_moe_loader.finish_post_load()

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            # Other runners may swap gate/up shards during loading.
            raise ValueError(
                f"{self.scheme_name} MoE on Ascend requires --moe-runner-backend "
                f"'auto' or 'ascend', got {backend.value!r}."
            )

        self.moe_runner_config = moe_runner_config
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=self._make_kernel("w13"),
            w2_kernel=self._make_kernel("w2"),
        )


class NPUW4A8MXFP4OnlineMoEMethod(_NPUOnlineMXFP4MoEMethodBase):
    """Online W4A8 MXFP with lazy, independent W13/W2 conversion."""

    scheme_name = "W4A8 MXFP"

    def _make_kernel(self, weight_prefix: str):
        return NPUW4A8MXFP4MoEMethod(weight_prefix=weight_prefix)


class NPUW4A4MXFP4OnlineMoEMethod(_NPUOnlineMXFP4MoEMethodBase):
    """Online single-level W4A4 experts (``--quantization mxfp4``)."""

    scheme_name = "W4A4 MXFP4"

    def _make_kernel(self, weight_prefix: str):
        return NPUW4A4MXFP4MoEMethod(weight_prefix, use_fused_gmm1=True)
