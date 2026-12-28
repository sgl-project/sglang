"""Online (config-driven) quantized FusedMoE methods for NPU.

These are the ``--quantization <scheme>`` entry points: the checkpoint holds
BF16/FP16 expert weights and the per-gmm kernels quantize them at load time.
Offline (msmodelslim) checkpoints go through the ModelSlim schemes instead and
reuse the same kernels.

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
from sglang.srt.layers.quantization.npu_mxfp4_utils import MXFP4_BLOCK_SIZE
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


class NPUMXFP8OnlineMoEMethod(UnquantizedFusedMoEMethod):
    """Online MXFP8 FusedMoE entry point (``--quantization mxfp8`` on Ascend 950).

    Weight creation, weight post-processing and the forward pass are identical
    to the unquantized NPU path — the only difference is which per-gmm kernel
    the layer gets, so everything but ``create_moe_runner`` is inherited.
    ``NPUMXFP8MoEMethod`` then quantizes the BF16 expert weights to MXFP8 in
    ``process_weights_after_loading``.
    """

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


class NPUW4A4MXFP4OfflineMoEMethod(NPUW4A4MXFP4OnlineMoEMethod):
    """Load already-packed W4A4 MXFP4 expert tensors without online conversion."""

    def _make_kernel(self, weight_prefix: str):
        return NPUW4A4MXFP4MoEMethod(weight_prefix, use_fused_gmm1=False)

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
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported
        from sglang.srt.layers.utils.common import set_weight_attrs

        if with_bias:
            raise ValueError("Offline MXFP4 MoE checkpoints do not support bias.")
        block_attrs = {
            **extra_weight_attrs,
            "quant_method": FusedMoeWeightScaleSupported.BLOCK.value,
        }
        shapes = {
            "w13": (2 * intermediate_size_per_partition, hidden_size),
            "w2": (hidden_size, intermediate_size_per_partition),
        }
        for prefix, (output_size, input_size) in shapes.items():
            if input_size % MXFP4_BLOCK_SIZE != 0:
                raise ValueError(
                    f"{prefix} input size {input_size} must be divisible by "
                    f"MXFP4_BLOCK_SIZE={MXFP4_BLOCK_SIZE}"
                )
            weight = torch.nn.Parameter(
                torch.empty(
                    num_experts, output_size, input_size // 2, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            scale = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    output_size,
                    input_size // MXFP4_BLOCK_SIZE,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter(f"{prefix}_weight", weight)
            layer.register_parameter(f"{prefix}_weight_scale", scale)
            set_weight_attrs(weight, block_attrs)
            set_weight_attrs(scale, block_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for prefix in ("w13", "w2"):
            weight = getattr(layer, f"{prefix}_weight")
            scale = getattr(layer, f"{prefix}_weight_scale")
            if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
                raise TypeError(
                    "Offline MXFP4 MoE requires packed uint8 weight and group-32 "
                    f"uint8 scale; got {weight.dtype} and {scale.dtype}."
                )
            self._make_kernel(prefix).process_weights_after_loading(layer, prefix)
