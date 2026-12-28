"""Online W4A16 Marlin quantization for low-latency decode.

At weight-load time, eligible linear weights are quantized to symmetric int4
(group size 64) in the GPTQ-Marlin layout. The original weight stays on the
layer and serves large-M batches, so prefill keeps the checkpoint numerics and
only small-M decode / speculative-verify calls use the int4 GEMM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Parameter

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils import set_weight_attrs

GROUP_SIZE = 64
# Measured on A100-80GB: at M <= 16 the int4 GEMM beats BF16; above it, BF16 wins.
MAX_MARLIN_M = 16
# Marlin tiles N by 64 and K by 128; the kernel needs the K tile aligned.
MIN_MARLIN_N = 64
MIN_MARLIN_K = 128
# Measured on A100-80GB: below this packed size Marlin launch overhead outweighs
# the bandwidth saving, so the layer stays in the checkpoint dtype.
MIN_INT4_WEIGHT_BYTES = 6_000_000


def _is_marlin_eligible(output_size: int, input_size: int) -> bool:
    return (
        output_size % MIN_MARLIN_N == 0
        and input_size % MIN_MARLIN_K == 0
        and input_size % GROUP_SIZE == 0
        and output_size * input_size // 2 >= MIN_INT4_WEIGHT_BYTES
    )


def _quantize_int4_group(
    weight: torch.Tensor, group_size: int = GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weights to symmetric int4 packed in GPTQ int32 layout."""
    n, k = weight.shape
    assert k % group_size == 0, f"K={k} must be divisible by group_size={group_size}"
    wf = weight.float().reshape(n, k // group_size, group_size)
    # Clamp after the dtype cast too: fp16's smallest subnormal is ~6e-8, so a
    # 1e-8 floor would round back to zero and divide by zero below.
    scales = (wf.abs().amax(dim=-1) / 7.0).clamp(min=1e-8).to(weight.dtype)
    scales = scales.clamp(min=torch.finfo(weight.dtype).tiny)
    q = (
        torch.round(wf / scales.float().unsqueeze(-1))
        .clamp(-8, 7)
        .to(torch.int32)
        .reshape(n, k // 8, 8)
    )
    # Zero point 8 maps [-8, 7] to unsigned [0, 15]; pack 8 nibbles per int32.
    packed = torch.zeros(n, k // 8, dtype=torch.int32, device=weight.device)
    for i in range(8):
        packed |= (q[:, :, i] + 8) << (4 * i)
    return packed.t().contiguous(), scales.t().contiguous()


def _repack_for_marlin(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.quantization.gptq_marlin_repack import (
        gptq_marlin_repack,
    )
    from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales

    n, k = weight.shape
    qweight, scales = _quantize_int4_group(weight)
    perm = torch.empty(0, dtype=torch.int32, device=weight.device)
    marlin_qweight = gptq_marlin_repack(
        qweight, perm=perm, size_k=k, size_n=n, num_bits=4
    )
    marlin_scales = marlin_permute_scales(
        scales, size_k=k, size_n=n, group_size=GROUP_SIZE
    )
    return marlin_qweight, marlin_scales


def _marlin_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    workspace: torch.Tensor,
    output_size: int,
    input_size: int,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    from sgl_kernel.scalar_type import scalar_types

    from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm

    empty = torch.empty(0, dtype=torch.int32, device=x.device)
    out = gptq_marlin_gemm(
        x,
        None,
        qweight,
        scales,
        None,
        empty,
        empty,
        empty,
        workspace,
        scalar_types.uint4b8,
        size_m=x.shape[0],
        size_n=output_size,
        size_k=input_size,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    if bias is not None:
        out += bias
    return out


class W4A16MarlinOnlineLinearMethod(LinearMethodBase):
    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        layer.marlin_qweight = None
        layer.marlin_scales = None
        layer.marlin_workspace = None
        weight = layer.weight.data
        if (
            weight.device.type != "cuda"
            or weight.dtype not in (torch.bfloat16, torch.float16)
            or torch.cuda.get_device_capability(weight.device)[0] < 8
        ):
            return
        n, k = weight.shape
        if not _is_marlin_eligible(n, k):
            return
        from sglang.srt.layers.quantization.marlin_utils import (
            marlin_make_workspace,
        )

        qweight, scales = _repack_for_marlin(weight)
        layer.marlin_qweight = qweight
        layer.marlin_scales = scales
        layer.marlin_workspace = marlin_make_workspace(weight.device)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight = layer.marlin_qweight
        if qweight is None:
            return F.linear(x, layer.weight, bias)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.shape[0] > MAX_MARLIN_M or x_2d.dtype != layer.marlin_scales.dtype:
            return F.linear(x, layer.weight, bias)
        out = _marlin_gemm(
            x_2d.contiguous(),
            qweight,
            layer.marlin_scales,
            layer.marlin_workspace,
            layer.weight.shape[0],
            layer.weight.shape[1],
            bias,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])


class W4A16MarlinOnlineConfig(QuantizationConfig):
    supports_tied_lm_head = True

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()

    def get_name(self) -> str:
        return "w4a16_marlin_online"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> W4A16MarlinOnlineConfig:
        return cls(config)

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        if isinstance(layer, ParallelLMHead):
            return W4A16MarlinOnlineLinearMethod()
        if isinstance(layer, VocabParallelEmbedding):
            # A tied lm_head shares the embedding module; Qwen3.5 builds it with
            # the lm_head prefix when this config quantizes the tied head.
            if prefix.rsplit(".", 1)[-1] == "lm_head":
                return W4A16MarlinOnlineLinearMethod()
            return None
        if isinstance(layer, LinearBase):
            return W4A16MarlinOnlineLinearMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []
