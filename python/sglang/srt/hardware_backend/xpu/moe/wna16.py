# SPDX-License-Identifier: Apache-2.0
"""compressed-tensors W4A16 MoE on Intel XPU.

``CompressedTensorsWNA16TritonMoE`` packs the expert weights to
``[E, N, K // 2]`` uint8 and the scales to ``[E, N, K // group]``, which is
also the layout sgl_kernel's int4 W4A16 grouped GEMM
(``moe_grouped_mm_nt_xe20_w4a16``, called through
``sgl_kernel.fused_experts(use_int4_w4a16=True)``) consumes, except for two
encoding details handled here:

* The kernel decodes packed nibbles as signed two's complement int4 when no
  zero point is passed, while compressed-tensors symmetric checkpoints store
  unsigned offset-8 codes (``(code - 8) * scale``). Flipping each nibble's sign
  bit converts offset-8 to two's complement in place
  (``code ^ 8 == code - 8 (mod 16)``) without extra memory.
* The kernel requires the scales in the activation dtype (BF16 or FP16).

The XPU runner core and the weight preparation live here so the shared
quantization scheme stays free of XPU-specific kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    DispatchMoeRunnerCore,
    MoeQuantInfo,
    MoeRunnerConfig,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher.base import (
        CombineInput,
        DispatchOutput,
    )

_is_xpu = is_xpu()

# Both group sizes are supported by the scheme and validated against the
# sgl-kernel-xpu int4 W4A16 grouped GEMM.
_SUPPORTED_GROUP_SIZES = (32, 128)
# The grouped GEMM supports gated SiLU and GELU activations.
_SUPPORTED_ACTIVATIONS = ("silu", "gelu")
# Activations and scales must use one of the BF16/FP16 dtype pairs.
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def xpu_wna16_moe_runner_backend(
    scheme: Any,
    layer: torch.nn.Module,
    moe_runner_config: MoeRunnerConfig,
) -> Optional[MoeRunnerBackend]:
    """Return the XPU runner backend for a WNA16 MoE layer, or None.

    ``None`` keeps the Triton runner: not XPU, ``--moe-runner-backend triton``
    (or another explicit backend), a non-standard a2a dispatcher, an
    unsupported quantization layout, activation or dtype set.
    """
    if not _is_xpu:
        return None
    backend = get_moe_runner_backend()
    if not (backend.is_auto() or backend.is_intel_xpu()):
        return None
    if not get_moe_a2a_backend().is_none():
        return None
    params_dtype = getattr(layer, "params_dtype", moe_runner_config.params_dtype)
    if (
        scheme.num_bits != 4
        or not scheme.sym
        or scheme.group_size not in _SUPPORTED_GROUP_SIZES
        or scheme.actorder
        or not moe_runner_config.is_gated
        or moe_runner_config.activation not in _SUPPORTED_ACTIVATIONS
        or params_dtype not in _SUPPORTED_DTYPES
    ):
        return None
    return MoeRunnerBackend.INTEL_XPU


def prepare_xpu_wna16_moe_weights(layer: torch.nn.Module) -> None:
    """Convert the packed weights and scales to sgl_kernel's int4 MoE layout.

    Runs after ``CompressedTensorsWNA16TritonMoE.process_weights_after_loading``
    transposed the checkpoint tensors to [E, N, ...].
    """
    params_dtype = getattr(layer, "params_dtype", torch.bfloat16)
    for name in ("w13_weight_packed", "w2_weight_packed"):
        packed = getattr(layer, name)
        if packed.dtype not in (torch.int8, torch.uint8):
            raise ValueError(
                f"XPU W4A16 MoE expects {name} as packed int8/uint8, "
                f"got {packed.dtype}."
            )
        setattr(
            layer,
            name,
            torch.nn.Parameter(packed.data ^ 0x88, requires_grad=False),
        )
    for name in ("w13_weight_scale", "w2_weight_scale"):
        scale = getattr(layer, name)
        if scale.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"XPU W4A16 MoE expects {name} in {_SUPPORTED_DTYPES}, "
                f"got {scale.dtype}."
            )
        if scale.dtype != params_dtype:
            setattr(
                layer,
                name,
                torch.nn.Parameter(scale.data.to(params_dtype), requires_grad=False),
            )


def run_w4a16_moe_sgl_kernel(
    dispatch_output: DispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> CombineInput:
    if not quant_info.use_int4_w4a16:
        raise NotImplementedError("XPU W4A16 MoE requires INT4 W4A16 quant info.")
    hidden_states = dispatch_output.hidden_states
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"XPU W4A16 MoE requires BF16/FP16 activations, got {hidden_states.dtype}."
        )
    for name in ("w13_weight", "w2_weight"):
        if getattr(quant_info, name).dtype not in (torch.int8, torch.uint8):
            raise ValueError(f"XPU W4A16 MoE expects {name} as packed int8/uint8.")
    for name in ("w13_scale", "w2_scale"):
        scale = getattr(quant_info, name)
        if scale is None or scale.dtype != hidden_states.dtype:
            raise ValueError(
                f"XPU W4A16 MoE expects {name} in the activation dtype "
                f"({hidden_states.dtype})."
            )

    from sgl_kernel import fused_experts as sgl_fused_experts

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if not TopKOutputChecker.format_is_standard(dispatch_output.topk_output):
        raise NotImplementedError("XPU W4A16 MoE expects standard top-k output.")
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    topk_weights, topk_ids = route_dropped_experts_to_local(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        moe_runner_config=runner_config,
    )
    output = sgl_fused_experts(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_weights,
        topk_ids,
        b1=quant_info.b13,
        b2=quant_info.b2,
        use_int4_w4a16=True,
        w1_scale=quant_info.w13_scale,
        w2_scale=quant_info.w2_scale,
        activation=runner_config.activation,
        routed_scaling_factor=runner_config.routed_scaling_factor,
        gemm1_alpha=runner_config.gemm1_alpha,
        gemm1_limit=runner_config.gemm1_clamp_limit,
        swiglu_limit=runner_config.swiglu_limit,
    )
    return StandardCombineInput(hidden_states=output)


class XPUW4A16MoeRunnerCore(DispatchMoeRunnerCore):
    """INT4 W4A16 MoE runner core for the ``intel_xpu`` backend."""

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.INTEL_XPU

    def run_from_dispatch(
        self,
        dispatch_output: DispatchOutput,
        quant_info: MoeQuantInfo,
        runner_config: MoeRunnerConfig,
        hooks: Any = None,
    ) -> CombineInput:
        return run_w4a16_moe_sgl_kernel(dispatch_output, quant_info, runner_config)
