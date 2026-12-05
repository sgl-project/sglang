# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend weight packing and execution for Prefill and Decode MegaMoE."""

from __future__ import annotations

import logging
from functools import lru_cache
from inspect import signature
from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_deepgemm_ascend() -> ModuleType:
    """Resolve the optional Ascend provider only when it is requested."""
    try:
        import deep_gemm
        from deep_gemm.mega import inference
    except ImportError as exc:
        raise RuntimeError("Install DeepGEMM-Ascend for AscendOps DeepGEMM") from exc
    symm_buffer = getattr(deep_gemm, "SymmBuffer", None)
    if (
        not callable(symm_buffer)
        or symm_buffer is not getattr(inference, "SymmBuffer", None)
        or not callable(getattr(deep_gemm, "transform_weights_for_mega_moe", None))
        or not callable(getattr(deep_gemm, "fp8_fp4_mega_moe", None))
    ):
        raise RuntimeError("The installed DeepGEMM lacks the Ascend MegaMoE API")
    return deep_gemm


@lru_cache(maxsize=1)
def require_deepgemm_shared_expert() -> None:
    """Check the required Python and extension APIs before loading weights."""
    provider = get_deepgemm_ascend()
    extension = getattr(provider, "_C", None)
    moe = getattr(extension, "fp8_fp4_mega_moe", None)
    try:
        shared_scale = (
            "shared_routed_post_scale"
            in signature(provider.fp8_fp4_mega_moe).parameters
        )
    except (TypeError, ValueError):
        shared_scale = False
    # The Python wrapper can be newer than its loaded pybind extension.
    # pybind exposes the accepted keyword in the native function docstring.
    if (
        not shared_scale
        or not callable(moe)
        or "shared_routed_post_scale" not in (getattr(moe, "__doc__", None) or "")
    ):
        raise RuntimeError(
            "DeepGEMM shared expert fusion requires the Shared Expert build. "
            "Rebuild DeepGEMM-Ascend using 3rdparty/ascend/deepgemm/README.md."
        )


@lru_cache(maxsize=1)
def has_deepgemm_mega_gate() -> bool:
    """Probe the independent optional router once per worker."""
    try:
        from deep_gemm import bf16_mega_gate
    except ImportError:
        bf16_mega_gate = None
    if not callable(bf16_mega_gate):
        logger.warning(
            "Installed DeepGEMM does not export bf16_mega_gate. "
            "Ascend MoE will use the standard router."
        )
        return False
    return True


def prepare_deepgemm_prefill_weights(layer: torch.nn.Module, *, up_first: bool) -> None:
    """Pack checkpoint bytes directly, without retaining a second weight layout."""
    if up_first:
        raise ValueError("DeepGEMM Prefill requires gate-first FP4 checkpoint weights")
    if getattr(layer, "_deepgemm_prefill_weights_ready", False):
        raise RuntimeError("DeepGEMM Prefill weights can only be packed once")
    gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
    down = (layer.w2_weight, layer.w2_weight_scale_inv)
    for weight, scale in (gate_up, down):
        if (
            weight.ndim != 3
            or weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or weight.device != scale.device
            or scale.shape[:-1] != weight.shape[:-1]
            or weight.shape[-1] != scale.shape[-1] * 16
            or scale.shape[-1] % 2
        ):
            raise ValueError("Invalid packed FP4 weights or block-32 E8M0 scales")

    def as_vendor_pair(pair):
        weight, scale = pair
        return (
            weight.detach().contiguous().view(torch.int8),
            scale.detach().contiguous().view(torch.int16),
        )

    l1, l2 = get_deepgemm_ascend().transform_weights_for_mega_moe(
        as_vendor_pair(gate_up), as_vendor_pair(down)
    )
    for original, packed in ((gate_up, l1), (down, l2)):
        for param, tensor in zip(original, packed, strict=True):
            param.data = tensor
    layer._deepgemm_prefill_weights_ready = True
    layer._derived_weight_cache_error = (
        "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
        "Restart the worker to load a different checkpoint."
    )


class PackedSharedExpert(NamedTuple):
    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    routed_post_scale: float


def pack_shared_weights(shared, routed_post_scale: float) -> PackedSharedExpert:
    """Convert the NPU linear layout [K,N] with paired E8M0 scales to MegaMoE."""

    def pair(linear):
        weight, scales = linear.weight.detach(), linear.weight_scale_inv.detach()
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or weight.size(0) % 64
            or scales.shape != (weight.size(0) // 64, weight.size(1), 2)
            or scales.element_size() != 1
            or scales.device != weight.device
            or linear.bias is not None
        ):
            raise ValueError(
                "Expected a bias-free MXFP8 shared projection [K,N] with "
                "paired E8M0 scales [K/64,N,2] on the same device; "
                f"got weight {tuple(weight.shape)} ({weight.dtype}, {weight.device}), "
                f"scales {tuple(scales.shape)} ({scales.dtype}, {scales.device})"
            )
        # One vendor scale word holds two adjacent block-32 E8M0 bytes.
        # Keep the pair together when transposing from [K/64, N, 2].
        k, n = weight.shape
        return (
            weight.T.contiguous(),
            scales.transpose(0, 1).contiguous().view(torch.int16).reshape(n, k // 64),
        )

    gate_up, down = get_deepgemm_ascend().transform_weights_for_mega_moe(
        pair(shared.gate_up_proj), pair(shared.down_proj)
    )
    return PackedSharedExpert(gate_up, down, routed_post_scale)


def _stage_tile(x, topk_ids, topk_weights, sym_buffer) -> None:
    rows = x.shape[0]
    if rows:
        quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=32,
            scale_alg=None,
        )
        sym_buffer.x[:rows].copy_(quant)
        scale_dst = sym_buffer.x_sf[:rows]
        scale_dst.copy_(scales.contiguous().view(scale_dst.dtype).view_as(scale_dst))
        # MegaGate may already have written these rows in place.
        if topk_ids.data_ptr() != sym_buffer.topk_idx.data_ptr():
            sym_buffer.topk_idx[:rows].copy_(topk_ids)
        if topk_weights.data_ptr() != sym_buffer.topk_weights.data_ptr():
            sym_buffer.topk_weights[:rows].copy_(topk_weights)
    else:
        # A rank with no local tokens must still serve remote expert traffic.
        sym_buffer.x[:1].zero_()
        sym_buffer.x_sf[:1].zero_()
        sym_buffer.topk_idx[:1].fill_(-1)
        sym_buffer.topk_weights[:1].zero_()


def run_deepgemm_mega_moe(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState, sym_buffer
) -> torch.Tensor:
    rows = x.shape[0]
    if x.dtype != torch.bfloat16 or x.shape != (rows, config.hidden_size):
        raise ValueError("DeepGEMM Prefill requires token-major BF16 activations")
    output = x.new_empty((max(rows, 1), config.hidden_size))
    mega_moe = get_deepgemm_ascend().fp8_fp4_mega_moe
    layer = config.layer
    gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
    down = (layer.w2_weight, layer.w2_weight_scale_inv)

    shared = getattr(layer, "_ascend_shared_weights", None)
    shared_args = {}
    if shared is not None:
        # MegaGate direct writes already include the routed scale. Decide
        # from the original routing before slicing tiles or switching buffers.
        prescaled = rows > 0 and (
            state.topk_weights.data_ptr() == sym_buffer.topk_weights.data_ptr()
        )
        shared_args = dict(
            shared_l1_weights=shared.gate_up,
            shared_l2_weights=shared.down,
            shared_routed_post_scale=1.0 if prescaled else shared.routed_post_scale,
        )

    def run_tile(activations, ids, weights, out, workspace) -> None:
        _stage_tile(activations, ids, weights, workspace)
        mega_moe(
            out,
            gate_up,
            down,
            workspace,
            **shared_args,
            activation_clamp=config.swiglu_limit,
            low_latency=state.low_latency,
        )

    run_tile(x, state.topk_ids, state.topk_weights, output, sym_buffer)
    return output if rows else output[:0]
