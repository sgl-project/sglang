"""Adapt Kimi-K3's routed MXFP4 checkpoint to the AFD FP8xFP4 runner."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


def install_kimi_k3_afd_expert_loaders(
    experts: torch.nn.Module, *, is_draft: bool = False
) -> None:
    """Install routed checkpoint codecs after expert construction, before load.

    The ordinary FP8 allocator and runner do not own K3's checkpoint format.
    Keep their allocated parameters and shard loaders; only adapt incoming
    packed weights/scales on the direct F instance. Repeated setup is harmless.
    """
    method = getattr(experts, "quant_method", None)
    if is_draft or not getattr(
        getattr(method, "quant_config", None), "is_afd_kimi_k3_fp4_expert", False
    ):
        return

    from sglang.srt.afd.afd_config import afd_role_from_args, is_direct_afd_backend
    from sglang.srt.runtime_context import get_disagg

    disagg = get_disagg()
    role = afd_role_from_args(disagg)
    if (
        role is None
        or not role.is_ffn()
        or not is_direct_afd_backend(disagg.afd_backend)
    ):
        return

    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

    # An ignored layer can retain the routed config but use an unquantized
    # method. Its checkpoint loader must remain untouched.
    if not isinstance(method, Fp8MoEMethod) or not method.is_fp4_expert:
        return

    loader = experts._weight_loader_impl
    if getattr(loader, "_kimi_k3_mxfp4_codec", False):
        return

    load_weight = wrap_kimi_k3_mxfp4_weight_loader(loader)
    load_scale = wrap_kimi_k3_mxfp4_scale_loader(loader)

    @wraps(loader)
    def load_local_weight(param, loaded_weight, *args, **kwargs):
        if param is experts.w13_weight or param is experts.w2_weight:
            selected_loader = load_weight
        elif (
            param is experts.w13_weight_scale_inv
            or param is experts.w2_weight_scale_inv
        ):
            selected_loader = load_scale
        else:
            selected_loader = loader
        return selected_loader(param, loaded_weight, *args, **kwargs)

    # The outer loader owns EP/EPLB selection; decode only selected experts,
    # while still reinterpreting packed weights before TP slices their K axis.
    load_local_weight._kimi_k3_mxfp4_codec = True
    experts._weight_loader_impl = load_local_weight


def resolve_kimi_k3_afd_routed_quant_config(
    quant_config: QuantizationConfig | None, *, is_draft: bool = False
) -> QuantizationConfig | None:
    """Select FP8 activations with the original packed MXFP4 routed weights.

    Call this only for ``mlp.experts`` after resolving the checkpoint's
    compressed-tensors MXFP4 format. Attention and shared experts retain the
    original quantization config. A's placeholder (including its local draft)
    must also retain its original config.
    """
    if (
        is_draft
        or quant_config is None
        or quant_config.get_name() != "mxfp4"
        or not quant_config.is_checkpoint_mxfp4_serialized
    ):
        return quant_config

    from sglang.srt.afd.afd_config import afd_role_from_args, is_direct_afd_backend
    from sglang.srt.runtime_context import get_disagg

    disagg = get_disagg()
    role = afd_role_from_args(disagg)
    if (
        role is None
        or not role.is_ffn()
        or not is_direct_afd_backend(disagg.afd_backend)
    ):
        return quant_config

    from sglang.srt.layers.quantization.fp8 import Fp8Config

    routed_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[1, 32],
        is_fp4_experts=True,
        ignored_layers=list(quant_config.ignored_layers or []),
    )
    # The FP8 method already owns the packed FP4 allocation and both DeepGEMM
    # weight layouts. This marker only adapts its checkpoint loaders.
    routed_config.is_afd_kimi_k3_fp4_expert = True
    return routed_config


def map_kimi_k3_afd_routed_weight_name(name: str, *, enabled: bool) -> str:
    """Map only routed-expert MXFP4 names to Fp8MoEMethod's parameters."""
    if not enabled or ".mlp.experts." not in name:
        return name
    if name.endswith(".weight_packed"):
        return name.removesuffix(".weight_packed") + ".weight"
    if name.endswith(".weight_scale"):
        return name.removesuffix(".weight_scale") + ".weight_scale_inv"
    return name


def decode_kimi_k3_mxfp4_scale(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 bytes as positive powers of two, never as numeric bytes.

    The ``weight_scale_inv`` runtime name still holds the multiplicative
    dequantization scale. It does not mean that checkpoint scales are inverted.
    Float checkpoint scales have already been decoded and are preserved.
    """
    if scale.dtype in (torch.uint8, torch.int8):
        exponents = scale.view(torch.uint8).to(torch.int32)
        decoded = torch.ldexp(
            torch.ones_like(exponents, dtype=torch.float32), exponents - 127
        )
        # UE8M0 has no zero or infinity encoding; 0xff is its NaN encoding.
        return decoded.masked_fill(exponents == 255, float("nan"))
    if scale.dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        getattr(torch, "float8_e8m0fnu", None),
    ):
        return scale.to(torch.float32)
    raise TypeError(f"Unsupported Kimi-K3 MXFP4 scale dtype: {scale.dtype}")


def wrap_kimi_k3_mxfp4_scale_loader(weight_loader: Callable) -> Callable:
    """Decode the checkpoint before the existing TP shard loader copies it."""

    @wraps(weight_loader)
    def load_scale(param, loaded_weight, *args, **kwargs):
        return weight_loader(
            param, decode_kimi_k3_mxfp4_scale(loaded_weight), *args, **kwargs
        )

    return load_scale


def wrap_kimi_k3_mxfp4_weight_loader(weight_loader: Callable) -> Callable:
    """Preserve packed E2M1 bits before the existing loader shards K.

    The generic FusedMoE loader copies values; it does not reinterpret int32
    packed checkpoint storage as bytes. Reinterpret before TP slicing so its
    K axis uses the same byte units as the FP4 parameter.
    """

    @wraps(weight_loader)
    def load_weight(param, loaded_weight, *args, **kwargs):
        if loaded_weight.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int32,
            torch.uint32,
        ):
            raise TypeError(
                f"Unsupported Kimi-K3 packed MXFP4 dtype: {loaded_weight.dtype}"
            )
        return weight_loader(
            param, loaded_weight.contiguous().view(torch.int8), *args, **kwargs
        )

    return load_weight
