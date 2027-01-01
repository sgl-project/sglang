# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/quant_utils.py

from __future__ import annotations

import re
from copy import deepcopy
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy
import torch

from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.layers.utils.common import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


def get_scalar_types():
    """
    Returns:
        tuple: (ScalarType, scalar_types)
    """
    try:
        from sgl_kernel.scalar_type import ScalarType, scalar_types

        return ScalarType, scalar_types
    except ImportError:

        class MockScalarType:
            pass

        class MockScalarTypes:
            uint4b8 = "uint4b8"
            uint8b128 = "uint8b128"

            def __getattr__(self, name):
                return f"mock_{name}"

        return MockScalarType, MockScalarTypes()


ScalarType, scalar_types = get_scalar_types()


def _module_path_match(ignored: str, prefix: str) -> bool:
    # Match on dotted module-path boundaries so that `mlp.gate` does NOT
    # match `mlp.gate_up_proj`. Needed for quant configs (e.g. Qwen3.6-FP8)
    # whose `modules_to_not_convert` lists MoE-template names like `mlp.gate`
    # that collide with fused dense MLP names by plain substring.
    ignored = ignored.rstrip(".")
    prefix = prefix.rstrip(".")
    if ignored == prefix:
        return True
    if prefix.startswith(ignored + "."):
        return True
    return ("." + ignored + ".") in ("." + prefix + ".")


def is_equal_or_regex_match(
    value: str, target: str, check_contains: bool = False
) -> bool:
    """Checks whether a value is exactly equal or a regex match for target
    if target starts with 're:'. If check_contains is set to True,
    additionally checks if the target string is contained within the value.
    """
    if target.startswith("re:"):
        pattern = target[3:]
        if re.match(pattern, value):
            return True
    elif check_contains:
        if target.lower() in value.lower():
            return True
    elif target == value:
        return True
    return False


# Known fused-linear -> shard names. Used as a fallback when the quant
# config doesn't ship packed_modules_mapping (typical for HF FP8 configs).
_FALLBACK_FUSED_SHARDS: Mapping[str, List[str]] = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def reads_scoped_fused_shards(quant_config: Optional[QuantizationConfig]) -> bool:
    # Configs whose fused-layer lookup honors dotted packed_modules_mapping
    # keys (AWQ's is_layer_skipped_awq, AutoRound's first-match fusion loop).
    from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
    from sglang.srt.layers.quantization.awq import AWQConfig, AWQMarlinConfig
    from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config

    if isinstance(quant_config, MoeWNA16Config):
        return quant_config.linear_quant_method == "awq"
    return isinstance(quant_config, (AWQConfig, AWQMarlinConfig, AutoRoundConfig))


# GPTQ dynamic negative rules reference checkpoint-side shard names, including
# split GDN projections (`in_proj_qkv`/`in_proj_z` and `in_proj_b`/`in_proj_a`)
# that are fused into `in_proj_qkvz` and `in_proj_ba` in SGLang.
_DYNAMIC_FUSED_SHARDS: Mapping[str, List[str]] = {
    **_FALLBACK_FUSED_SHARDS,
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}


def resolve_dynamic_fused_shards(
    config: Optional[QuantizationConfig], proj_name: str
) -> Optional[List[str]]:
    packed_mapping = getattr(config, "packed_modules_mapping", None)
    if isinstance(packed_mapping, Mapping) and proj_name in packed_mapping:
        candidate = packed_mapping[proj_name]
        # Hardware backends (e.g. NPU) may insert nested module-tree dicts
        # into packed_modules_mapping; only flat shard sequences apply here.
        if isinstance(candidate, (list, tuple)):
            return list(candidate)
    shards = _DYNAMIC_FUSED_SHARDS.get(proj_name)
    return list(shards) if shards is not None else None


def is_layer_skipped(
    prefix: str,
    ignored_layers: List[str],
    fused_mapping: Mapping[str, List[str]] = MappingProxyType({}),
) -> bool:
    # prefix: model.layers.0.self_attn.q_proj
    # proj_name: q_proj
    proj_name = prefix.split(".")[-1]

    # Fused layers like gate_up_proj or qkv_proj will not be fused
    # in the safetensors checkpoint. So, we convert the name
    # from the fused version to unfused + check to make sure that
    # each shard of the fused layer has the same scheme.
    effective_fused = (
        fused_mapping if proj_name in fused_mapping else _FALLBACK_FUSED_SHARDS
    )
    if proj_name in effective_fused:
        # Some configs list the fused layer itself (Step-3.5-Flash-FP8 writes
        # model.layers.0.self_attn.qkv_proj), which covers every shard.
        if any(_module_path_match(ignored, prefix) for ignored in ignored_layers):
            return True
        shard_prefixes = [
            prefix.replace(proj_name, shard_proj_name)
            for shard_proj_name in effective_fused[proj_name]
        ]

        is_skipped = None
        for shard_prefix in shard_prefixes:
            is_shard_skipped = any(
                _module_path_match(ignored, shard_prefix) for ignored in ignored_layers
            )

            if is_skipped is None:
                is_skipped = is_shard_skipped
            elif is_shard_skipped != is_skipped:
                raise ValueError(
                    f"Detected some but not all shards of {prefix} "
                    "are quantized. All shards of fused layers "
                    "to have the same precision."
                )
    else:
        is_skipped = any(
            _module_path_match(ignored, prefix) for ignored in ignored_layers
        )
        if "gate_up_proj" in prefix:
            prefix_gate = prefix.replace("gate_up_proj", "gate_proj")
            prefix_up = prefix.replace("gate_up_proj", "up_proj")
            if prefix_gate in ignored_layers and prefix_up in ignored_layers:
                is_skipped = True
        elif "experts" in prefix:
            # Expert names can include full module paths; keep coarse prefix matches
            # (e.g., "model.layers.{i}.") while also checking expert-specific entries.
            is_skipped = is_skipped or any(
                prefix in layer_name
                for layer_name in ignored_layers
                if "experts" in layer_name
            )

    assert is_skipped is not None
    return is_skipped


def per_tensor_dequantize(
    tensor: torch.Tensor,
    inv_scale: Union[float, torch.Tensor],
    *,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    fake_qweight = tensor.to(dtype)
    dq_weight = fake_qweight * inv_scale
    return dq_weight


def all_close_1d(x: torch.Tensor) -> bool:
    assert len(x.shape) == 1
    return all(torch.allclose(x[0], x[i]) for i in range(x.shape[0]))


def convert_to_channelwise(
    weight_scale: torch.Tensor, logical_widths: List[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Create channelwise buffer
    weight_scale_channel = torch.empty(
        (sum(logical_widths), 1), dtype=torch.float32, device=weight_scale.device
    )

    # Handle scalar tensor case: broadcast same scale to all channels
    if weight_scale.dim() == 0:
        weight_scale_channel.fill_(weight_scale.item())
        return weight_scale_channel

    # Expand each scale to match the size of each logical matrix.
    start = 0
    for idx, logical_width in enumerate(logical_widths):
        end = start + logical_width
        weight_scale_channel[start:end, :] = weight_scale[idx]
        start = end

    return weight_scale_channel


def requantize_with_max_scale(
    weight: torch.Tensor, weight_scale: torch.Tensor, logical_widths: List[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Max scale to be used for requanitzation.
    max_w_scale = weight_scale.max()

    # If all scales are the same or only 1 scale, no need to requantize.
    if weight_scale.numel() == 1 or torch.all(weight_scale == max_w_scale):
        return max_w_scale, weight

    # QKV / MLP is fused in the on disk checkpoint if any of the
    # weight scales are still set to the default since we initialize
    # N weight scales for N shards but we only load 1 weight scale
    # from disk in this case. Skip requantization in this case (since)
    # we already are quantized with the single scale.
    # * Sample Model: nm-testing/Phi-3-mini-128k-instruct-FP8
    unfused_module_in_checkpoint = (
        weight_scale[-1] > torch.finfo(torch.float8_e4m3fn).min
    )

    # If unfused checkpoint, need requanize with the single scale.
    if unfused_module_in_checkpoint:
        dequant_dtype = torch.float32 if weight.is_cpu else torch.float16
        start = 0
        for idx, logical_width in enumerate(logical_widths):
            end = start + logical_width
            weight_dq = per_tensor_dequantize(
                weight[start:end, :], weight_scale[idx], dtype=dequant_dtype
            )
            weight[start:end, :], _ = scaled_fp8_quant(weight_dq, max_w_scale)
            start = end

    return max_w_scale, weight


def update_tensor_inplace(old: torch.Tensor, new: torch.Tensor) -> None:
    old.copy_(new)


def _tensor_storage_span_bytes(tensor: torch.Tensor) -> int:
    """Bytes from the tensor's first element through its last strided element."""
    if tensor.numel() == 0:
        return 0
    span = 1
    for size, stride in zip(tensor.shape, tensor.stride()):
        span += (size - 1) * abs(stride)
    return span * tensor.element_size()


def _tensor_has_internal_overlap(tensor: torch.Tensor) -> bool:
    """True for broadcast / overlapping views that cannot back a writable set_."""
    if tensor.numel() <= 1:
        return False
    if any(
        size > 1 and stride == 0 for size, stride in zip(tensor.shape, tensor.stride())
    ):
        return True
    dims = sorted(
        (
            (size, abs(stride))
            for size, stride in zip(tensor.shape, tensor.stride())
            if size > 1
        ),
        key=lambda item: item[1],
    )
    max_offset = 0
    for size, stride in dims:
        if stride <= max_offset:
            return True
        max_offset += (size - 1) * stride
    return False


def _can_reuse_parameter_storage(old: torch.Tensor, new: torch.Tensor) -> bool:
    if not isinstance(old, torch.nn.Parameter):
        return False
    if old.device != new.device or old.is_meta or new.is_meta:
        return False
    # set_ + copy_ cannot write through expand()/as_strided overlap.
    if _tensor_has_internal_overlap(new):
        return False
    if any(stride < 0 for stride in new.stride()):
        return False
    offset_bytes = old.storage_offset() * old.element_size()
    elem_size = new.element_size()
    if elem_size == 0 or offset_bytes % elem_size != 0:
        return False
    needed = offset_bytes + max(
        new.numel() * elem_size, _tensor_storage_span_bytes(new)
    )
    return old.untyped_storage().nbytes() >= needed


def _copy_into_parameter_storage(old: torch.nn.Parameter, new: torch.Tensor) -> None:
    src = new.detach()
    same_layout = (
        old.dtype == src.dtype
        and old.shape == src.shape
        and old.stride() == src.stride()
    )
    # A transposed view of `old` aliases the same storage; clone before writing
    # and keep the source strides (e.g. column-major old.t()).
    if src.untyped_storage().data_ptr() == old.untyped_storage().data_ptr() and not (
        same_layout and old.data_ptr() == src.data_ptr()
    ):
        src = src.clone(memory_format=torch.preserve_format)
        same_layout = (
            old.dtype == src.dtype
            and old.shape == src.shape
            and old.stride() == src.stride()
        )

    with torch.no_grad():
        if same_layout:
            if old.data_ptr() != src.data_ptr():
                update_tensor_inplace(old, src)
            return

        storage = old.untyped_storage()
        offset_bytes = old.storage_offset() * old.element_size()
        new_offset = offset_bytes // src.element_size()
        view = torch.empty(0, dtype=src.dtype, device=old.device)
        view.set_(storage, new_offset, src.size(), src.stride())
        view.copy_(src)
        # Parameter.set_ keeps the original dtype; .data rebinds dtype/shape
        # onto the same storage so data_ptr() stays stable.
        old.data = view


# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/layer_utils.py
# Newly generated tensors need to replace existing tensors that are
# already registered as parameters by vLLM (and won't be freed)
def replace_parameter(
    mod: torch.nn.Module, name: str, new: Union[torch.Tensor, torch.nn.Parameter]
) -> None:
    """Replace `mod.name` while keeping Parameter storage when it still fits.

    Callers often pass a plain Tensor, or a Parameter subclass, to replace an
    existing `nn.Parameter`. Updating that Parameter in place keeps `data_ptr()`
    stable for captured CUDA graphs. Relayouts that need the same or fewer bytes
    reuse the existing storage; a larger tensor, a different device, or a
    non-Parameter `old` falls back to registering a new plain `nn.Parameter`.
    Parameter subclasses are re-registered as plain `nn.Parameter` for
    `torch.compile` compatibility.
    """

    old = getattr(mod, name)
    new_tensor = new.data if isinstance(new, torch.nn.Parameter) else new
    if _can_reuse_parameter_storage(old, new_tensor):
        _copy_into_parameter_storage(old, new_tensor)
        # Keep the Parameter object when it is already a plain nn.Parameter so
        # aliases and captured graphs continue to see the same storage.
        if type(old) is not torch.nn.Parameter:
            mod.register_parameter(
                name, torch.nn.Parameter(old.data, requires_grad=False)
            )
        return

    # Fallback re-register parameter, convert to Parameter if necessary
    # this not only ensures we don't register a tensor as a parameter, but
    # also ensures that all parameter subclasses get re-registered as
    # parameters for `torch.compile` compatibility
    if _tensor_has_internal_overlap(new):
        new = new.contiguous()
    if not isinstance(new, torch.nn.Parameter):
        new = torch.nn.Parameter(new, requires_grad=False)
    if name not in mod._parameters and hasattr(mod, name):
        delattr(mod, name)
    mod.register_parameter(name, torch.nn.Parameter(new, requires_grad=False))


def override_config(config: QuantizationConfig, prefix: str):
    weight_bits = get_dynamic_override(config, prefix, "bits", config.weight_bits)
    if isinstance(weight_bits, int):
        config.weight_bits = weight_bits
    group_size = get_dynamic_override(config, prefix, "group_size", config.group_size)
    if isinstance(group_size, int):
        config.group_size = group_size
    desc_act = get_dynamic_override(config, prefix, "desc_act", config.desc_act)
    if isinstance(desc_act, bool):
        config.desc_act = desc_act

    config.pack_factor = (
        Fraction(32, config.weight_bits)
        if config.get_name() == "gptq"
        else 32 // config.weight_bits
    )  # packed into int32
    if config.get_name() in ("gptq", "gptq_marlin"):
        is_sym = get_dynamic_override(config, prefix, "sym", config.is_sym)
        if isinstance(is_sym, bool):
            config.is_sym = is_sym

    if config.get_name() == "gptq_marlin":
        if (config.weight_bits, config.is_sym) not in config.TYPE_MAP:
            raise ValueError(
                "Unsupported quantization config: "
                f"bits={config.weight_bits}, sym={config.is_sym}"
            )

        config.quant_type = config.TYPE_MAP[(config.weight_bits, config.is_sym)]
    elif config.get_name() == "gptq":
        if config.weight_bits not in [2, 3, 4, 8]:
            raise ValueError(
                "Currently, only 2/3/4/8-bit weight quantization is "
                f"supported for GPTQ, but got {config.weight_bits} bits."
            )


_DYNAMIC_OVERRIDE_MISSING = object()
_DYNAMIC_DEFAULT_COMPARE_KEYS = ("bits", "group_size", "desc_act", "sym")


def _normalize_dynamic_override_value(value: Any) -> Any:
    if isinstance(value, bool):
        return (bool, value)
    return value


def _get_effective_dynamic_override_value(
    config: QuantizationConfig,
    override_dict: Optional[Mapping[str, Any]],
    key: str,
) -> Any:
    if override_dict is not None and key in override_dict:
        return _normalize_dynamic_override_value(override_dict[key])
    if key == "bits":
        return _normalize_dynamic_override_value(
            getattr(config, "weight_bits", _DYNAMIC_OVERRIDE_MISSING)
        )
    if key == "sym":
        if hasattr(config, "is_sym"):
            return _normalize_dynamic_override_value(config.is_sym)
        if hasattr(config, "sym"):
            return _normalize_dynamic_override_value(config.sym)
        return _DYNAMIC_OVERRIDE_MISSING
    return _normalize_dynamic_override_value(
        getattr(config, key, _DYNAMIC_OVERRIDE_MISSING)
    )


def _get_single_dynamic_override(
    dynamic: Dict[str, Dict[str, Union[int, bool]]],
    fused_name: str,
    target_name: str,
    key: Optional[str] = None,
    default_value: Union[int, bool, None] = None,
) -> Union[Dict, int, bool, None]:
    for pattern, pattern_dict in dynamic.items():
        # Negative match: matched modules are excluded from quantized init
        if pattern.startswith("-:"):
            regex = pattern.removeprefix("-:")
            if re.match(regex, target_name) or (
                fused_name != target_name and re.match(regex, fused_name)
            ):
                return False
        # Positive match: matched modules have quant properties overrides
        # base quant config
        else:
            regex = pattern.removeprefix("+:")
            if re.match(regex, target_name) or (
                fused_name != target_name and re.match(regex, fused_name)
            ):
                if key is None:
                    return pattern_dict
                return pattern_dict.get(key, default_value)
    return default_value


def get_dynamic_override(
    config: QuantizationConfig,
    layer_name: str,
    key: Optional[str] = None,
    default_value: Union[int, bool, None] = None,
) -> Union[Dict, int, bool, None]:
    dynamic = getattr(config, "dynamic", None) or {}
    proj_name = layer_name.split(".")[-1]
    fused_shards = resolve_dynamic_fused_shards(config, proj_name)
    if not fused_shards:
        return _get_single_dynamic_override(
            dynamic,
            fused_name=layer_name,
            target_name=layer_name,
            key=key,
            default_value=default_value,
        )

    shard_names = [layer_name.removesuffix(proj_name) + shard for shard in fused_shards]
    shard_results = [
        _get_single_dynamic_override(
            dynamic,
            fused_name=layer_name,
            target_name=shard_name,
            key=None,
            default_value=None,
        )
        for shard_name in shard_names
    ]
    shard_skipped = [result is False for result in shard_results]
    if all(shard_skipped):
        return False
    if any(shard_skipped):
        raise ValueError(
            f"Detected some but not all shards of {layer_name} "
            "are excluded in dynamic quantization config. All shards "
            "of fused layers must share the same precision."
        )
    if all(result is None for result in shard_results):
        return default_value

    if any(
        result is not None and not isinstance(result, Mapping)
        for result in shard_results
    ):
        if any(result != shard_results[0] for result in shard_results[1:]):
            raise ValueError(
                f"Detected mixed dynamic quantization overrides across shards of {layer_name}."
            )
        agreed = shard_results[0]
        if key is None:
            return agreed
        return default_value if agreed is None else agreed

    compare_keys = list(_DYNAMIC_DEFAULT_COMPARE_KEYS)
    extra_keys = sorted(
        {
            k
            for result in shard_results
            if isinstance(result, Mapping)
            for k in result
            if k not in _DYNAMIC_DEFAULT_COMPARE_KEYS
        }
    )
    compare_keys.extend(extra_keys)

    normalized_shards = [
        tuple(
            _get_effective_dynamic_override_value(config, result, cmp_key)
            for cmp_key in compare_keys
        )
        for result in shard_results
    ]
    if any(norm != normalized_shards[0] for norm in normalized_shards[1:]):
        raise ValueError(
            f"Detected mixed dynamic quantization overrides across shards of {layer_name}."
        )

    merged_overrides: Dict[str, Any] = {}
    for result in shard_results:
        if isinstance(result, Mapping):
            merged_overrides.update(result)
    if key is None:
        return merged_overrides
    return merged_overrides.get(key, default_value)


_QUANTIZED_PARAM_SUFFIXES = ("qweight", "qzeros", "scales", "g_idx")


def validate_quant_param_compatibility(
    name: str,
    params_dict: Mapping[str, torch.nn.Parameter],
) -> None:
    """Reject checkpoint weights whose precision conflicts with model params."""
    if name in params_dict or "." not in name:
        return
    module_prefix, suffix = name.rsplit(".", 1)
    if suffix in _QUANTIZED_PARAM_SUFFIXES:
        dense_param = f"{module_prefix}.weight"
        if dense_param in params_dict:
            raise ValueError(
                f"Incompatible quantized checkpoint shard '{name}' cannot be "
                f"loaded into unquantized dense layer '{module_prefix}'."
            )
    elif suffix == "weight":
        quant_param = f"{module_prefix}.qweight"
        if quant_param in params_dict:
            raise ValueError(
                f"Incompatible dense checkpoint shard '{name}' cannot be "
                f"loaded into quantized layer '{module_prefix}'."
            )


def get_linear_quant_method(
    config: QuantizationConfig,
    layer: torch.nn.Module,
    prefix: str,
    linear_method_cls: type,
):
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedEmbeddingMethod,
        UnquantizedLinearMethod,
    )
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    cloned_config = deepcopy(config)
    parallel_lm_head_quantized = (
        isinstance(layer, ParallelLMHead) and cloned_config.lm_head_quantized
    )

    if isinstance(layer, LinearBase) or parallel_lm_head_quantized:
        # False = skip module, None = no override, else = Positive match
        if get_dynamic_override(cloned_config, layer_name=prefix) is False:
            if parallel_lm_head_quantized:
                return UnquantizedEmbeddingMethod()
            return UnquantizedLinearMethod()

        if prefix:
            # Dynamic per module/layer rules may override base config
            override_config(cloned_config, prefix=prefix)

        return linear_method_cls(cloned_config)
    return None


def get_pack_factor(num_bits):
    assert 32 % num_bits == 0, f"Unsupported num_bits = {num_bits}"
    return 32 // num_bits


def permute_rows(
    q_w: torch.Tensor,
    w_ref: torch.Tensor,
    group_size: int,
    test_perm: Optional[torch.Tensor] = None,
):
    assert q_w.shape == w_ref.shape

    orig_device = q_w.device
    k_size, _ = q_w.shape

    g_idx = torch.zeros((k_size,), dtype=torch.int32)
    for i in range(k_size):
        g_idx[i] = i // group_size

    # Simulate act_order by doing a random permutation on K
    rand_perm = test_perm if test_perm is not None else torch.randperm(k_size)

    g_idx = g_idx[rand_perm].contiguous()
    q_w = q_w[rand_perm, :].contiguous()
    w_ref = w_ref[rand_perm, :].contiguous()

    return (
        w_ref.to(device=orig_device),
        q_w.to(device=orig_device),
        g_idx.to(device=orig_device),
        rand_perm.to(device=orig_device),
    )


def pack_cols(
    q_w: torch.Tensor,
    num_bits: int,
    size_k: int,
    size_n: int,
):
    assert q_w.shape == (size_k, size_n)

    pack_factor = get_pack_factor(num_bits)
    assert size_n % pack_factor == 0

    orig_device = q_w.device

    q_w = q_w.cpu().numpy().astype(numpy.uint32)

    q_res = numpy.zeros((size_k, size_n // pack_factor), dtype=numpy.uint32)

    for i in range(pack_factor):
        q_res |= q_w[:, i::pack_factor] << num_bits * i

    q_res = torch.from_numpy(q_res.astype(numpy.int32)).to(orig_device)
    q_res = q_res.contiguous()

    return q_res


def pack_rows(
    q_w: torch.Tensor,
    num_bits: int,
    size_k: int,
    size_n: int,
):
    assert q_w.shape == (size_k, size_n)

    pack_factor = get_pack_factor(num_bits)
    assert size_k % pack_factor == 0

    orig_device = q_w.device

    q_w = q_w.cpu().numpy().astype(numpy.uint32)

    q_res = numpy.zeros((size_k // pack_factor, size_n), dtype=numpy.uint32)

    for i in range(pack_factor):
        q_res |= q_w[i::pack_factor, :] << num_bits * i

    q_res = torch.from_numpy(q_res.astype(numpy.int32)).to(orig_device)
    return q_res


def unpack_cols(
    packed_q_w: torch.Tensor,
    num_bits: int,
    size_k: int,
    size_n: int,
):
    pack_factor = get_pack_factor(num_bits)
    assert size_n % pack_factor == 0
    assert packed_q_w.shape == (
        size_k,
        size_n // pack_factor,
    ), "packed_q_w.shape = {} size_k = {}, size_n = {} pack_Factor = {}".format(
        packed_q_w.shape, size_k, size_n, pack_factor
    )

    orig_device = packed_q_w.device

    packed_q_w_cpu = packed_q_w.cpu().numpy().astype(numpy.uint32)
    q_res = numpy.zeros((size_k, size_n), dtype=numpy.uint32)

    mask = (1 << num_bits) - 1
    for i in range(pack_factor):
        vals = packed_q_w_cpu & mask
        packed_q_w_cpu >>= num_bits
        q_res[:, i::pack_factor] = vals

    q_res = torch.from_numpy(q_res.astype(numpy.int32)).to(orig_device)
    q_res = q_res.contiguous()

    return q_res


# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/quant_utils.py
def quantize_weights(
    w: torch.Tensor,
    quant_type: ScalarType,
    group_size: Optional[int],
    zero_points: bool = False,
    ref_zero_points_after_scales: bool = False,
):
    assert quant_type.is_integer(), (
        "Floating point quantization may work but has not been tested"
    )
    assert not zero_points or group_size is not None, (
        "to have group zero points, group_size must be provided "
        "(-1 group_size is channelwise)"
    )

    orig_device = w.device
    orig_type = w.dtype
    size_k, size_n = w.shape

    assert w.is_floating_point(), "w must be float"

    if group_size == -1:
        group_size = size_k

    # Reshape to [groupsize, -1]
    if group_size is not None and group_size < size_k:
        w = w.reshape((-1, group_size, size_n))
        w = w.permute(1, 0, 2)
        w = w.reshape((group_size, -1))

    # Compute scale for each group
    max_val = torch.max(w, 0, keepdim=True).values
    min_val = torch.min(w, 0, keepdim=True).values

    max_q_val = quant_type.max()
    min_q_val = quant_type.min()

    w_s = torch.Tensor([1.0]).to(w.device)  # unscaled case
    maybe_w_zp = None
    if group_size is not None:
        if zero_points:
            assert not quant_type.is_signed() and quant_type.max() > 0
            w_s = (max_val - min_val).clamp(min=1e-5) / quant_type.max()
            maybe_w_zp = (
                torch.round(torch.abs(min_val / w_s)).clamp(min_q_val, max_q_val).int()
            )
        else:
            # If the bias is such that there are no possible negative/positive
            #  values, set the max value to inf to avoid divide by 0
            w_s = torch.max(
                abs(max_val / (max_q_val if max_q_val != 0 else torch.inf)),
                abs(min_val / (min_q_val if min_q_val != 0 else torch.inf)),
            )

    # Quantize
    w_q = torch.round(w / w_s).int() + (maybe_w_zp if zero_points else 0)
    w_q = torch.clamp(w_q, min_q_val, max_q_val)

    # Compute ref (dequantized)
    # For some kernels (namely Machete) the zero-points are applied after the
    # scales are applied, for this case computing the reference in similar way
    # allows us to use tighter error tolerances in our unit tests.
    if ref_zero_points_after_scales and maybe_w_zp is not None:
        w_ref = w_q.to(orig_type) * w_s - maybe_w_zp.to(orig_type) * w_s
    else:
        w_ref = (w_q - (maybe_w_zp if zero_points else 0)).to(orig_type) * w_s

    if quant_type.has_bias():
        w_q += quant_type.bias

    # Restore original shapes
    if group_size is not None and group_size < size_k:

        def reshape_w(w):
            w = w.reshape((group_size, -1, size_n))
            w = w.permute(1, 0, 2)
            w = w.reshape((size_k, size_n)).contiguous()
            return w

        w_q = reshape_w(w_q)
        w_ref = reshape_w(w_ref)
        w_s = w_s.reshape((-1, size_n)).contiguous()

    if maybe_w_zp is not None:
        maybe_w_zp = maybe_w_zp.reshape((-1, size_n)).contiguous()
        maybe_w_zp = maybe_w_zp.to(device=orig_device)

    return (
        w_ref.to(device=orig_device),
        w_q.to(device=orig_device),
        w_s if group_size is not None else None,
        maybe_w_zp,
    )


SUPPORTED_GPTQ_QUANT_TYPES = [scalar_types.uint4b8, scalar_types.uint8b128]
SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]


def gptq_quantize_weights(
    w: torch.Tensor,
    quant_type: ScalarType,
    group_size: int,
    act_order: bool,
    test_perm: Optional[torch.Tensor] = None,
):
    size_k, _ = w.shape

    assert w.is_floating_point(), "w must be float"
    assert quant_type in SUPPORTED_GPTQ_QUANT_TYPES, (
        f"Unsupported gptq type = {quant_type}"
    )
    assert group_size in SUPPORTED_GROUP_SIZES + [size_k], (
        f"Unsupported groupsize = {group_size}"
    )

    w_ref, w_q, w_s, _ = quantize_weights(w, quant_type, group_size)

    # Apply act_order
    g_idx = torch.empty(0, dtype=torch.int, device=w.device)
    rand_perm = torch.empty(0, dtype=torch.int, device=w.device)
    if act_order:
        assert group_size < size_k, (
            "For act_order, groupsize = {} must be less than size_k = {}".format(
                group_size, size_k
            )
        )

        w_ref, w_q, g_idx, rand_perm = permute_rows(w_q, w_ref, group_size, test_perm)

    return w_ref, w_q, w_s, g_idx, rand_perm


def sort_weights(q_w: torch.Tensor, g_idx: torch.Tensor):
    orig_device = q_w.device

    sort_indices = torch.argsort(g_idx).to(dtype=torch.int32)  # Sort based on g_idx

    g_idx = g_idx[sort_indices].contiguous()
    q_w = q_w[sort_indices, :].contiguous()

    return (
        q_w.to(device=orig_device),
        g_idx.to(device=orig_device),
        sort_indices.to(device=orig_device),
    )


def swizzle_blockscale(scale: torch.Tensor):
    """
    Swizzle NVFP4 (E4M3) or MXFP8 (UE8M0 as uint8) block scales into CUTLASS 128x4 atoms.
    """
    assert scale.dtype in (torch.float8_e4m3fn, torch.uint8)
    # Pad and blockwise interleave weight_scale
    scale_ndim = scale.ndim
    if scale.ndim == 2:
        scale = scale.unsqueeze(0)
    assert scale.ndim == 3
    B, M, K = scale.shape
    round_up_multiple = lambda x, m: (x + m - 1) // m * m
    M_padded = round_up_multiple(M, 128)
    K_padded = round_up_multiple(K, 4)
    # Online weight updates do not necessarily run under a CUDA device context.
    padded_scale = torch.zeros(
        (B, M_padded, K_padded), dtype=scale.dtype, device=scale.device
    )
    padded_scale[:B, :M, :K] = scale
    batches, rows, cols = padded_scale.shape
    assert rows % 128 == 0
    assert cols % 4 == 0
    padded_scale = padded_scale.reshape(batches, rows // 128, 4, 32, cols // 4, 4)
    swizzled_scale = padded_scale.permute((0, 1, 4, 3, 2, 5))
    swizzled_scale = swizzled_scale.contiguous().to(scale.device)
    return (
        swizzled_scale.reshape(M_padded, K_padded)
        if scale_ndim == 2
        else swizzled_scale.reshape(B, M_padded, K_padded)
    )


def swap_w13_to_w31(x: torch.Tensor) -> torch.Tensor:
    return (
        x.reshape(-1, 2, x.shape[-2] // 2, x.shape[-1]).flip(dims=[1]).reshape(x.shape)
    )


def reorder_w1w3_to_w3w1(
    weight: torch.Tensor, scale: torch.Tensor, dim: int = -2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-order the concatenated `[w1, w3]` tensors to `[w3, w1]`"""
    size = weight.size(dim)
    assert size % 2 == 0, f"Expected even size in dim {dim}, got {size}"
    half = size // 2

    w1, w3 = weight.split(half, dim=dim)
    s1, s3 = scale.split(half, dim=dim)

    return (
        torch.cat([w3, w1], dim=dim).contiguous(),
        torch.cat([s3, s1], dim=dim).contiguous(),
    )


def prepare_static_weights_for_trtllm_fp4_moe(
    gemm1_weights,
    gemm2_weights,
    gemm1_scales_linear_fp4_bytes,
    gemm2_scales_linear_fp4_bytes,
    hidden_size,
    intermediate_size,
    num_experts,
    is_gated: bool = True,
):
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    """Prepare quantized weights for kernel (done offline with weights)."""
    _cache_permute_indices: dict[torch.Size, torch.Tensor] = {}
    epilogue_tile_m = 128  # FIXME: this depends on the kernel internals

    gemm1_rows = (2 if is_gated else 1) * intermediate_size

    # Convert quantized weights to proper formats
    gemm1_weights_fp4 = gemm1_weights.view(torch.float8_e4m3fn).reshape(
        num_experts, gemm1_rows, hidden_size // 2
    )  # packed fp4
    gemm1_scales_linear_fp4 = gemm1_scales_linear_fp4_bytes.view(
        torch.float8_e4m3fn
    ).reshape(num_experts, gemm1_rows, hidden_size // 16)  # fp8 scaling factors

    gemm2_weights_fp4 = gemm2_weights.view(torch.float8_e4m3fn).reshape(
        num_experts, hidden_size, intermediate_size // 2
    )  # packed fp4
    gemm2_scales_linear_fp4 = gemm2_scales_linear_fp4_bytes.view(
        torch.float8_e4m3fn
    ).reshape(num_experts, hidden_size, intermediate_size // 16)  # fp8 scaling factors

    # Pre-allocate output tensors so per-expert shuffles write directly into
    # contiguous slices instead of building lists + torch.stack().  This avoids
    # O(num_experts) transient GPU allocations whose freed blocks fragment the
    # CUDA address space
    gemm1_weights_fp4_shuffled = torch.empty_like(gemm1_weights_fp4.view(torch.uint8))
    gemm2_weights_fp4_shuffled = torch.empty_like(gemm2_weights_fp4.view(torch.uint8))

    # Pre-allocate scale output tensors and a reusable scratch buffer for
    # the permuted input to nvfp4_block_scale_interleave.
    # nvfp4_block_scale_interleave flattens its input to 1-D, so the
    # per-expert output size equals the per-expert input numel.
    def _alloc_scale_buffers(scales):
        per_expert_shape = scales[0].view(torch.uint8).shape
        per_expert_numel = scales[0].numel()
        output = scales.new_empty((num_experts, per_expert_numel), dtype=torch.uint8)
        scratch = torch.empty(per_expert_shape, dtype=torch.uint8, device=scales.device)
        return output, scratch

    gemm1_scales_fp4_shuffled, g1s_scratch = _alloc_scale_buffers(
        gemm1_scales_linear_fp4
    )
    gemm2_scales_fp4_shuffled, g2s_scratch = _alloc_scale_buffers(
        gemm2_scales_linear_fp4
    )

    for i in range(num_experts):
        permute_indices = _maybe_get_cached_w3_w1_permute_indices(
            _cache_permute_indices,
            gemm1_weights_fp4[i].view(torch.uint8),
            epilogue_tile_m,
            is_gated_act_gemm=is_gated,
        )
        gemm1_weights_fp4_shuffled[i] = gemm1_weights_fp4[i].view(torch.uint8)[
            permute_indices.to(gemm1_weights_fp4.device)
        ]

        permute_sf_indices = _maybe_get_cached_w3_w1_permute_indices(
            _cache_permute_indices,
            gemm1_scales_linear_fp4[i].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
            is_gated_act_gemm=is_gated,
        )
        # Reuse scratch buffer for the permuted scale input
        torch.index_select(
            gemm1_scales_linear_fp4[i].view(torch.uint8),
            0,
            permute_sf_indices.to(gemm1_scales_linear_fp4.device),
            out=g1s_scratch,
        )
        gemm1_scales_fp4_shuffled[i] = nvfp4_block_scale_interleave(g1s_scratch)

        permute_indices = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            gemm2_weights_fp4[i].view(torch.uint8),
            epilogue_tile_m,
        )
        gemm2_weights_fp4_shuffled[i] = gemm2_weights_fp4[i].view(torch.uint8)[
            permute_indices.to(gemm2_weights_fp4.device)
        ]

        permute_sf_indices = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            gemm2_scales_linear_fp4[i].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
        )
        torch.index_select(
            gemm2_scales_linear_fp4[i].view(torch.uint8),
            0,
            permute_sf_indices.to(gemm2_scales_linear_fp4.device),
            out=g2s_scratch,
        )
        gemm2_scales_fp4_shuffled[i] = nvfp4_block_scale_interleave(g2s_scratch)

    del g1s_scratch, g2s_scratch

    # Weight outputs stay as uint8 (FP4 packed) — the TRTLLM kernel expects this.
    gemm1_scales_fp4_shuffled = gemm1_scales_fp4_shuffled.view(
        torch.float8_e4m3fn
    ).reshape(num_experts, gemm1_rows, hidden_size // 16)

    gemm2_scales_fp4_shuffled = gemm2_scales_fp4_shuffled.view(
        torch.float8_e4m3fn
    ).reshape(num_experts, hidden_size, intermediate_size // 16)
    return (
        gemm1_weights_fp4_shuffled,
        gemm1_scales_fp4_shuffled,
        gemm2_weights_fp4_shuffled,
        gemm2_scales_fp4_shuffled,
    )


def register_w8a8_moe_weights(
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    weight_dtype: torch.dtype,
    extra_weight_attrs: dict,
) -> None:
    """Register channelwise expert scales and dynamic input slots for W8A8."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

    w13_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_size,
            dtype=weight_dtype,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight", w13_weight)
    set_weight_attrs(w13_weight, extra_weight_attrs)

    w2_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            dtype=weight_dtype,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w2_weight", w2_weight)
    set_weight_attrs(w2_weight, extra_weight_attrs)

    w13_weight_scale = torch.nn.Parameter(
        torch.ones(
            num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
        ),
        requires_grad=False,
    )
    w2_weight_scale = torch.nn.Parameter(
        torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight_scale", w13_weight_scale)
    layer.register_parameter("w2_weight_scale", w2_weight_scale)

    extra_weight_attrs.update(
        {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
    )

    set_weight_attrs(w13_weight_scale, extra_weight_attrs)
    set_weight_attrs(w2_weight_scale, extra_weight_attrs)

    w13_input_scale = None
    layer.register_parameter("w13_input_scale", w13_input_scale)

    w2_input_scale = None
    layer.register_parameter("w2_input_scale", w2_input_scale)
