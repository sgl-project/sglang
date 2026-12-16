"""AMD Quark PTPC-FP8 checkpoints of Muse Spark on ROCm.

The export quantizes the routed experts and the attention projections (q / k / v / o-gate / o) to FP8 e4m3 with
one static FP32 scale per output channel, and declares dynamic per-token FP8 activations; the pooler / unpooler,
router, embeddings, lm_head and the vision / audio towers stay BF16. The experts run W8A8 on the fused Triton MoE
in the arch's FP8 format (``fp8w_small_m_gemm.F8``, e4m3fnuz on gfx94x). The attention projections load as BF16
(the FP8 weight times its scale) so they keep every BF16 attention path.
"""

from __future__ import annotations

import re

import torch

from sglang.kernels.ops.gemm.fp8w_small_m_gemm import F8
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import add_prefix

_ATTN_RE = re.compile(
    r"^(.*\.self_attn\.(?:q|k|v|gate|o)_proj)\.(weight|weight_scale)$"
)


def is_quark_ptpc_fp8(quant_config) -> bool:
    """Whether ``quant_config`` is Quark PTPC-FP8: static per-output-channel FP8 e4m3 weights and dynamic
    per-token FP8 e4m3 activations."""
    if (
        quant_config is None
        or getattr(quant_config, "get_name", lambda: None)() != "quark"
    ):
        return False
    config = getattr(quant_config, "quant_config", None) or {}
    global_config = (
        config.get("global_quant_config", {}) if isinstance(config, dict) else {}
    )
    weight = (global_config or {}).get("weight") or {}
    act = (global_config or {}).get("input_tensors") or {}
    return (
        weight.get("dtype") == "fp8_e4m3"
        and weight.get("qscheme") == "per_channel"
        and weight.get("ch_axis") == 0
        and not weight.get("is_dynamic")
        and act.get("dtype") == "fp8_e4m3"
        and act.get("qscheme") == "per_channel"
        and act.get("ch_axis") == 1
        and bool(act.get("is_dynamic"))
    )


def uses_ptpc_fp8_experts(quant_config, moe_prefix: str) -> bool:
    """Whether the routed experts under ``moe_prefix`` (``...layers.N.mlp``) are PTPC-FP8 rather than BF16."""
    if not is_quark_ptpc_fp8(quant_config):
        return False
    layer_prefix = moe_prefix.rpartition(".")[0]
    excluded = getattr(quant_config, "exclude_layers", None) or []
    return not is_layer_skipped(add_prefix("mlp.experts", layer_prefix), excluded)


def take_attention_tensor(
    pending: dict[str, dict[str, torch.Tensor]], name: str, loaded: torch.Tensor
) -> tuple[str, torch.Tensor] | None:
    """Pair an FP8 attention projection with its per-output-channel scale and return (weight name, BF16 weight)
    once both have arrived, None while one is pending in ``pending``; every other tensor (including BF16
    attention weights) comes back unchanged."""
    match = _ATTN_RE.match(name)
    if match is None or (
        match.group(2) == "weight" and loaded.dtype != torch.float8_e4m3fn
    ):
        return name, loaded
    prefix, part = match.groups()
    pieces = pending.setdefault(prefix, {})
    pieces[part] = loaded
    if len(pieces) < 2:
        return None
    del pending[prefix]
    weight, scale = pieces["weight"], pieces["weight_scale"]
    if tuple(scale.shape) != (weight.shape[0],):
        raise RuntimeError(
            f"{prefix}: expected a per-output-channel scale of {weight.shape[0]}, "
            f"got {tuple(scale.shape)}"
        )
    dequant = weight.to(torch.float32) * scale.to(torch.float32)[:, None]
    return f"{prefix}.weight", dequant.to(torch.bfloat16)


@torch.no_grad()
def to_arch_fp8(weight: torch.nn.Parameter, scale: torch.nn.Parameter) -> None:
    """Convert a loaded e4m3fn weight (and its scales) in place to the arch's FP8 format. e4m3fnuz reads the same
    bits as half the e4m3fn value, so the scales double; 0x80 (e4m3fn -0, e4m3fnuz NaN) becomes 0."""
    if weight.dtype == F8 or F8 is torch.float8_e4m3fn:
        return
    bits = weight.data.view(torch.int8)
    bits[bits == -128] = 0
    weight.data = bits.view(F8)
    scale.data = scale.data * 2.0
