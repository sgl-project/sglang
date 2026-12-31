# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_weight_sizes
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.dequantization import (
    copy_missing_attrs,
    dequantize_fp8,
    dequantize_nvfp4,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import (
    _aiter_situ_uses_gu_interleaved_weights,
)
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.online_quantization import CopyNumelCounter
from sglang.srt.layers.quantization.quark.schemes import QuarkMoEScheme
from sglang.srt.layers.quantization.quark.utils import Nvfp4SourceConfig
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    get_bool_env_var,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
)
from sglang.srt.utils.aiter import use_aiter

NVFP4_BLOCK_SIZE = 16

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

__all__ = ["QuarkW4A4MXFp4MoE"]

_is_hip = is_hip()
_is_gfx95 = is_gfx95_supported()
# This scheme runs only on the AITER runner, so on the arches AITER has an MXFP4
# MoE layout for, that layout is bound whatever SGLANG_USE_AITER says.
_use_aiter_moe_layout = use_aiter() or (
    _is_hip and (_is_gfx95 or is_gfx1250_supported())
)
_is_shuffle_moe_mxfp4 = _use_aiter_moe_layout and _is_gfx95
_aiter_k3_opt = _use_aiter_moe_layout and get_bool_env_var("SGLANG_AITER_K3_OPT")
if _use_aiter_moe_layout:
    from aiter.ops.shuffle import (
        moe_shuffle_scale,
        moe_shuffle_weight,
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )
    from aiter.utility.fp4_utils import e8m0_shuffle


def _pad_tp_chunks(
    loaded_weight: torch.Tensor, *, dim: int, tp_size: int, padded: int
) -> torch.Tensor:
    """Zero-pad each of the tp_size equal chunks of loaded_weight along dim to padded."""
    real = loaded_weight.shape[dim] // tp_size
    if real == padded:
        return loaded_weight
    assert real * tp_size == loaded_weight.shape[dim] and real < padded
    chunks = loaded_weight.unflatten(dim, (tp_size, real))
    pad_shape = list(chunks.shape)
    pad_shape[dim + 1] = padded - real
    return torch.cat([chunks, chunks.new_zeros(pad_shape)], dim=dim + 1).flatten(
        dim, dim + 1
    )


def _rank_chunk_padding_loader(weight_loader, *, tp_size: int):
    """FusedMoE's padded loader slices rank r at r * padded_width, but aiter treats
    the last intermediate_pad channels of each rank as padding; pad every rank's
    checkpoint chunk to match aiter's assumption."""

    def loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **kw):
        if shard_id in ("w1", "w2", "w3") and loaded_weight.dim() == 2:
            # Intermediate axis: rows of w1/w3 (into half of w13), cols of w2.
            dim = 1 if shard_id == "w2" else 0
            padded = param.shape[dim + 1] // (1 if shard_id == "w2" else 2)
            loaded_weight = _pad_tp_chunks(
                loaded_weight, dim=dim, tp_size=tp_size, padded=padded
            )
        return weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, *args, **kw
        )

    return loader


# gfx1250's grouped MoE GEMM reads weight scales in the n32k4 layout
# (moe_shuffle_scale -> shuffle_scale_n32k4), not the e8m0_shuffle layout used by
# gfx950. Using the wrong layout silently corrupts the dequant scales.
_is_gfx1250 = is_gfx1250_supported()

if _is_hip:
    from aiter.ops.triton.quant import dynamic_mxfp4_quant
else:
    dynamic_mxfp4_quant = None

OCP_MX_BLOCK_SIZE = 32

# Consumer RDNA (gfx11 and gfx120, e.g. gfx1100 / gfx1151 Strix Halo / gfx1201)
# has neither FP4 hardware nor an AITER FP4 MoE kernel, so the AITER path cannot
# run there: its scales are laid out for gfx950 and its kernels produce garbage.
# Run the MoE as W4A16 instead: keep the packed MXFP4 weights and upcast them
# inside triton_kernels' matmul, with bf16 activations.
_arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] if _is_hip else ""
# gfx120, not gfx12: gfx1250 (MI455) also starts with gfx12 and must stay on AITER.
_is_consumer_rdna = _arch.startswith(("gfx11", "gfx120"))
# gfx942 (CDNA3) has no FP4 MoE kernel (FP4 instances are gfx950-only), so it
# runs the MXFP4 MoE through the same W4A16 upcast path as consumer RDNA.
_use_triton_w4a16 = _is_consumer_rdna or _arch == "gfx942"


def _route_w4a16_experts(arch, topk_ids, topk_weights, num_experts):
    """Expert-major routing for the W4A16 grouped GEMMs.

    On gfx942, within the fused kernel's slot limit, this is the one-launch Triton
    routing; otherwise (consumer RDNA, or a batch past the limit) it is the PyTorch
    stable-argsort fallback. Both return identical
    ``(combine, gather, gammas, counts)``. Kept as a module-level helper so the
    production Triton/PyTorch switch is unit-testable without the grouped GEMMs.
    """
    import sglang.kernels.ops.moe.w4a16_expert_routing as _routing

    if arch == "gfx942" and _routing.can_use_w4a16_expert_routing(topk_ids):
        return _routing.w4a16_expert_routing(topk_ids, topk_weights, num_experts)
    top_k = topk_ids.shape[-1]
    flat_ids = torch.where(
        topk_ids.reshape(-1) >= 0, topk_ids.reshape(-1), num_experts
    ).to(torch.int64)
    combine = torch.argsort(flat_ids, stable=True).to(torch.int32)
    gather = torch.div(combine, top_k, rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=topk_ids.device)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
    gammas = topk_weights.reshape(-1).to(torch.float32)[combine]
    return combine, gather, gammas, counts


_TRITON_W4A16_NUM_WARPS = 8
# The most rows gfx942 runs in moe.w4a16_experts_gfx942, which takes no more a call;
# it measured faster than triton_kernels on MI300X at 1, 2, 4 ... 64 rows.
_W4A16_EXPERTS_GFX942_MAX_ROWS = 64
# The loaded order, and the only order moe.w4a16_experts_gfx942 can read.
_W4A16_W13_ROWS = "gate rows first"

# gfx942 (MI300X / MI325X) tile overrides for the two W4A16 grouped GEMMs, keyed by
# (num_experts, hidden_size, per-rank intermediate_size) and then by a token bucket.
# triton_kernels' default picks num_warps=2 and block_k=128 for small decode batches,
# which leaves most of the CUs idle on gfx942. Swept on MI325X for
# MiniMax-M3.1-Flash at TP2 (intermediate 1536) and TP4 (768), and for gpt-oss-120b
# at TP1 and TP2; each entry matches the default output. Prefill
# buckets (> 512 tokens) keep block_k <= 128: at block_m=128, block_k=256 exceeds
# gfx942's 64 KiB LDS.
_GFX942_W4A16_OPT_FLAGS = {
    (128, 6144, 1536): {
        "w13": {
            1: dict(block_m=64, block_n=128, block_k=128, num_warps=8, split_k=1),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            32: dict(block_m=16, block_n=128, block_k=256),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=8, split_k=1),
            512: dict(block_k=256, num_warps=8),
            1024: dict(block_m=64, block_n=128, num_warps=4),
            2048: dict(block_m=64, block_n=128, block_k=128, num_warps=4),
            4096: dict(block_m=64, block_n=128, block_k=128, num_warps=4, split_k=1),
            8192: dict(block_m=64, block_n=128, num_warps=4),
            16384: dict(block_k=64, num_warps=4, split_k=1),
        },
        "w2": {
            1: {},
            8: {},
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=128, num_warps=4, split_k=1),
            512: dict(block_k=256),
            1024: dict(block_m=64, block_n=128, num_warps=4, split_k=1),
            2048: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
            4096: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            16384: dict(block_n=128, block_k=64, num_warps=4),
        },
    },
    (128, 6144, 768): {
        "w13": {
            1: dict(block_m=64, block_n=64, block_k=128, num_warps=4),
            8: dict(block_m=64, block_n=64, block_k=128, num_warps=4),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=8),
            512: dict(block_m=32, block_k=256, num_warps=8),
            1024: dict(block_m=64, block_n=128, num_warps=4),
            2048: dict(block_n=128, num_warps=4, split_k=1),
            4096: dict(block_n=128, num_warps=4, split_k=1),
            8192: dict(block_n=128, block_k=128, num_warps=4, split_k=1),
            16384: dict(block_m=128, block_k=64, num_warps=8),
        },
        "w2": {
            1: {},
            8: {},
            32: {},
            128: dict(block_m=16, block_n=64, block_k=128, num_warps=4, split_k=1),
            512: dict(block_m=32, block_n=128, block_k=128, num_warps=4, split_k=1),
            1024: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            2048: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
            4096: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_n=128, block_k=64, num_warps=4),
            16384: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
        },
    },
    (128, 2880, 2880): {  # gpt-oss-120b at TP1
        "w13": {
            1: dict(block_m=16, block_n=64, num_warps=4, split_k=1),
            8: dict(block_m=16, block_n=64, num_warps=4, split_k=1),
            32: dict(block_m=16, block_n=64, num_warps=4, split_k=1),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=4, split_k=1),
            512: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
            1024: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
            2048: dict(block_n=128, block_k=64, num_warps=4),
            4096: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            16384: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
        },
        "w2": {
            1: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            512: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            1024: dict(block_m=64, block_n=128, num_warps=4, split_k=1),
            2048: dict(block_n=128, block_k=64, num_warps=4),
            4096: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
            16384: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
        },
    },
    (128, 2880, 1440): {  # gpt-oss-120b at TP2
        "w13": {
            1: dict(block_m=16, block_n=64, num_warps=4),
            8: dict(block_m=16, block_n=64, num_warps=4),
            32: dict(block_m=16, block_n=64, num_warps=4),
            128: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            512: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            1024: dict(block_m=64, block_n=128, num_warps=4, split_k=1),
            2048: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
            4096: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            16384: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
        },
        "w2": {
            1: dict(block_m=16, block_n=64, num_warps=4),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            512: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            1024: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            2048: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            4096: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
            16384: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
        },
    },
    # GLM-5.4 MXFP4 (256 routed experts, hidden 6144, top-8, plain SiLU) at TP4 (512) and
    # TP8 (256). Down-projection buckets without a tile within tolerance keep the defaults.
    (256, 6144, 512): {
        "w13": {
            1: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            128: dict(block_m=16, block_n=128, block_k=256),
            512: dict(block_m=16, block_n=128, block_k=256, num_warps=8, split_k=1),
            1024: dict(block_n=128, num_warps=4, split_k=1),
            2048: dict(block_m=64, block_n=128, num_warps=4),
            4096: dict(block_m=128, block_n=128, block_k=64, num_warps=4),
            8192: dict(block_m=128, num_warps=4),
            16384: dict(block_m=128, block_k=64, split_k=1),
        },
        "w2": {
            1: dict(block_m=16, block_n=64, block_k=128, num_warps=4),
            8: dict(block_m=16, block_n=64, block_k=128, num_warps=4),
            32: dict(block_m=16, block_n=128, block_k=256, num_warps=4, split_k=1),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=4, split_k=1),
            512: dict(block_m=16, block_n=128, block_k=256, num_warps=4, split_k=1),
            1024: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
            2048: dict(block_n=128, block_k=64, num_warps=4),
            4096: dict(block_n=128, block_k=64, num_warps=4),
            8192: {},
            16384: {},
        },
    },
    (256, 6144, 256): {
        "w13": {
            1: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            128: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            512: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            1024: dict(block_n=128, block_k=128, num_warps=4, split_k=1),
            2048: dict(block_m=64, block_n=128, num_warps=4),
            4096: dict(block_m=128, block_n=128, block_k=64),
            8192: dict(block_k=64, num_warps=4),
            16384: dict(block_m=128, block_k=64),
        },
        "w2": {
            1: dict(block_m=16, block_n=64, num_warps=4),
            8: dict(block_m=16, block_n=64, num_warps=4),
            32: dict(block_m=16, block_n=256),
            128: dict(block_m=16, block_n=256),
            512: dict(block_m=16, block_n=256),
            1024: {},
            2048: dict(block_n=128, block_k=64, num_warps=4),
            4096: dict(block_n=128, block_k=64, num_warps=4),
            8192: dict(block_n=128, block_k=64, num_warps=4),
            16384: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
        },
    },
}
# (largest num_tokens in the bucket, bucket key); larger calls use the 16384 entry.
_GFX942_W4A16_TOKEN_BUCKETS = (
    (4, 1),
    (16, 8),
    (64, 32),
    (256, 128),
    (512, 512),
    (1536, 1024),
    (3072, 2048),
    (6144, 4096),
    (12288, 8192),
)


def _w4a16_opt_flags_table(
    num_experts: int, hidden_size: int, intermediate_size: int
) -> dict | None:
    if _arch != "gfx942":
        return None
    return _GFX942_W4A16_OPT_FLAGS.get((num_experts, hidden_size, intermediate_size))


def _w4a16_opt_flags(table: dict | None, gemm: str, num_tokens: int) -> dict:
    if table is None:
        return {}
    for upper, bucket in _GFX942_W4A16_TOKEN_BUCKETS:
        if num_tokens <= upper:
            return table[gemm][bucket]
    return table[gemm][16384]


def _w4a16_tuned_matmuls(matmul, table: dict, num_tokens: int):
    """Return the w13 and w2 matmuls, each scoped to its table entry if it has one."""
    w13_flags = _w4a16_opt_flags(table, "w13", num_tokens)
    w2_flags = _w4a16_opt_flags(table, "w2", num_tokens)
    if not (w13_flags or w2_flags):
        return matmul, matmul
    try:
        from triton_kernels.matmul_details import opt_flags as tk_opt_flags

        scoped_constraints = tk_opt_flags.scoped_opt_flags_constraints
        outer_flags = tk_opt_flags._opt_flags.get()
        outer_constraints = tk_opt_flags._get_opt_flags_constraints()
    except (ImportError, AttributeError):
        return matmul, matmul
    # The caller's flags or constraints win: mixing them with an entry can trip a
    # triton_kernels assert or overflow gfx942's 64 KiB LDS.
    if outer_flags is not None or outer_constraints:
        return matmul, matmul

    def tuned(flags):
        if not flags:
            return matmul

        def run(*args, **kwargs):
            with scoped_constraints(flags):
                return matmul(*args, **kwargs)

        return run

    return tuned(w13_flags), tuned(w2_flags)


def _clamped_swiglu_oai(
    gate_up: torch.Tensor, intermediate_size: int, alpha: float, limit: float
) -> torch.Tensor:
    """Clamped SwiGLU-OAI (gpt-oss / MiniMax-M3) over split gate/up halves.
    Mirrors aiter.fused_moe.swiglu(); assumes gemm1_beta == 1. Also the reference
    for the fused W4A16 gate-up GEMM epilogue."""
    gate_up = gate_up.view(-1, 2 * intermediate_size)
    gate = gate_up[..., :intermediate_size].clamp(max=limit)
    up = gate_up[..., intermediate_size:].clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up + 1)


def _fused_swiglu_oai(alpha: float, limit: float):
    """triton_kernels' fused swiglu for the gate-up GEMM epilogue: clamp, then
    gate * sigmoid(alpha * gate) * (up + 1), the same as _clamped_swiglu_oai. None
    when the installed triton_kernels has no swiglu."""
    try:
        from triton_kernels.matmul import FnSpecs, FusedActivation
        from triton_kernels.swiglu import swiglu_fn
    except ImportError:
        return None
    return FusedActivation(
        FnSpecs("swiglu", swiglu_fn, ("alpha", "limit"), reduction_n=2), (alpha, limit)
    )


def _interleave_gate_up_(t: torch.Tensor) -> None:
    """[E, 2I, ...] gate rows then up rows -> gate, up, gate, up, ... along dim 1,
    the layout triton_kernels' fused swiglu reads. MX scales run along K, so the
    same row permutation keeps every scale with its weights. In place, so loading
    needs one expert of extra memory and not a second copy of the layer's W13."""
    intermediate_size = t.shape[1] // 2
    for expert in t:
        gate, up = expert[:intermediate_size], expert[intermediate_size:]
        expert.copy_(torch.stack((gate, up), dim=1).flatten(0, 1))


def _clamped_silu_and_mul(
    gate_up: torch.Tensor, intermediate_size: int, limit: float
) -> torch.Tensor:
    """silu(gate) * up over split gate/up halves, both clamped before the SiLU:
    the swiglu_limit activation of GLM-5.3-Flash."""
    gate_up = gate_up.view(-1, 2 * intermediate_size)
    gate = gate_up[..., :intermediate_size].clamp(max=limit)
    up = gate_up[..., intermediate_size:].clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


def _swizzle_mxfp4(quant_tensor, scale, num_warps):
    """Convert packed MXFP4 weights and their scales to the triton_kernels matmul
    layouts. triton_kernels comes from the ROCm image, not the sglang-kernel wheel."""
    from triton_kernels.numerics import InFlexData
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details import layout

    value_layout = layout.make_default_matmul_mxfp4_w_layout(mx_axis=-2)
    scale_layout = layout.make_default_matmul_mxfp4_w_scale_layout(
        mx_axis=-2, num_warps=num_warps
    )
    # transpose the tensor so that the quantization axis is on dim1
    quant_tensor = quant_tensor.transpose(-2, -1)
    scale = scale.transpose(-2, -1)
    quant_tensor = convert_layout(
        wrap_torch_tensor(quant_tensor, dtype=FP4), value_layout
    )
    scale = convert_layout(wrap_torch_tensor(scale), scale_layout)
    return quant_tensor, InFlexData(), scale


class QuarkW4A4MXFp4MoE(QuarkMoEScheme):
    def __init__(
        self,
        weight_config: dict[str, Any],
        input_config: dict[str, Any],
        is_checkpoint_mxfp4_serialized: bool = True,
        dequantization_config: QuantizationConfig | None = None,
        quantize_shared_expert_online: bool = False,
    ):
        self.weight_quant = weight_config
        self.input_quant = input_config
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.dequantization_config = dequantization_config
        self.quantize_shared_expert_online = quantize_shared_expert_online

        weight_qscheme = self.weight_quant.get("qscheme")
        input_qscheme = self.input_quant.get("qscheme")
        if not (weight_qscheme == "per_group" and input_qscheme == "per_group"):
            raise ValueError(
                "For MX(FP4) Fused MoE layers, only per-group scales "
                "for weights and activations are supported. Found "
                f"{weight_qscheme}, {input_qscheme}"
            )  # noqa E501

        self.static_input_scales = not self.input_quant.get("is_dynamic")
        self.with_bias = False
        # Set where the W4A16 weights are processed, on gfx942, for a covered layer.
        self._w4a16_experts = None
        # The same, for a clamped SwiGLU-OAI layer the kernel above does not cover.
        self._w4a16_fused_act = None
        # Per-expert GEMM biases of the W4A16 path (gpt-oss has them), else None.
        self._w13_bias = self._w2_bias = None

        if not self.is_checkpoint_mxfp4_serialized:
            if not is_gfx95_supported():
                raise NotImplementedError(
                    "Online MXFP4 quantization for MoE layers requires an AMD ROCm "
                    "device with FP4 hardware support (gfx95x, e.g. MI355x)."
                )
            logger.info_once(
                "Using online MXFP4 quantization for MoE layers from a higher precision checkpoint. "
                "Beware that this optimization may degrade prediction quality - please validate your model accuracy. "
                "More details at https://docs.sglang.io/advanced_features/quantization.html#online-quantization."
            )

        if self.quantize_shared_expert_online:
            logger.warning_once(
                "Quantizing the BF16 shared expert to MXFP4 while loading so it can be fused "
                "into the routed experts. Its weights and its input activations are then both "
                "quantized to MXFP4 by the shared W4A4 grouped GEMM, where the standalone path "
                "it replaces ran in BF16. Beware that this optimization may degrade prediction "
                "quality - please validate your model accuracy. Drop "
                "--enforce-shared-experts-fusion to keep the shared expert standalone."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        # Set by process_weights_after_loading when it preshuffles w13 gate/up-interleaved.
        layer.w13_gu_interleaved = False
        original_weight_loader = extra_weight_attrs.get("weight_loader")

        # Handle source-checkpoint -> MXFP4 requantization at load time. The
        # source may be NVFP4 (ModelOpt/Quark) or FP8 (block-quantized).
        if self.dequantization_config is not None:
            if isinstance(self.dequantization_config, Nvfp4SourceConfig):
                self._create_weights_from_nvfp4_moe(
                    layer=layer,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size_per_partition,
                    original_weight_loader=original_weight_loader,
                    extra_weight_attrs=extra_weight_attrs,
                )
            elif isinstance(self.dequantization_config, Fp8Config):
                with_bias = extra_weight_attrs.pop("with_bias", False)
                self.with_bias = with_bias

                if self.dequantization_config.use_mxfp8:
                    raise NotImplementedError(
                        "use_mxfp8=True is not supported in Quark MXFP4 requantization."
                    )

                block_quant = self.dequantization_config.weight_block_size is not None

                if not block_quant:
                    raise NotImplementedError(
                        "Only block_quant=True is supported in Quark MXFP4 requantization, got block_quant=False."
                    )

                # `_fp8_loaded_numel` is used to trigger FP8 -> MXFP4 requantization once all weights are loaded.
                # `_fp8_materialized` is used to ensure only one thread materializes weights from meta device.
                layer._fp8_loaded_numel = 0
                layer._fp8_materialized = False
                layer._load_device = torch.get_default_device()
                layer._fp8_loading_lock = threading.Lock()

                # Custom weight loader handling FP8->MXFP4 conversion.
                fp8_to_mxfp4_weight_loader = self.get_online_fp8_to_mxfp4_weight_loader(
                    layer, original_weight_loader
                )

                extra_weight_attrs["weight_loader"] = fp8_to_mxfp4_weight_loader
                # Create FP8 MoE weight parameters on meta device to avoid device memory overhead during weight loading, as the resulting model uses MXFP4 using less device memory.
                # The weight loader handles progressive FP8 weight materialization on device.
                with torch.device("meta"):
                    Fp8MoEMethod.create_fp8_moe_weight_(
                        layer=layer,
                        num_experts=num_experts,
                        hidden_size=hidden_size,
                        intermediate_size_per_partition=intermediate_size_per_partition,
                        block_quant=block_quant,
                        quant_config=self.dequantization_config,
                        use_mxfp8=False,
                        is_checkpoint_fp8_serialized=True,
                        is_fp4_expert=False,
                        params_dtype=params_dtype,
                        with_bias=with_bias,
                        **extra_weight_attrs,
                    )
            else:
                raise NotImplementedError(
                    f"Requantization in QuarkW4A4MXFp4MoE from {self.dequantization_config.__class__.__name__} is not supported."
                )
            return

        # Generic AITER kernels align the packed W2 dimension to 128. For K3
        # TP8 that changes the native 384 intermediate width (192 packed) into
        # 512 (256 packed), adding 33% zero work and preventing the native-shape
        # MXMoE tuning table from binding. The K3 FlyDSL path supports 128-wide
        # alignment in the unpacked dimension, so retain the checkpoint shape.
        pad_for_aiter = _use_aiter_moe_layout and not (
            _aiter_k3_opt or _use_triton_w4a16
        )
        w13_up_dim, w2_down_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition,
            is_aiter_moe=pad_for_aiter,
            is_concat=True,
            is_packed=True,
        )
        layer.hidden_pad = 0
        layer.intermediate_pad = w13_up_dim // 2 - intermediate_size_per_partition
        if layer.intermediate_pad and not layer.use_presharded_weights:
            original_weight_loader = _rank_chunk_padding_loader(
                original_weight_loader, tp_size=layer.moe_tp_size
            )

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly
        extra_weight_attrs.update(
            {
                "quant_method": FusedMoeWeightScaleSupported.BLOCK.value,
                "weight_padded": weight_padded,
            },
        )

        if self.quantize_shared_expert_online and getattr(
            layer, "_has_fused_shared", False
        ):
            if hidden_size % OCP_MX_BLOCK_SIZE:
                raise ValueError(
                    f"Quantizing the shared expert at load time needs a hidden "
                    f"size that is a multiple of the MX block size "
                    f"{OCP_MX_BLOCK_SIZE}, got {hidden_size}: it is the K "
                    f"dimension the gate and up projections are block-scaled "
                    f"along."
                )
            if intermediate_size_per_partition % OCP_MX_BLOCK_SIZE:
                raise ValueError(
                    f"Quantizing the shared expert at load time needs an "
                    f"intermediate size per partition that is a multiple of the "
                    f"MX block size {OCP_MX_BLOCK_SIZE}, got "
                    f"{intermediate_size_per_partition}. Otherwise a block of the "
                    f"down projection would straddle a TP rank boundary and the "
                    f"fused slot would not match an offline-quantized checkpoint."
                )

        if self.is_checkpoint_mxfp4_serialized:
            weight_loader = original_weight_loader
            weight_device = torch.get_default_device()
            weight_dtype = torch.uint8
        else:
            # Online quantization: use original dtype and meta device
            weight_loader = self.get_online_weight_loader(layer, original_weight_loader)
            weight_device = torch.device("meta")
            weight_dtype = params_dtype

        params_dtype = torch.uint8

        layer._load_device = torch.get_default_device()
        layer._w13_loaded_numel = 0
        layer._w2_loaded_numel = 0

        extra_weight_attrs["weight_loader"] = weight_loader

        # WEIGHTS
        # Serialized MXFP4 must keep the aiter-aligned dims from
        # get_moe_weight_sizes(): w13_weight_scale / w2_weight_scale below are
        # still sized off w13_up_dim / w2_down_dim, and `weight_padded` is
        # advertised to the loader, so allocating the raw (unpadded) dims here
        # desyncs the weights from their scales.
        w13_shape = (
            num_experts,
            (
                w13_up_dim
                if self.is_checkpoint_mxfp4_serialized
                else 2 * intermediate_size_per_partition
            ),
            hidden_size // 2 if self.is_checkpoint_mxfp4_serialized else hidden_size,
        )
        w13_weight = torch.nn.Parameter(
            torch.empty(
                w13_shape,
                dtype=weight_dtype,
                device=weight_device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)

        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_shape = (
            num_experts,
            hidden_size,
            (
                w2_down_dim
                if self.is_checkpoint_mxfp4_serialized
                else intermediate_size_per_partition
            ),
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                w2_shape,
                dtype=weight_dtype,
                device=weight_device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)

        set_weight_attrs(w2_weight, extra_weight_attrs)

        # WEIGHT_SCALES
        extra_weight_attrs["weight_loader"] = original_weight_loader

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                w13_up_dim,
                hidden_size // OCP_MX_BLOCK_SIZE,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )

        # 1. w2 scale is floor division of inter_dim by blockscale.
        # 2. w2 scale needs to scale up just as w2.
        # We combine 1. and 2. to keep the integer precision.
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                hidden_size,
                (w2_down_dim * 2) // OCP_MX_BLOCK_SIZE,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

    def _create_weights_from_nvfp4_moe(
        self,
        *,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        original_weight_loader,
        extra_weight_attrs,
    ):
        layer._nvfp4_loaded_numel = 0
        layer._load_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        layer._nvfp4_loading_lock = threading.Lock()

        nvfp4_loader = self.get_online_nvfp4_to_mxfp4_weight_loader(
            layer, original_weight_loader
        )
        extra_weight_attrs["weight_loader"] = nvfp4_loader

        def _param(shape, dtype):
            return torch.nn.Parameter(
                torch.empty(*shape, dtype=dtype, device=layer._load_device),
                requires_grad=False,
            )

        params = {
            "w13_weight": _param(
                (num_experts, 2 * intermediate_size_per_partition, hidden_size // 2),
                torch.uint8,
            ),
            "w2_weight": _param(
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                torch.uint8,
            ),
            "w13_weight_scale": _param(
                (
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // NVFP4_BLOCK_SIZE,
                ),
                torch.float8_e4m3fn,
            ),
            "w2_weight_scale": _param(
                (
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // NVFP4_BLOCK_SIZE,
                ),
                torch.float8_e4m3fn,
            ),
        }
        # w13 fuses gate(w1)+up(w3): FusedMoE stores a per-tensor scale for
        # each at param[expert][0|1], so shape is [E, 2]. w2 (down) is single.
        params["w13_weight_scale_2"] = _param((num_experts, 2), torch.float32)
        params["w2_weight_scale_2"] = _param((num_experts,), torch.float32)

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        # FusedMoE's scale loader dispatches on param.quant_method. NVFP4
        # per-block weight_scale -> GROUP; per-tensor weight_scale_2 -> TENSOR.
        # (The packed weight tensors skip that branch, name has no "scale".)
        for name, param in params.items():
            layer.register_parameter(name, param)
            attrs = dict(extra_weight_attrs)
            if name.endswith("weight_scale_2"):
                attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value
            elif name.endswith("weight_scale"):
                attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value
            set_weight_attrs(param, attrs)

        # NVFP4 checkpoints carry per-expert `input_scale` (activation scale)
        # per projection. MXFP4 uses dynamic activation quant; discard them but
        # register slots so upstream MoE loaders that route w1/w3.input_scale ->
        # w13_input_scale find a target. No-op loader absorbs any call shape.
        def _discard_loader(param, loaded_weight, weight_name, shard_id, expert_id):
            pass

        w13_input_scale = torch.nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32, device=layer._load_device),
            requires_grad=False,
        )
        w2_input_scale = torch.nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32, device=layer._load_device),
            requires_grad=False,
        )
        layer.register_parameter("w13_input_scale", w13_input_scale)
        layer.register_parameter("w2_input_scale", w2_input_scale)
        set_weight_attrs(
            w13_input_scale, {**extra_weight_attrs, "weight_loader": _discard_loader}
        )
        set_weight_attrs(
            w2_input_scale, {**extra_weight_attrs, "weight_loader": _discard_loader}
        )

    def get_online_nvfp4_to_mxfp4_weight_loader(self, layer, original_weight_loader):
        """NVFP4 MoE loader: expert-wise dequant+requant once all source bytes
        are in place."""
        bulk_names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
        scale2_names = ["w13_weight_scale_2", "w2_weight_scale_2"]

        def loader(param, loaded_weight, weight_name, shard_id, expert_id):
            is_scale_2 = "weight_scale_2" in weight_name
            is_scale = ("weight_scale" in weight_name) and not is_scale_2
            is_w13 = "w13" in weight_name
            assert torch.cuda.current_device() == layer._load_device.index

            with layer._nvfp4_loading_lock:
                if is_scale_2:
                    name = "w13_weight_scale_2" if is_w13 else "w2_weight_scale_2"
                elif is_scale:
                    name = "w13_weight_scale" if is_w13 else "w2_weight_scale"
                else:
                    name = "w13_weight" if is_w13 else "w2_weight"
                param = getattr(layer, name)

            counter = CopyNumelCounter()
            with counter:
                original_weight_loader(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )

            with layer._nvfp4_loading_lock:
                layer._nvfp4_loaded_numel += counter.copied_numel
                total = sum(
                    getattr(layer, name).numel() for name in bulk_names + scale2_names
                )
                if layer._nvfp4_loaded_numel == total:
                    self._requantize_nvfp4_to_mxfp4(layer, "w13")
                    self._requantize_nvfp4_to_mxfp4(layer, "w2")
                    for name in scale2_names:
                        delattr(layer, name)
                    del layer._load_device

        return loader

    def _requantize_nvfp4_to_mxfp4(self, layer, prefix):
        # dynamic_mxfp4_quant is 2-D only; loop over experts.
        packed_weight = getattr(layer, f"{prefix}_weight")
        weight_scale = getattr(layer, f"{prefix}_weight_scale")
        weight_scale_2 = getattr(layer, f"{prefix}_weight_scale_2")

        # Zero-pad the intermediate dim up to the AITER MoE alignment before the
        # MXFP4 requant. (process_weights_after_loading's e8m0_shuffle pads column
        # count up to a multiple of 8 which could cause weight K-blocks to be
        # miscalculated, leading to scale misalignment and garbage output
        inter_pad = 0
        if _use_aiter_moe_layout:
            if prefix == "w2":  # [E, hidden, inter // 2]
                real_inter = packed_weight.shape[-1] * 2
            else:  # w13
                real_inter = packed_weight.shape[1] // 2
            _, w2_down_dim, _ = get_moe_weight_sizes(
                real_inter, is_concat=True, is_packed=True, is_aiter_moe=True
            )
            inter_pad = max(0, w2_down_dim * 2 - real_inter)

        num_experts = packed_weight.shape[0]
        # Write each expert's MXFP4 result into a preallocated destination
        mxfp4_weight = None
        mxfp4_scale = None
        for expert_idx in range(num_experts):
            if prefix == "w13":
                # weight_scale_2[expert_idx] = [gate_scale, up_scale]; the fused
                # weight is [gate_rows; up_rows] so expand each scalar over its
                # half as a per-row [2I, 1] multiplier.
                half = packed_weight[expert_idx].shape[0] // 2
                expert_scale_2 = torch.cat(
                    [
                        weight_scale_2[expert_idx, 0].repeat(half),
                        weight_scale_2[expert_idx, 1].repeat(half),
                    ]
                ).view(-1, 1)
            else:  # w2: single per-expert per-tensor scalar
                expert_scale_2 = weight_scale_2[expert_idx]
            dequantized_weight = dequantize_nvfp4(
                packed_weight[expert_idx],
                weight_scale[expert_idx],
                expert_scale_2,
                out_dtype=torch.float32,
            )
            if inter_pad:
                if prefix == "w2":
                    # Pad the trailing K dim with zeros.
                    dequantized_weight = torch.nn.functional.pad(
                        dequantized_weight, (0, inter_pad)
                    )
                else:
                    # w13: pad each of the gate/up halves' rows so the [gate; up]
                    # split properly
                    half_rows = dequantized_weight.shape[0] // 2
                    gate = torch.nn.functional.pad(
                        dequantized_weight[:half_rows], (0, 0, 0, inter_pad)
                    )
                    up = torch.nn.functional.pad(
                        dequantized_weight[half_rows:], (0, 0, 0, inter_pad)
                    )
                    dequantized_weight = torch.cat([gate, up], dim=0)
            requantized_weight, requantized_scale = dynamic_mxfp4_quant(
                dequantized_weight
            )
            if mxfp4_weight is None:
                mxfp4_weight = torch.empty(
                    (num_experts, *requantized_weight.shape),
                    dtype=requantized_weight.dtype,
                    device=requantized_weight.device,
                )
                mxfp4_scale = torch.empty(
                    (num_experts, *requantized_scale.shape),
                    dtype=requantized_scale.dtype,
                    device=requantized_scale.device,
                )
            mxfp4_weight[expert_idx] = requantized_weight
            mxfp4_scale[expert_idx] = requantized_scale
        setattr(
            layer,
            f"{prefix}_weight",
            torch.nn.Parameter(mxfp4_weight, requires_grad=False),
        )
        setattr(
            layer,
            f"{prefix}_weight_scale",
            torch.nn.Parameter(mxfp4_scale, requires_grad=False),
        )

    def get_online_weight_loader(self, layer, original_weight_loader):
        """
        Wrap the original weight loader to perform online MXFP4 quantization for MoE layers.
        """

        def online_mxfp4_moe_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
        ):
            if dynamic_mxfp4_quant is None:
                raise NotImplementedError(
                    "Online MXFP4 quantization for MoE is only supported on AMD GPUs."
                )

            # Determine which weight parameter we're loading (w13 or w2)
            is_w13 = "w13" in weight_name
            is_w2 = "w2" in weight_name

            # Initialize weight on device if first load
            if is_w13 and layer._w13_loaded_numel == 0:
                layer.w13_weight = torch.nn.Parameter(
                    torch.empty_like(param.data, device=layer._load_device),
                    requires_grad=False,
                )
                param = layer.w13_weight
            elif is_w2 and layer._w2_loaded_numel == 0:
                layer.w2_weight = torch.nn.Parameter(
                    torch.empty_like(param.data, device=layer._load_device),
                    requires_grad=False,
                )
                param = layer.w2_weight

            # Move to device for faster quantization
            loaded_weight = loaded_weight.to(layer._load_device)

            if is_w13:
                param = layer.w13_weight
            elif is_w2:
                param = layer.w2_weight

            # In case TP>1, the weight loader logic uses narrow so we cannot directly rely on `param.shape` or `loaded_weight.shape`.
            copy_numel_counter = CopyNumelCounter()
            with copy_numel_counter:
                original_weight_loader(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )

            if is_w13:
                layer._w13_loaded_numel += copy_numel_counter.copied_numel
                target_loaded_numel = layer.w13_weight.numel()
                current_loaded = layer._w13_loaded_numel
            elif is_w2:
                layer._w2_loaded_numel += copy_numel_counter.copied_numel
                target_loaded_numel = layer.w2_weight.numel()
                current_loaded = layer._w2_loaded_numel
            else:
                raise ValueError("Expected w13 or w2.")

            if copy_numel_counter.copied_numel == 0:
                return

            assert current_loaded <= target_loaded_numel, (
                f"target_loaded_numel={target_loaded_numel}, current_loaded={current_loaded}"
            )

            # Delay online quantization until all tensor shards (e.g. w1 and w3) are loaded, to avoid having to re-quantize later on.
            if is_w13 and layer._w13_loaded_numel == target_loaded_numel:
                self._quantize_w13_online(layer, dynamic_mxfp4_quant)
            elif is_w2 and layer._w2_loaded_numel == target_loaded_numel:
                self._quantize_w2_online(layer, dynamic_mxfp4_quant)

        return online_mxfp4_moe_weight_loader

    def quantize_shared_expert(
        self, loaded_weight: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize an unquantized shared-expert projection to MXFP4.

        The whole tensor is quantized and the caller shards the packed result,
        so every rank produces the bytes an offline-quantized checkpoint would
        carry for its own shard.  `device` is the load device create_weights
        recorded: the loader's `with torch.device(...)` only wraps model
        construction, so torch's default device is back to CPU by the time
        weights arrive, and it is thread-local besides.
        """
        if dynamic_mxfp4_quant is None:
            raise NotImplementedError(
                "Fusing an unquantized shared expert into MXFP4 routed experts "
                "needs aiter's dynamic_mxfp4_quant, which is AMD ROCm only."
            )
        return dynamic_mxfp4_quant(loaded_weight.to(device))

    def get_online_fp8_to_mxfp4_weight_loader(self, layer, original_weight_loader):
        """
        Wrap the original weight loader to perform FP8 to MXFP4 requantization for MoE layers.

        This loader handles:
        1. Loading FP8 weights (w13_weight, w2_weight) and weight_scale_inv parameters
        2. Waiting for all experts to be loaded
        3. Dequantizing FP8 -> BF16 using weight_scale_inv
        4. Requantizing BF16 -> MXFP4
        """

        def online_fp8_to_mxfp4_moe_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
        ):
            is_w13_weight = "w13_weight" in weight_name and "scale" not in weight_name
            is_w2_weight = "w2_weight" in weight_name and "scale" not in weight_name
            is_w13_scale = "w13_weight_scale_inv" in weight_name
            is_w2_scale = "w2_weight_scale_inv" in weight_name

            # Sanity multi-threaded load check.
            assert torch.cuda.current_device() == layer._load_device.index

            # Materialize FP8 parameters on first load from meta device. Adds a small but manageable overhead compared to materializing one by one - but weights are loaded in order layer by layer so it is fine.
            with layer._fp8_loading_lock:
                if not layer._fp8_materialized:
                    # w13_weight
                    assert layer.w13_weight.device.type == "meta"
                    materialized = torch.nn.Parameter(
                        torch.empty_like(
                            layer.w13_weight.data, device=layer._load_device
                        ),
                        requires_grad=False,
                    )
                    copy_missing_attrs(layer.w13_weight, materialized)
                    layer.w13_weight = materialized

                    # w13_weight_scale_inv
                    materialized = torch.nn.Parameter(
                        torch.empty_like(
                            layer.w13_weight_scale_inv.data, device=layer._load_device
                        ),
                        requires_grad=False,
                    )
                    copy_missing_attrs(layer.w13_weight_scale_inv, materialized)
                    layer.w13_weight_scale_inv = materialized

                    # w2_weight
                    assert layer.w2_weight.device.type == "meta"
                    materialized = torch.nn.Parameter(
                        torch.empty_like(
                            layer.w2_weight.data, device=layer._load_device
                        ),
                        requires_grad=False,
                    )
                    copy_missing_attrs(layer.w2_weight, materialized)
                    layer.w2_weight = materialized

                    # w2_weight_scale_inv
                    assert layer.w2_weight_scale_inv.device.type == "meta"
                    materialized = torch.nn.Parameter(
                        torch.empty_like(
                            layer.w2_weight_scale_inv.data, device=layer._load_device
                        ),
                        requires_grad=False,
                    )
                    copy_missing_attrs(layer.w2_weight_scale_inv, materialized)
                    layer.w2_weight_scale_inv = materialized

                    # Mark as materialized to prevent other threads from doing it again.
                    layer._fp8_materialized = True

                if is_w13_weight:
                    param = layer.w13_weight
                elif is_w2_weight:
                    param = layer.w2_weight
                elif is_w13_scale:
                    param = layer.w13_weight_scale_inv
                elif is_w2_scale:
                    param = layer.w2_weight_scale_inv

            # Track how much data we are actually loading (`narrow` used in weight loader)
            copy_numel_counter = CopyNumelCounter()
            with copy_numel_counter:
                original_weight_loader(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )

            with layer._fp8_loading_lock:
                layer._fp8_loaded_numel += copy_numel_counter.copied_numel

                total_target_numel = (
                    layer.w13_weight.numel()
                    + layer.w2_weight.numel()
                    + layer.w13_weight_scale_inv.numel()
                    + layer.w2_weight_scale_inv.numel()
                )

                # Sanity check
                assert layer._fp8_loaded_numel <= total_target_numel

                # Perform dequantization and requantization only when all data is loaded AND no other threads are still loading.
                if layer._fp8_loaded_numel == total_target_numel:
                    if dynamic_mxfp4_quant is None:
                        raise NotImplementedError(
                            "MXFP4 quantization for MoE is only supported on AMD GPUs."
                        )

                    assert layer.w13_weight.device.type == "cuda"
                    assert layer.w13_weight_scale_inv.device.type == "cuda"
                    assert layer.w13_weight.dtype != torch.uint8

                    # Dequantize and requantize w13
                    w13_bf16 = dequantize_fp8(
                        layer.w13_weight,
                        layer.w13_weight_scale_inv,
                        block_size=self.dequantization_config.weight_block_size,
                    )

                    qw13_weight_list = []
                    w13_weight_scale_list = []
                    for expert_idx in range(w13_bf16.shape[0]):
                        # NOTE: dynamic_mxfp4_quant does not accept 3D inputs.
                        qweight, weight_scale = dynamic_mxfp4_quant(
                            w13_bf16[expert_idx]
                        )
                        qw13_weight_list.append(qweight)
                        w13_weight_scale_list.append(weight_scale)

                    qw13_weight = torch.stack(qw13_weight_list)
                    w13_weight_scale = torch.stack(w13_weight_scale_list)

                    # Dequantize and requantize w2
                    w2_bf16 = dequantize_fp8(
                        layer.w2_weight,
                        layer.w2_weight_scale_inv,
                        block_size=self.dequantization_config.weight_block_size,
                    )

                    qw2_weight_list = []
                    w2_weight_scale_list = []
                    for expert_idx in range(w2_bf16.shape[0]):
                        # NOTE: dynamic_mxfp4_quant does not accept 3D inputs.
                        qweight, weight_scale = dynamic_mxfp4_quant(w2_bf16[expert_idx])
                        qw2_weight_list.append(qweight)
                        w2_weight_scale_list.append(weight_scale)

                    qw2_weight = torch.stack(qw2_weight_list)
                    w2_weight_scale = torch.stack(w2_weight_scale_list)

                    # Replace FP8 parameters with MXFP4 parameters
                    layer.w13_weight = torch.nn.Parameter(
                        qw13_weight, requires_grad=False
                    )
                    layer.w13_weight_scale = torch.nn.Parameter(
                        w13_weight_scale, requires_grad=False
                    )
                    layer.w2_weight = torch.nn.Parameter(
                        qw2_weight, requires_grad=False
                    )
                    layer.w2_weight_scale = torch.nn.Parameter(
                        w2_weight_scale, requires_grad=False
                    )

                    # Clean up FP8 parameters and tracking attributes
                    del layer.w13_weight_scale_inv
                    del layer.w2_weight_scale_inv
                    del layer._fp8_materialized
                    del layer._load_device
                    del layer._fp8_loading_lock

        return online_fp8_to_mxfp4_moe_weight_loader

    def _quantize_w13_online(self, layer, dynamic_mxfp4_quant):
        qw13_weight = torch.empty(
            layer.w13_weight.shape[0],
            layer.w13_weight.shape[1],
            layer.w13_weight.shape[2] // 2,
            dtype=torch.uint8,
            device=layer._load_device,
        )

        for expert in range(layer.w13_weight.shape[0]):
            qweight, weight_scale = dynamic_mxfp4_quant(layer.w13_weight.data[expert])
            assert qw13_weight[expert].shape == qweight.shape
            assert qw13_weight[expert].dtype == qweight.dtype
            qw13_weight[expert] = qweight

            assert layer.w13_weight_scale[expert].shape == weight_scale.shape
            assert layer.w13_weight_scale[expert].dtype == weight_scale.dtype
            layer.w13_weight_scale[expert] = weight_scale

        layer.w13_weight = torch.nn.Parameter(qw13_weight, requires_grad=False)

    def _quantize_w2_online(self, layer, dynamic_mxfp4_quant):
        qw2_weight = torch.empty(
            layer.w2_weight.shape[0],
            layer.w2_weight.shape[1],
            layer.w2_weight.shape[2] // 2,
            dtype=torch.uint8,
            device=layer._load_device,
        )

        for expert in range(layer.w2_weight.shape[0]):
            qweight, weight_scale = dynamic_mxfp4_quant(layer.w2_weight.data[expert])
            qw2_weight[expert] = qweight
            layer.w2_weight_scale[expert] = weight_scale

        layer.w2_weight = torch.nn.Parameter(qw2_weight, requires_grad=False)

    def _runs_aiter_deterministic_moe(self, layer: torch.nn.Module) -> bool:
        """Whether deterministic mode runs these experts through AITER's
        fused_moe(deterministic=True), which takes gate/up-interleaved weights: on
        the AITER runner, without expert parallelism, with bf16 output and shapes
        within its limits. Other layers keep the default layout and path."""
        from sglang.srt.layers.moe.moe_runner.aiter import (
            aiter_deterministic_moe_covers,
            aiter_deterministic_moe_fits,
            deterministic_inference_enabled,
        )

        return (
            deterministic_inference_enabled()
            and _is_gfx95
            and self._owns_moe_runner
            # the standard dispatcher builds its expert mask at the first dispatch
            and layer.moe_ep_size == 1
            and layer.dispatcher.expert_mask_gpu is None
            and layer.moe_runner_config.params_dtype == torch.bfloat16
            and aiter_deterministic_moe_covers(layer.moe_runner_config)
            and aiter_deterministic_moe_fits(
                layer.w13_weight,
                layer.w2_weight,
                # the same pads apply_weights passes (NVFP4-source layers set none)
                hidden_pad=getattr(layer, "hidden_pad", 0),
                intermediate_pad=self._aiter_intermediate_pad(
                    layer, layer.moe_runner_config
                ),
                # apply_weights passes no expert biases to the runner
                has_b13=False,
                has_b2=False,
            )
            and self._aiter_stage2_runs_deterministic(layer)
        )

    def _aiter_stage2_runs_deterministic(self, layer: torch.nn.Module) -> bool:
        """The runtime check also keeps layers with a stage-2 activation scale or a
        scattered stage-2 output on the default path; read both from the quant info
        apply_weights builds, so the load-time and runtime rules match."""
        quant_info = self._aiter_quant_info(layer)
        return (
            quant_info.a2_scale is None
            and (quant_info.fused_moe_kwargs or {}).get("stage2_scatter") is None
        )

    def _aiter_intermediate_pad(
        self, layer: torch.nn.Module, config: MoeRunnerConfig
    ) -> int:
        from sglang.srt.layers.moe.moe_runner.aiter import aiter_swiglu_oai_limit

        # The pad rows are zero-filled, so computing them is exact; declaring them
        # makes AITER's CK-Tile SwiGLU-OAI stage 1 wrong on the separated gate/up
        # layout (ROCm/aiter#3862).
        if aiter_swiglu_oai_limit(config) is not None:
            return 0
        return getattr(layer, "intermediate_pad", 0)

    def _shuffle_gu_interleaved(self, layer: torch.nn.Module) -> None:
        """Preshuffle into the GU-interleaved layout the a16w4/a8w4 kernels read.

        Scales stay 2-D; opus_moe rejects the 3-D form the a4w4 path keeps.
        """
        num_experts = layer.w13_weight_scale.shape[0]

        layer.w13_weight.data = shuffle_weight_a16w4(layer.w13_weight, 16, True)
        w13_weight_scale = shuffle_scale_a16w4(
            layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
            num_experts,
            True,
        )
        layer.w2_weight.data = shuffle_weight_a16w4(layer.w2_weight, 16, False)
        w2_weight_scale = shuffle_scale_a16w4(
            layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
            num_experts,
            False,
        )

        # Tagged so apply_weights can carry the flag across .view(float4_e2m1fn_x2)
        # and aiter's fused_moe selects the preshuffle_on kernel family.
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True

        layer.w13_weight_scale = torch.nn.Parameter(
            w13_weight_scale, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(w2_weight_scale, requires_grad=False)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType
        from sglang.srt.layers.moe.token_dispatcher.base import (
            build_dispatcher_quant_config,
        )

        if _use_triton_w4a16:
            self._process_weights_triton_w4a16(layer)
            return
        if (
            not _use_aiter_moe_layout
            and getattr(layer, "_gluon_moe_backend", None) is None
        ):
            raise RuntimeError(
                "Quark MXFP4 MoE weight post-processing requires aiter on this "
                "device (set SGLANG_USE_AITER=1 and install aiter). Consumer RDNA "
                "(gfx11 / gfx120) uses the W4A16 triton path."
            )
        if not getattr(self, "_owns_moe_weight_layout", False):
            raise RuntimeError(
                "Quark MXFP4 weight preshuffling requires a backend that owns "
                "the resulting weight layout."
            )

        if (
            not self.is_checkpoint_mxfp4_serialized
            or self.dequantization_config is not None
        ):
            # Quantization already happened during weight loading.
            # This covers both:
            # - Online quantization from BF16/FP16 -> MXFP4
            # - Requantization from FP8 -> MXFP4
            assert layer.w13_weight.dtype == torch.uint8
            assert layer.w2_weight.dtype == torch.uint8
            assert layer.w13_weight_scale.dtype == torch.uint8
            assert layer.w2_weight_scale.dtype == torch.uint8

        # AITER picks the SiTUv2 activation dtype at runtime: A8W4 and the
        # A16W4 default read the preshuffled GU-interleaved layout, only A4W4
        # reads the separated layout below. The mxfp4 MoE method agrees.
        if (
            _is_shuffle_moe_mxfp4
            and not _is_gfx1250
            and layer.moe_runner_config.activation == "situ"
            and _aiter_situ_uses_gu_interleaved_weights()
        ):
            self._shuffle_gu_interleaved(layer)
            if hasattr(layer, "dispatcher"):
                layer.dispatcher.set_quant_config(
                    build_dispatcher_quant_config(
                        layer,
                        torch.float4_e2m1fn_x2,
                        AiterQuantType.PER_1X32,
                        gate_up_interleaved=_is_gfx1250,
                    )
                )
            return

        if (
            _is_shuffle_moe_mxfp4
            and not _is_gfx1250
            and self._runs_aiter_deterministic_moe(layer)
        ):
            self._shuffle_gu_interleaved(layer)
            layer.w13_gu_interleaved = True
            if hasattr(layer, "dispatcher"):
                layer.dispatcher.set_quant_config(
                    {"weight_dtype": torch.float4_e2m1fn_x2}
                )
            return

        # Pre-shuffle weight scales
        if _is_gfx1250:
            # gfx1250 grouped MoE GEMM consumes B-scales in the n32k4 layout.
            num_experts = layer.w13_weight_scale.shape[0]
            layer.w13_weight_scale.data = moe_shuffle_scale(
                layer.w13_weight_scale.contiguous(),
                experts_cnt=num_experts,
                is_guinterleave=True,
                gate_up=True,
            )
            layer.w2_weight_scale.data = moe_shuffle_scale(
                layer.w2_weight_scale.contiguous(), experts_cnt=num_experts
            )
        else:
            s0, s1, _ = layer.w13_weight_scale.shape
            w13_weight_scale = layer.w13_weight_scale.view(s0 * s1, -1)
            w13_weight_scale = e8m0_shuffle(w13_weight_scale)
            layer.w13_weight_scale.data = w13_weight_scale.view(s0, s1, -1)

            s0, s1, _ = layer.w2_weight_scale.shape
            w2_weight_scale = layer.w2_weight_scale.view(s0 * s1, -1)
            w2_weight_scale = e8m0_shuffle(w2_weight_scale)
            layer.w2_weight_scale.data = w2_weight_scale.view(s0, s1, -1)
        # Pre-shuffle weight
        if _is_gfx1250:
            # gfx1250 grouped kernel expects GUGU (gate/up row-interleaved) layout.
            # moe_shuffle_weight does interleave_gate_up_rows then tile shuffle,
            # which is what grouped_gemm_gfx1250_a8w4 reads.
            layer.w13_weight.data = moe_shuffle_weight(
                layer.w13_weight.contiguous(), is_guinterleave=True, gate_up=True
            )
            layer.w2_weight.data = moe_shuffle_weight(layer.w2_weight.contiguous())
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True
        elif _is_shuffle_moe_mxfp4:
            layer.w13_weight.data = shuffle_weight(
                layer.w13_weight.contiguous(), (16, 16)
            )
            layer.w2_weight.data = shuffle_weight(
                layer.w2_weight.contiguous(), (16, 16)
            )
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True

        if hasattr(layer, "dispatcher"):
            # Weights are stored as torch.uint8 but semantically MXFP4
            layer.dispatcher.set_quant_config(
                build_dispatcher_quant_config(
                    layer,
                    torch.float4_e2m1fn_x2,
                    AiterQuantType.PER_1X32,
                    gate_up_interleaved=_is_gfx1250,
                )
            )

        from sglang.srt.layers.moe.gluon_backend import prepare_gluon_moe_weights

        prepare_gluon_moe_weights(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        from sglang.srt.layers.moe.utils import (
            get_moe_a2a_backend,
            get_moe_runner_backend,
        )

        self.moe_runner_config = moe_runner_config
        self._owns_moe_runner = False
        self._owns_moe_weight_layout = False
        if _use_triton_w4a16:
            return
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and get_moe_a2a_backend().supports_aiter():
            moe_runner_backend = MoeRunnerBackend.AITER

        if moe_runner_backend.is_gluon():
            # Gluon consumes the serialized MXFP4 weights through the
            # whole-layer DeepseekV2MoE backend before this scheme's ordinary
            # routed-expert apply path.
            self.runner = None
            self._owns_moe_weight_layout = True
        elif moe_runner_backend.is_aiter():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
            self._owns_moe_runner = True
            self._owns_moe_weight_layout = True
        else:
            raise NotImplementedError(
                "Quark MXFP4 MoE currently requires the AITER runner; "
                f"got {moe_runner_backend.value!r}."
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if _use_triton_w4a16:
            return self._apply_triton_w4a16(dispatch_output)

        return self.runner.run(dispatch_output, self._aiter_quant_info(layer))

    def _aiter_quant_info(self, layer: torch.nn.Module):
        """The quant info apply_weights passes to the AITER runner; the load-time
        check in _runs_aiter_deterministic_moe reads the same object."""
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
            aiter_swiglu_oai_limit,
        )

        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        if hasattr(layer.w13_weight, "is_shuffled"):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        if _is_gfx1250:
            from aiter.ops.flydsl.moe_common import GateMode

            _fused_moe_kwargs = {"gate_mode": GateMode.INTERLEAVE.value}
        elif _is_gfx95:
            from aiter.ops.flydsl.moe_common import GateMode

            # Quark checkpoints store gate and up projections as separate
            # contiguous row ranges. Keep that ordering for correctness, unless the
            # weights were preshuffled GU-interleaved (deterministic mode).
            _fused_moe_kwargs = {
                "gate_mode": (
                    GateMode.INTERLEAVE.value
                    if layer.w13_gu_interleaved
                    else GateMode.SEPARATED.value
                )
            }
        else:
            _fused_moe_kwargs = None

        swiglu_oai_limit = aiter_swiglu_oai_limit(self.moe_runner_config)

        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            expert_mask=layer.dispatcher.expert_mask_gpu,
            hidden_pad=getattr(layer, "hidden_pad", 0),
            intermediate_pad=self._aiter_intermediate_pad(
                layer, self.moe_runner_config
            ),
            swiglu_limit=(
                swiglu_oai_limit or self.moe_runner_config.swiglu_limit or 0.0
            ),
            fused_moe_kwargs=_fused_moe_kwargs,
        )
        return quant_info

    def _process_weights_triton_w4a16(self, layer: torch.nn.Module) -> None:
        from triton_kernels.matmul import FlexCtx, PrecisionConfig

        assert (
            self.is_checkpoint_mxfp4_serialized and self.dequantization_config is None
        ), "The W4A16 triton path only supports serialized MXFP4 checkpoints."
        assert self.moe_runner_config.activation == "silu", (
            f"The W4A16 triton path only supports silu, got {self.moe_runner_config.activation}"
        )
        cfg = self.moe_runner_config
        if cfg.gemm1_beta not in (None, 1, 1.0):
            raise NotImplementedError(
                f"W4A16 triton path supports gemm1_beta=1, got {cfg.gemm1_beta}"
            )
        # The W4A16 fallback consumes StandardDispatchOutput (it needs
        # topk_output). An all-to-all backend such as DeepEP dispatches a
        # different result with no topk_output and would fail in the forward,
        # so reject it here, at load, instead of mid-forward.
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            raise NotImplementedError(
                "Quark MXFP4 W4A16 MoE fallback only supports standard dispatch; "
                "an all-to-all MoE backend (e.g. DeepEP) has no topk_output. "
                "Disable --moe-a2a-backend for this path."
            )
        # Resolve the activation once, here, so the eager forward does no per-call
        # work. With gemm1_alpha a clamp is SwiGLU-OAI. Without it, swiglu_limit
        # clamps the gate before the SiLU (GLM-5.3-Flash), while gemm1_clamp_limit
        # alone clamps after it (Ling-3), which this path does not implement.
        alpha = cfg.gemm1_alpha
        if alpha is None and cfg.gemm1_clamp_limit and not cfg.swiglu_limit:
            raise NotImplementedError(
                "W4A16 clamped MoE supports gemm1_clamp_limit only with gemm1_alpha "
                "(SwiGLU-OAI); without it, only swiglu_limit is supported."
            )
        if alpha is None:
            clamp_limit = float(cfg.swiglu_limit or 0.0)
        else:
            clamp_limit = float(cfg.gemm1_clamp_limit or cfg.swiglu_limit or 0.0)
        self._w4a16_clamp_limit = clamp_limit
        self._w4a16_alpha = float(alpha) if alpha is not None else None
        logger.info_once(
            f"Quark MXFP4 MoE on {_arch}: no FP4 MoE kernel, running the checkpoint as "
            "W4A16 (bf16 activations, MXFP4 weights upcast in triton_kernels)."
        )
        self.num_experts = layer.w13_weight.shape[0]
        self.intermediate_size = layer.w13_weight.shape[1] // 2
        self._w4a16_tile_table = _w4a16_opt_flags_table(
            self.num_experts, layer.w2_weight.shape[1], self.intermediate_size
        )

        def swizzle(name):
            weight, flex, scale = _swizzle_mxfp4(
                getattr(layer, f"{name}_weight").data,
                getattr(layer, f"{name}_weight_scale").data,
                _TRITON_W4A16_NUM_WARPS,
            )
            return weight, PrecisionConfig(
                b_mx_scale=scale,
                b_microblock_size=OCP_MX_BLOCK_SIZE,
                flex_ctx=FlexCtx(rhs_data=flex),
                # Keep w2's scattered rows in fp32 until the top_k sum.
                out_dtype=torch.float32 if name == "w2" else None,
            )

        for name in ("w13", "w2"):
            bias = getattr(layer, f"{name}_weight_bias", None)
            setattr(self, f"_{name}_bias", None if bias is None else bias.data)
        # The gfx942 small-batch kernel holds addresses into the gate-first weights,
        # and its Triton fallback shares that order at every batch size. The fused
        # activation reads them interleaved. Choose before converting: on some
        # triton_kernels versions every conversion copies the weights.
        self._w4a16_experts = self._w4a16_fused_act = None
        small_batch_kernel = self._covered_by_w4a16_experts_gfx942(layer)
        if not small_batch_kernel:
            self._w4a16_fused_act = self._fuse_w4a16_swiglu(layer)
        self.w13_triton_weight, self.w13_precision_config = swizzle("w13")
        self.w2_triton_weight, self.w2_precision_config = swizzle("w2")
        if small_batch_kernel:
            self._w4a16_experts = self._prepare_w4a16_experts_gfx942(
                layer, w13_rows=_W4A16_W13_ROWS
            )
            if self._w4a16_experts is None:
                # Only a layout the kernel cannot read gets here. Free the gate-first
                # W13 before the interleaved one is made.
                self.w13_triton_weight = self.w13_precision_config = None
                self._w4a16_fused_act = self._fuse_w4a16_swiglu(layer)
                self.w13_triton_weight, self.w13_precision_config = swizzle("w13")
        # The swizzled copies above own the data now; drop the loaded tensors.
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            delattr(layer, name)
        torch.cuda.empty_cache()

    def _fuse_w4a16_swiglu(self, layer: torch.nn.Module):
        """The gate-up GEMM's fused SwiGLU-OAI, with the layer's loaded W13 put in the
        row order it reads; None, with W13 untouched, where it does not apply."""
        # Measured on gfx942 alone. swiglu_fn is SwiGLU-OAI, which needs an alpha.
        if (
            _arch != "gfx942"
            or not self._w4a16_clamp_limit
            or self._w4a16_alpha is None
        ):
            return None
        fused_act = _fused_swiglu_oai(self._w4a16_alpha, self._w4a16_clamp_limit)
        if fused_act is None:
            logger.warning_once(
                "triton_kernels has no swiglu module; the W4A16 MoE runs the clamped "
                "SwiGLU-OAI as a separate kernel instead of fused in the gate-up GEMM."
            )
            return None
        _interleave_gate_up_(layer.w13_weight.data)
        _interleave_gate_up_(layer.w13_weight_scale.data)
        if self._w13_bias is not None:
            _interleave_gate_up_(self._w13_bias)
            # Its rows are no longer in the loaded order; self._w13_bias keeps the data.
            del layer.w13_weight_bias
        return fused_act

    def _w4a16_experts_gfx942_args(self, layer: torch.nn.Module) -> dict:
        return dict(
            num_experts=self.num_experts,
            # fp4x2: two K a byte
            hidden_size=2 * layer.w13_weight.shape[2],
            intermediate_size=self.intermediate_size,
            top_k=self.moe_runner_config.top_k,
            alpha=self._w4a16_alpha,
            limit=self._w4a16_clamp_limit,
        )

    def _covered_by_w4a16_experts_gfx942(self, layer: torch.nn.Module) -> bool:
        """Whether the small-batch kernel takes this layer, from the loaded tensors."""
        # The kernel supports only clamped SwiGLU-OAI without bias and takes top_k
        # routed columns alone. Its sums follow the batch's routing, so deterministic
        # inference skips it.
        if (
            _arch != "gfx942"
            or not self._w4a16_clamp_limit
            or self._w4a16_alpha is None
            or self.moe_runner_config.num_fused_shared_experts
            or self._w13_bias is not None
            or self._w2_bias is not None
            or batch_invariant_or_deterministic()
        ):
            return False
        from sglang.kernels.ops.moe.w4a16_experts_gfx942 import covers

        return covers(
            s13=layer.w13_weight_scale.data,
            s2=layer.w2_weight_scale.data,
            w13_rows=_W4A16_W13_ROWS,
            **self._w4a16_experts_gfx942_args(layer),
        )

    def _prepare_w4a16_experts_gfx942(self, layer: torch.nn.Module, *, w13_rows: str):
        from sglang.kernels.ops.moe.w4a16_experts_gfx942 import MAX_ROWS, prepare

        assert _W4A16_EXPERTS_GFX942_MAX_ROWS <= MAX_ROWS
        experts = prepare(
            w13=self.w13_triton_weight.storage.data,
            s13=self.w13_precision_config.b_mx_scale.storage.data,
            w2=self.w2_triton_weight.storage.data,
            s2=self.w2_precision_config.b_mx_scale.storage.data,
            w13_rows=w13_rows,
            **self._w4a16_experts_gfx942_args(layer),
        )
        if experts is not None:
            logger.info_once(
                "Quark MXFP4 W4A16 on gfx942: batches of up to "
                f"{_W4A16_EXPERTS_GFX942_MAX_ROWS} rows run in "
                "moe.w4a16_experts_gfx942."
            )
        return experts

    def _apply_triton_w4a16(
        self, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        from sgl_kernel import silu_and_mul
        from triton_kernels.matmul import matmul
        from triton_kernels.reduce import reduce
        from triton_kernels.tensor import make_ragged_tensor_metadata

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        num_tokens, top_k = topk_ids.shape

        if num_tokens == 0:
            # Idle rank (e.g. attention-DP): with no tokens the final
            # view(num_tokens, top_k, -1) cannot infer the hidden dim. Return the
            # empty combine input before the grouped GEMMs. x is (0, hidden_size).
            return StandardCombineInput(hidden_states=x)

        # A batch of up to 64 rows, a decode step or a prefill that short,
        # runs on gfx942 in a hand-written kernel over the same weights.
        if (
            self._w4a16_experts is not None
            and num_tokens <= _W4A16_EXPERTS_GFX942_MAX_ROWS
            and top_k == self.moe_runner_config.top_k
            and x.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.moe.w4a16_experts_gfx942 import (
                w4a16_experts_gfx942,
            )

            out = w4a16_experts_gfx942(
                layer=self._w4a16_experts,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
            return StandardCombineInput(hidden_states=out)

        # Expert-major routing for triton_kernels: row i of the grouped GEMM is flat
        # slot combine[i] (= token * top_k + j), sorted by expert id. Everything
        # stays on device (no bincount) so this is CUDA-graph capturable.
        # -1 ids (experts on other EP ranks) go to an extra bucket that sorts last,
        # gets no GEMM rows, and is zeroed before the top_k reduction.
        valid = topk_ids.reshape(-1) >= 0
        # The one-kernel routing is validated on gfx942; consumer RDNA keeps torch.
        combine, gather, gammas, counts = _route_w4a16_experts(
            _arch, topk_ids, topk_weights, self.num_experts
        )
        ragged = make_ragged_tensor_metadata(counts[:-1], num_tokens * top_k)

        w13_matmul = w2_matmul = matmul
        if self._w4a16_tile_table is not None:
            w13_matmul, w2_matmul = _w4a16_tuned_matmuls(
                matmul, self._w4a16_tile_table, num_tokens
            )

        gate_up = w13_matmul(
            x,
            self.w13_triton_weight,
            self._w13_bias,
            a_ragged_metadata=ragged,
            gather_indx=gather,
            precision_config=self.w13_precision_config,
            fused_activation=self._w4a16_fused_act,
        )
        if self._w4a16_fused_act is not None:
            act = gate_up
        elif self._w4a16_clamp_limit and self._w4a16_alpha is None:
            act = _clamped_silu_and_mul(
                gate_up, self.intermediate_size, self._w4a16_clamp_limit
            ).to(x.dtype)
        elif self._w4a16_clamp_limit:
            act = _clamped_swiglu_oai(
                gate_up,
                self.intermediate_size,
                self._w4a16_alpha,
                self._w4a16_clamp_limit,
            ).to(x.dtype)
        else:
            act = torch.empty(
                (gate_up.shape[0], self.intermediate_size),
                dtype=x.dtype,
                device=x.device,
            )
            silu_and_mul(gate_up.view(-1, 2 * self.intermediate_size), act)
        out = w2_matmul(
            act,
            self.w2_triton_weight,
            self._w2_bias,
            a_ragged_metadata=ragged,
            scatter_indx=combine,
            gammas=gammas,
            precision_config=self.w2_precision_config,
        )
        # The scatter writes row i to flat slot combine[i] (num_tokens * top_k
        # rows) without reducing over top_k, so reduce here, in one kernel that
        # skips the other ranks' slots and writes x.dtype.
        out = out.view(num_tokens, top_k, -1)
        out = reduce(
            out,
            dim=1,
            mask=valid.view(num_tokens, top_k, 1).expand(out.shape),
            y_dtype=x.dtype,
        )[0]
        return StandardCombineInput(hidden_states=out)
