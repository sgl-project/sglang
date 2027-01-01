# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL fused Linear+SwiGLU and packed QKV GEMM for SenseNova-U1.

Across all 42 generation layers of SenseNova-U1 (``hidden_size = 4096``,
``intermediate_size = 12288``, ``Q = 4096``, ``K = V = 1024``), dispatching the
concatenated ``[gate; up]`` weight through persistent CuTe-DSL
``linear_act_mod("swiglu", gated=True)`` with ``store_d=False`` eliminates both
intermediate ``[M, 12288]`` HBM round-trips while computing gating in FP32.
Packing ``[q; k; v]`` into a single persistent CuTe-DSL ``identity_epi`` GEMM
replaces three separate projections with one tuned SM120 launch.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched for ``quality="exact"``.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    QualityGatedFusion,
    has_forward_hooks,
    is_capture_warmed,
    is_sm120_cuda,
    load_sm120_gemm_configs,
)
from sglang.srt.utils.custom_op import register_custom_op

_MIN_M = 1024
_MID_M = 2048
_MIN_K = 1024
_MIN_N = 1024

_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()


@functools.lru_cache(maxsize=1)
def _load_quack_sensenova_sm120():
    """Lazily load SM120 CuTe-DSL SwiGLU/identity epilogues and GemmConfigs."""
    base_configs = load_sm120_gemm_configs()
    if base_configs is None:
        return None
    try:
        from quack.epilogue.library import identity_epi, linear_act_mod
    except Exception:
        return None

    swiglu_mod = linear_act_mod(
        "swiglu",
        gated=True,
        has_c=False,
        has_rowvec=False,
        has_colvec=False,
    )
    configs = {
        "swiglu_128x160": base_configs["128x160"],
        "swiglu_128x192": base_configs["128x192"],
        "qkv_128x192_sw": base_configs["128x192_sw"],
        "qkv_128x128_pp_sw": base_configs["128x128_pp_sw"],
    }
    return identity_epi, swiglu_mod, configs


def _select_swiglu_tag(m: int, k: int, n_out: int) -> str | None:
    if m < _MIN_M or k < _MIN_K or n_out < _MIN_N:
        return None
    if m < _MID_M:
        return "swiglu_128x160"
    return "swiglu_128x192"


def _select_qkv_tag(m: int, k: int, n: int) -> str | None:
    if m < _MIN_M or k < _MIN_K or n < _MIN_N:
        return None
    if m < _MID_M:
        return "qkv_128x192_sw"
    return "qkv_128x128_pp_sw"


def _sensenova_sm120_linear_swiglu_fake(
    x: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_sensenova_sm120_linear_swiglu",
    mutates_args=[],
    fake_impl=_sensenova_sm120_linear_swiglu_fake,
)
def sensenova_sm120_linear_swiglu(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL ``silu(x @ w_gate.T) * (x @ w_up.T)``."""
    loaded = _load_quack_sensenova_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 SenseNova backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("sensenova_sm120_linear_swiglu requires an SM120 CUDA GPU")
    _, swiglu_mod, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n_out = packed_weight.shape[0] // 2
    tag = _select_swiglu_tag(m, k, n_out) or "swiglu_128x192"
    out = x.new_empty((m, n_out))
    swiglu_mod(
        x2d,
        packed_weight.t(),
        None,
        out={"mAuxOut": out},
        store_d=False,
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        concat_layout=("B",),
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "swiglu", tag, x.dtype))
    return out.view(*x.shape[:-1], n_out)


def _sensenova_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_sensenova_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_sensenova_sm120_bf16_linear_fake,
)
def sensenova_sm120_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL bias-free BF16 ``x @ weight.T`` for packed QKV."""
    loaded = _load_quack_sensenova_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 SenseNova backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("sensenova_sm120_bf16_linear requires an SM120 CUDA GPU")
    identity_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_qkv_tag(m, k, n) or "qkv_128x128_pp_sw"
    out = x.new_empty((m, n))
    identity_epi(
        x2d,
        weight.t(),
        None,
        out={"D": out},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "qkv", tag, x.dtype))
    return out.view(*x.shape[:-1], n)


def _is_plain_bf16_linear(proj: Any) -> bool:
    if type(proj) is not nn.Linear:
        return False
    if proj.bias is not None:
        return False
    if getattr(proj, "_compiled_call_impl", None) is not None:
        return False
    if "forward" in vars(proj):
        return False
    if has_forward_hooks(proj, include_global=True):
        return False
    w = proj.weight
    return (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.is_contiguous()
        and w.shape[0] % 64 == 0
        and w.shape[1] % 64 == 0
    )


def _input_eligible(
    x: torch.Tensor, ref_weight: torch.Tensor
) -> tuple[int, int] | None:
    if (
        not is_sm120_cuda()
        or _load_quack_sensenova_sm120() is None
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim < 2
        or x.device != ref_weight.device
    ):
        return None
    k = int(x.shape[-1])
    if k != int(ref_weight.shape[1]) or k % 64 != 0:
        return None
    m = int(x.numel() // k)
    return m, k


def can_use_sensenova_sm120_swiglu(mlp: Any, x: torch.Tensor) -> bool:
    """Return True if ``mlp`` (gate_proj/up_proj + silu) can run SM120 CuTe-DSL."""
    if getattr(mlp, "training", False) or has_forward_hooks(mlp, include_global=True):
        return False
    cfg = getattr(mlp, "config", None)
    if getattr(cfg, "hidden_act", None) != "silu":
        return False
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    if not (_is_plain_bf16_linear(gate) and _is_plain_bf16_linear(up)):
        return False
    if gate.weight.shape != up.weight.shape or gate.weight.device != up.weight.device:
        return False
    dims = _input_eligible(x, gate.weight)
    if dims is None:
        return False
    m, k = dims
    n_out = int(gate.weight.shape[0])
    tag = _select_swiglu_tag(m, k, n_out)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "swiglu", tag, x.dtype))


def can_use_sensenova_sm120_qkv(attn: Any, x: torch.Tensor) -> bool:
    """Return True if ``attn`` generation Q/K/V projections can run SM120 CuTe-DSL."""
    if getattr(attn, "training", False) or has_forward_hooks(attn, include_global=True):
        return False
    q_proj = getattr(attn, "q_proj_mot_gen", None)
    k_proj = getattr(attn, "k_proj_mot_gen", None)
    v_proj = getattr(attn, "v_proj_mot_gen", None)
    if not (
        _is_plain_bf16_linear(q_proj)
        and _is_plain_bf16_linear(k_proj)
        and _is_plain_bf16_linear(v_proj)
    ):
        return False
    if not (
        q_proj.weight.device == k_proj.weight.device == v_proj.weight.device
        and q_proj.weight.shape[1] == k_proj.weight.shape[1] == v_proj.weight.shape[1]
    ):
        return False
    dims = _input_eligible(x, q_proj.weight)
    if dims is None:
        return False
    m, k = dims
    n_total = int(
        q_proj.weight.shape[0] + k_proj.weight.shape[0] + v_proj.weight.shape[0]
    )
    if n_total % 64 != 0:
        return False
    tag = _select_qkv_tag(m, k, n_total)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "qkv", tag, x.dtype))


def _reject_reason(owner: Any) -> str | None:
    if not is_sm120_cuda():
        return "not SM120 CUDA"
    if _load_quack_sensenova_sm120() is None:
        return "quack SM120 SenseNova backend unavailable"
    if hasattr(owner, "gate_proj") and hasattr(owner, "up_proj"):
        if not (
            _is_plain_bf16_linear(owner.gate_proj)
            and _is_plain_bf16_linear(owner.up_proj)
        ):
            return "non-BF16 or wrapped MLP projection"
        return None
    if hasattr(owner, "q_proj_mot_gen") and hasattr(owner, "k_proj_mot_gen"):
        if not (
            _is_plain_bf16_linear(owner.q_proj_mot_gen)
            and _is_plain_bf16_linear(owner.k_proj_mot_gen)
            and _is_plain_bf16_linear(owner.v_proj_mot_gen)
        ):
            return "non-BF16 or wrapped QKV projection"
        return None
    return "unrecognized SenseNova module"


SENSENOVA_SM120_GEMM = QualityGatedFusion(
    name="sensenova_sm120_gemm",
    marker_attr="_sensenova_sm120_gemm_marked",
    enabled_attr="_sensenova_sm120_gemm_enabled",
    reject_reason=_reject_reason,
)
