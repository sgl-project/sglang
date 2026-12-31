"""Fully fused KDA decode step (Kimi K3 batched decode fast path).

One kernel replaces the three-kernel decode chain
``causal_conv1d_update -> kda_packed_decode -> rms_norm_gated``: it reads the
raw (pre-conv) qkv slice straight out of the fused projection GEMM output,
does the causal conv1d update (conv state shifted in the pool in place), the
delta-rule recurrence (l2-normed q/k, softplus forget gate, sigmoid beta),
and the sigmoid-gated output RMSNorm.

Kernel body vendored from the NVIDIA x Moonshot Kimi K3 optimization package
(see csrc/attention/kda_fused_decode.cuh for provenance and the list of
integration patches). Specialized for the K3 KDA decode regime:
K = V = 128, kernel width 4, T = 1 per request, with or without the gate
lower bound. Local head counts H = HV in {12, 6, 3} (K3 at TP8, TP16, TP32)
and {16, 8} (GLM-5.3-Flash at TP4, TP8) are supported; each JIT module
compiles one head count and gate form.

The model must hand off the output-norm gate (attempt-and-verify stash on the
attention layer, see kimi_k3.py), and a covered() check gates supported inputs.
Everything else falls back to the unfused chain.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, AbstractSet, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_HEADS = {3, 6, 8, 12, 16}
_CONV_STATE_W = 3  # kernel width 4 -> 3 cached tokens
_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs", "kda_fused_decode")
_tables: dict[str, Optional[dict]] = {}


def _device_name(device) -> str:
    return torch.cuda.get_device_name(device).replace(" ", "_").replace("/", "_")


def _table(device_name: str) -> Optional[dict]:
    path = os.path.join(_CONFIG_DIR, f"device_name={device_name}.json")
    if path not in _tables:
        table = None
        if os.path.exists(path):
            with open(path) as f:
                table = json.load(f)["max_blocks"]
        _tables[path] = table
    return _tables[path]


def max_fused_blocks(state_dtype: torch.dtype, device, default: float) -> float:
    """(token, head) blocks from which the unfused chain is faster on this device,
    as measured in configs/kda_fused_decode; ``default`` where unmeasured."""
    table = _table(_device_name(device))
    if table is None:
        return default
    return table.get(str(state_dtype).removeprefix("torch."), default)


@cache_once
def precompile_kda_fused_decode(
    num_heads: int, use_lower_bound: bool, state_bf16: bool
) -> Module:
    """The module for one local head count, forget-gate form and state dtype."""
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError("kda_fused_decode requires CUDA SM90+ (Hopper or later)")
    # Measured on H200 at 8/16 heads: evict-first state traffic is 1-9% faster up
    # to 1024 (token, head) blocks and 1-2% slower from 1600. Blackwell was not
    # measured with it, so it keeps the default policy.
    stream_state = num_heads in (8, 16) and current_arch().is_sm(9)
    args = make_cpp_args(
        num_heads, use_lower_bound, stream_state, is_arch_support_pdl(), state_bf16
    )
    return load_jit(
        "kda_fused_decode",
        *args,
        cuda_files=["attention/kda_fused_decode.cuh"],
        cuda_wrappers=[("run", f"KdaFusedDecodeKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def covered(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    onorm_g: torch.Tensor,
) -> bool:
    # The mbarrier waits and TMA state staging need SM90+; the build fails below.
    if not mixed_qkv.is_cuda or not current_arch().is_sm_at_least(9):
        return False
    if ssm_states.dtype not in (torch.float32, torch.bfloat16):
        return False
    return layout_covered(
        mixed_qkv,
        a,
        b,
        conv_states,
        ssm_states,
        cache_indices,
        onorm_g,
        SUPPORTED_HEADS,
    )


def layout_covered(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    onorm_g: torch.Tensor,
    supported_heads: AbstractSet[int],
) -> bool:
    """Check the packed K3 decode layout shared by fused kernels.

    Each kernel checks its device and state dtype before calling this helper.
    The state pool has shape [slots, H, 128, 128] with a 16B-aligned slot pitch.
    """
    if ssm_states.ndim != 4:
        return False
    H, V, K = ssm_states.shape[-3:]
    if H not in supported_heads:
        return False
    seg = H * 128
    conv_dim = 3 * seg
    if mixed_qkv.ndim != 2 or mixed_qkv.shape[-1] != conv_dim:
        return False
    return (
        V == 128
        and K == 128
        and a.ndim == 2
        and a.shape[-1] == seg
        and b.ndim == 2
        and b.shape[-1] == H
        and onorm_g.ndim == 2
        and onorm_g.shape[-1] == seg
        and conv_states.ndim == 3
        and conv_states.shape[-2:] == (_CONV_STATE_W, conv_dim)
        and mixed_qkv.dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and onorm_g.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and cache_indices.ndim == 1
        and cache_indices.dtype == torch.int32
        and mixed_qkv.stride(-1) == 1
        and a.stride(-1) == 1
        and b.stride(-1) == 1
        and onorm_g.stride(-1) == 1
        and conv_states.stride(-1) == 1
        # Inner [HV, V, K] must be contiguous (the kernel float4-loads V*K
        # chunks); the slot pitch (stride(-4)) is free up to 16B alignment — a locally
        # allocated pool packs it at HV*V*K, the unified / page-major pools at
        # the multi-layer envelope. The kernel reads ssm_states.stride(0), so
        # any such slot pitch is fine. (Do NOT use .view(-1, HV, V, K): that fails /
        # copies on an envelope-strided view.)
        and ssm_states.stride(-1) == 1
        and ssm_states.stride(-2) == K
        and ssm_states.stride(-3) == V * K
        # The state is staged with 1D TMA, which needs every slot 16B-aligned
        # (the dense and the K3 envelope pitches both are).
        and ssm_states.data_ptr() % 16 == 0
        and ssm_states.stride(0) * ssm_states.element_size() % 16 == 0
        and cache_indices.is_contiguous()
    )


def kda_fused_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    w_q_t: torch.Tensor,
    w_k_t: torch.Tensor,
    w_v_t: torch.Tensor,
    conv_bias: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    onorm_g: torch.Tensor,
    onorm_weight: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float,
    onorm_eps: float,
    lower_bound: Optional[float] = None,
) -> torch.Tensor:
    """In-place fused decode step: shifts `conv_states` and updates
    `ssm_states` rows selected by `cache_indices` (rows < 0 are padded
    cuda-graph slots and only zero their output), returns the gated-normed
    attention output [1, B, HV, V] (the packed-decode output layout).
    Caller must have checked covered()."""
    B = mixed_qkv.shape[0]
    H = ssm_states.shape[-3]
    seg = H * 128
    out = torch.empty((B, seg), dtype=torch.bfloat16, device=mixed_qkv.device)
    # Positional, as in the prebuild: cache_once keys keyword and positional calls apart.
    module = precompile_kda_fused_decode(
        H, lower_bound is not None, ssm_states.dtype == torch.bfloat16
    )
    module.run(
        mixed_qkv,
        a,
        b,
        conv_states,
        w_q_t,
        w_k_t,
        w_v_t,
        conv_bias,
        A_log,
        dt_bias,
        onorm_g,
        onorm_weight,
        # Pass the pool view as-is (already [slots, HV, V, K]); the kernel
        # binding reads its real slot stride via state.stride(0). A
        # .view(-1, H, 128, 128) here would break on envelope-strided pools
        # (unified / page-major) — the reshape can't fold a non-dense slot
        # pitch and would raise / silently copy.
        ssm_states,
        cache_indices,
        out,
        scale,
        onorm_eps,
        lower_bound if lower_bound is not None else 0.0,
    )
    return out.view(1, B, H, 128)
