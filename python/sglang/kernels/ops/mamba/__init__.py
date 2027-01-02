"""State-space / Mamba kernels (causal conv1d)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend

if TYPE_CHECKING:
    import torch


# JIT is the only backend: the AOT kernel it replaced was built for CUDA alone,
# never by the ROCm / MUSA / Metal extensions. Non-CUDA resolves nothing here --
# the Triton fallback is picked by the serving wrapper's `_HAS_CONV1D_KERNEL`
# branch, not by the registry.
for _op in ("mamba.causal_conv1d_fwd", "mamba.causal_conv1d_update"):
    register_op(_op, KernelBackend.JIT, spec.CUDA_ONLY, module="causal_conv1d")
del _op

for _op, _fn in (
    ("mamba.mamba2_replayssm_verify", "verify_mamba2_replayssm_spec"),
    ("mamba.mamba2_replayssm_commit", "commit_mamba2_replayssm_after_verify"),
):
    register_op(
        _op,
        KernelBackend.FLASHINFER,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.mamba.mamba2_replayssm_spec:{_fn}",
    )
del _op, _fn

# AITER FlyDSL on gfx950 under SGLANG_USE_AITER; CausalConv1dOp falls back to
# Triton where it is unavailable or declines the batch.
for _backend, _caps, _method in (
    (KernelBackend.TRITON, frozenset(), "forward_triton"),
    (KernelBackend.FLYDSL, spec.HIP_ONLY, "forward_flydsl"),
):
    register_op(
        "mamba.causal_conv1d_fn",
        _backend,
        _caps,
        target=f"sglang.kernels.ops.mamba.causal_conv1d_triton:_CAUSAL_CONV1D_OP.{_method}",
    )
del _backend, _caps, _method


def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    conv_states: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    silu_activation: bool,
    pad_slot_id: int,
):
    """Causal depthwise conv1d forward (prefill)."""
    return get_kernel("mamba.causal_conv1d_fwd", KernelBackend.JIT)(
        x,
        weight,
        bias_,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        silu_activation,
        pad_slot_id,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    silu_activation: bool,
    cache_seqlens: Optional[torch.Tensor],
    conv_state_indices: Optional[torch.Tensor],
    pad_slot_id: int,
):
    """Causal depthwise conv1d update (decode)."""
    return get_kernel("mamba.causal_conv1d_update", KernelBackend.JIT)(
        x,
        conv_state,
        weight,
        bias_,
        silu_activation,
        cache_seqlens,
        conv_state_indices,
        pad_slot_id,
    )


__all__ = ["causal_conv1d_fwd", "causal_conv1d_update"]


# Vendored mamba_ssm-derived kernels relocated in Phase 2.5 (RFC #29630).
for _mod, _fn in [
    ("triton_ops.ssd_combined", "mamba_chunk_scan_combined"),
    ("triton_ops.mamba_ssm", "selective_state_update"),
    ("mamba_state_scatter_triton", "fused_mamba_state_scatter_with_mask"),
]:
    register_op(f"mamba.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn


# Public entry points inventoried by logical operator group (RFC #29630).
for _op in ("mamba.fused_qwen4_short_conv_state", "mamba.fused_qwen4_verify_conv"):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="qwen4_short_conv")
del _op
register_op(
    "mamba.fused_qwen4_varlen_conv",
    KernelBackend.TRITON,
    spec.CUDA_OR_HIP,
    module="qwen4_short_conv",
)
for _op in ("mamba.fused_lfm_short_conv_prefill", "mamba.fused_lfm_short_conv_decode"):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="lfm_short_conv")
del _op
register_op(
    "mamba.fill_track_conv_indices",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="sconv_tracking",
)
for _fn in ("kda_track_conv_window", "kda_track_ssm_state"):
    register_op(
        f"mamba.{_fn}", KernelBackend.TRITON, spec.CUDA_ONLY, module="kda_prefill_track"
    )
for _fn in ("triton_quant_pack_int8", "triton_dequant_unpack_int8"):
    register_op(
        f"mamba.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_OR_HIP,
        module="mamba_int8_hicache",
    )
del _fn

register_op(
    "mamba.clover_local_memory_conv",
    KernelBackend.TRITON,
    spec.CUDA_SM9X_SM10X,
    module="clover_conv_triton",
)
register_op(
    "mamba.clover_parallel_causal_conv",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="clover_verify_conv",
)
