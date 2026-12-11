"""State-space / Mamba kernels (causal conv1d)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels.registry import register_kernel
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

if TYPE_CHECKING:
    import torch


# JIT is the only backend: the AOT kernel it replaced was built for CUDA alone,
# never by the ROCm / MUSA / Metal extensions. Non-CUDA resolves nothing here --
# the Triton fallback is picked by the serving wrapper's `_HAS_CONV1D_KERNEL`
# branch, not by the registry.
register_kernel(
    KernelSpec(
        op="mamba.causal_conv1d_fwd",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.mamba.causal_conv1d:causal_conv1d_fwd",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.causal_conv1d_update",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.mamba.causal_conv1d:causal_conv1d_update",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.mamba2_replayssm_verify",
        backend=KernelBackend.FLASHINFER,
        target=(
            "sglang.kernels.ops.mamba.mamba2_replayssm_spec:"
            "verify_mamba2_replayssm_spec"
        ),
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.mamba2_replayssm_commit",
        backend=KernelBackend.FLASHINFER,
        target=(
            "sglang.kernels.ops.mamba.mamba2_replayssm_spec:"
            "commit_mamba2_replayssm_after_verify"
        ),
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.causal_conv1d_fn",
        backend=KernelBackend.TRITON,
        target=(
            "sglang.kernels.ops.mamba.causal_conv1d_triton:"
            "_CAUSAL_CONV1D_OP.forward_triton"
        ),
    )
)
# AITER FlyDSL on gfx950 under SGLANG_USE_AITER; CausalConv1dOp falls back to
# Triton where it is unavailable or declines the batch.
register_kernel(
    KernelSpec(
        op="mamba.causal_conv1d_fn",
        backend=KernelBackend.FLYDSL,
        target=(
            "sglang.kernels.ops.mamba.causal_conv1d_triton:"
            "_CAUSAL_CONV1D_OP.forward_flydsl"
        ),
        capabilities=frozenset({CapabilityRequirement.HIP}),
    )
)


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
    register_kernel(
        KernelSpec(
            op=f"mamba.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.mamba.{_mod}:{_fn}",
        )
    )
del _mod, _fn


# Public entry points inventoried by logical operator group (RFC #29630).
register_kernel(
    KernelSpec(
        op="mamba.fused_qwen4_short_conv_state",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.qwen4_short_conv:fused_qwen4_short_conv_state",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.fused_qwen4_varlen_conv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.qwen4_short_conv:fused_qwen4_varlen_conv",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.fused_qwen4_verify_conv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.qwen4_short_conv:fused_qwen4_verify_conv",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.fused_lfm_short_conv_prefill",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.lfm_short_conv:fused_lfm_short_conv_prefill",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="mamba.fused_lfm_short_conv_decode",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.lfm_short_conv:fused_lfm_short_conv_decode",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="mamba.fill_track_conv_indices",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.sconv_tracking:fill_track_conv_indices",
        capabilities=CUDA_ONLY,
    )
)
for _fn in ("kda_track_conv_window", "kda_track_ssm_state"):
    register_kernel(
        KernelSpec(
            op=f"mamba.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.mamba.kda_prefill_track:{_fn}",
            capabilities=CUDA_ONLY,
        )
    )
del _fn


register_kernel(
    KernelSpec(
        op="mamba.clover_local_memory_conv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.clover_conv_triton:clover_local_memory_conv",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(10, 9))}
        ),
    )
)


register_kernel(
    KernelSpec(
        op="mamba.clover_parallel_causal_conv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mamba.clover_verify_conv:clover_parallel_causal_conv",
        capabilities=frozenset({CapabilityRequirement.CUDA}),
    )
)
