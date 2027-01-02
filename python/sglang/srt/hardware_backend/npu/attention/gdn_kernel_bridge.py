"""Vendor-layout bridges for the generic GDN backend on Ascend.

``sgl-kernel-npu``'s mamba conv ops are channels-major (``[slots, channels,
window]``) while the Ascend mamba pool stores conv state window-major
(``[slots, window, channels]``, see ``_init_npu_conv_state``); its GDN chunk
kernel keeps the upstream FLA state layout ``[N, H, K, V]`` while the pool and
the decode kernel use ``[N, H, V, K]``. The generic ``GDNAttnBackend`` /
``TritonGDNKernel`` import these helpers on NPU so the shared code carries no
vendor signatures. ``AscendGDNAttnBackend`` (selected via ``hybrid_gdn_config``
for Qwen3-Next and friends) has its own native handling and does not go
through here.
"""

from typing import Optional, Tuple

import torch
from sgl_kernel_npu.operators.mamba import causal_conv1d_fn as _causal_conv1d_fn_npu
from sgl_kernel_npu.operators.mamba import (
    causal_conv1d_update as _causal_conv1d_update_npu,
)

# Speculative verify/rollback arguments. The pinned sgl-kernel-npu
# causal_conv1d_update op does not accept the ``retrieve_*`` /
# ``intermediate_state_indices`` ones, and its own multi-token path
# (``cache_seqlens``, ``num_accepted_tokens``, ``intermediate_conv_window``)
# has not been validated against the window-major pool view below. Reject all
# of them with a clear error instead of a TypeError deep inside the vendor
# call, or a rollback that silently updates the wrong history.
_UNSUPPORTED_VERIFY_KWARGS = (
    "cache_seqlens",
    "num_accepted_tokens",
    "intermediate_conv_window",
    "intermediate_state_indices",
    "retrieve_next_token",
    "retrieve_next_sibling",
    "retrieve_parent_token",
)


def _conv_state_kernel_view(
    conv_states: Optional[torch.Tensor], weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """Channels-major view of the window-major NPU conv pool.

    The vendor ops update ``conv_states`` in place; a transposed view lets the
    writes land back in the pool layout.
    """
    if (
        conv_states is not None
        and conv_states.ndim == 3
        and conv_states.shape[-1] == weight.shape[0]
        and conv_states.shape[-2] >= weight.shape[1] - 1
    ):
        return conv_states.transpose(-1, -2)
    return conv_states


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    query_start_loc=None,
    cache_indices=None,
    has_initial_state=None,
    conv_states=None,
    activation="silu",
    pad_slot_id=-1,
    **kwargs,
):
    return _causal_conv1d_fn_npu(
        x,
        weight,
        bias,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        conv_states=_conv_state_kernel_view(conv_states, weight),
        activation=activation,
        pad_slot_id=pad_slot_id,
        **kwargs,
    )


def causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    **kwargs,
):
    unsupported = sorted(
        name for name in _UNSUPPORTED_VERIFY_KWARGS if kwargs.get(name) is not None
    )
    if unsupported:
        raise NotImplementedError(
            "GDN speculative-decode conv rollback is not wired up for the "
            f"Ascend causal_conv1d_update op (unsupported: {', '.join(unsupported)}); "
            "disable speculative decoding for hybrid GDN models on NPU."
        )
    return _causal_conv1d_update_npu(
        x,
        _conv_state_kernel_view(conv_state, weight),
        weight,
        bias,
        activation,
        conv_state_indices=conv_state_indices,
        **kwargs,
    )


def chunk_state_from_pool(
    ssm_states: torch.Tensor, cache_indices: torch.Tensor
) -> torch.Tensor:
    """Gather pool rows ``[N, H, V, K]`` into the chunk kernel's ``[N, H, K, V]``."""
    safe_indices = cache_indices.clamp_min(0)
    return ssm_states.transpose(-1, -2)[safe_indices].contiguous()


def chunk_gating_to_kernel(
    g: Optional[torch.Tensor], beta: Optional[torch.Tensor]
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """The vendor chunk kernel wants ``[B, T, H]``; GDN computes token-major."""
    if beta is not None and beta.ndim == 2:
        beta = beta.unsqueeze(0)
    if g is not None and g.ndim == 2:
        g = g.unsqueeze(0)
    return g, beta


def chunk_result_to_pool(result: Tuple) -> Tuple:
    """``(o, final_state, h)`` from ``[N, H, K, V]`` back to ``[N, H, V, K]``.

    ``h`` stays a transposed view: the state-snapshot tracking path is
    CUDA-only today (``supports_track_state_snapshot`` is False on NPU) and
    materializes just the rows it selects.
    """
    core_attn_out, final_state, h = result
    if final_state is not None:
        final_state = final_state.transpose(-1, -2)
    if h is not None:
        h = h.transpose(-1, -2)
    return core_attn_out, final_state, h
