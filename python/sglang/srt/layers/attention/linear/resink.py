"""Boundary Attention Sink reconstruction (ReSink-Skip) helpers for hybrid linear attention.

When a hybrid model evicts prefix KV tokens (including token 0) while retaining
its linear/recurrent state (`forward_batch.retained_recurrent_state`), feeding
the carried `conv_state` and `ssm_state` directly into the first post-eviction
token corrupts the emergent attention sink at the new sequence boundary.

ReSink-Skip resolves this with zero extra KV slots and zero kernel changes:
1. Zero-pad the short causal convolution at the post-eviction boundary token.
2. Mask `(g, beta)` to `(0, 0)` at that single boundary token so the GDN
   recurrence preserves `S_pre` unchanged for `t >= 1` (`exp(0) = 1`, write = 0).
3. Overwrite only the boundary token's readout with its exact cold-start
   (`S = 0`) linear-attention output `beta_0 * <q_0_hat, k_0_hat> * v_0`.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import torch.nn.functional as F


class GDNReSinkPlan(msgspec.Struct, frozen=True):
    """Per-batch boundary indices and cold-start readouts for GDN ReSink-Skip."""

    boundary_dst: torch.Tensor  # [bs], unique start idx in [0, T-1] or sentinel T
    boundary_token_mask: torch.Tensor  # [T], bool mask of valid boundary tokens
    cold_readouts: torch.Tensor  # [bs, Hv, Dv], cold-start output at each boundary


def resink_conv_has_initial_state(
    extend_prefix_lens: torch.Tensor,
    retained_recurrent_state: Optional[torch.Tensor],
    enable_hybrid_resink: bool,
) -> torch.Tensor:
    """Compute `has_initial_state` for prefill `causal_conv1d`.

    Without ReSink, retained recurrent states carry `conv_state` across the
    eviction boundary (`(extend_prefix_lens > 0) | retained`). With ReSink,
    post-eviction requests zero-pad the short convolution at the new boundary
    while non-evicted prefix-cache requests remain unchanged.
    """
    has_initial_state = extend_prefix_lens > 0
    if retained_recurrent_state is None:
        return has_initial_state
    if not enable_hybrid_resink:
        return has_initial_state | retained_recurrent_state
    return has_initial_state & (~retained_recurrent_state)


def compute_gdn_cold_start_readout(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    *,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact cold-start (`S = 0`) GDN single-token readout.

    Args:
        query: `[N, Hq, Dk]`
        key: `[N, Hk, Dk]`
        value: `[N, Hv, Dv]`
        beta: `[N, Hv]`

    Returns:
        Cold-start readout tensor of shape `[N, Hv, Dv]` in `value.dtype`.
    """
    q = query.float()
    k = key.float()
    v = value.float()
    b = beta.float()

    if use_qk_l2norm:
        q = F.normalize(q, p=2, dim=-1, eps=l2norm_eps)
        k = F.normalize(k, p=2, dim=-1, eps=l2norm_eps)

    head_k_dim = q.shape[-1]
    scale = head_k_dim**-0.5

    num_v_heads = v.shape[1]
    if q.shape[1] != num_v_heads:
        q = q.repeat_interleave(num_v_heads // q.shape[1], dim=1)
    if k.shape[1] != num_v_heads:
        k = k.repeat_interleave(num_v_heads // k.shape[1], dim=1)

    dot = (q * k).sum(dim=-1, keepdim=True) * scale  # [N, Hv, 1]
    out = (b.unsqueeze(-1) * dot) * v  # [N, Hv, Dv]
    return out.to(value.dtype)


def prepare_gdn_resink_plan(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    query_start_loc: torch.Tensor,
    retained_recurrent_state: torch.Tensor,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, GDNReSinkPlan]:
    """Mask `(g, beta)` at post-eviction boundary tokens and precompute cold readouts.

    Fully vectorized with zero CPU-GPU synchronization. Non-retained or
    zero-length sequences map to a sentinel index `total_tokens` so index writes
    are strictly collision-free.

    Args:
        query: `[1, T, Hq, Dk]`
        key: `[1, T, Hk, Dk]`
        value: `[1, T, Hv, Dv]`
        g: `[1, T, Hv]`
        beta: `[1, T, Hv]`
        query_start_loc: `[bs + 1]` cumulative sequence starts
        retained_recurrent_state: `[bs]` bool tensor

    Returns:
        `(g_masked, beta_masked, plan)`
    """
    total_tokens = query.shape[1]
    starts = query_start_loc[:-1].to(torch.int64)
    ends = query_start_loc[1:].to(torch.int64)
    bs = starts.shape[0]
    retained = retained_recurrent_state[:bs].to(device=starts.device, dtype=torch.bool)
    valid = retained & (ends > starts)

    safe_starts = starts.clamp(max=max(total_tokens - 1, 0))
    cold_readouts = compute_gdn_cold_start_readout(
        query=query[0, safe_starts],
        key=key[0, safe_starts],
        value=value[0, safe_starts],
        beta=beta[0, safe_starts],
        use_qk_l2norm=use_qk_l2norm,
    )

    sentinel = torch.full_like(starts, total_tokens)
    boundary_dst = torch.where(valid, starts, sentinel)

    boundary_mask_pad = torch.zeros(
        total_tokens + 1, dtype=torch.bool, device=g.device
    )
    boundary_mask_pad[boundary_dst] = True
    boundary_token_mask = boundary_mask_pad[:total_tokens]

    mask_3d = boundary_token_mask[None, :, None]
    g_masked = torch.where(mask_3d, torch.zeros_like(g), g)
    beta_masked = torch.where(mask_3d, torch.zeros_like(beta), beta)

    plan = GDNReSinkPlan(
        boundary_dst=boundary_dst,
        boundary_token_mask=boundary_token_mask,
        cold_readouts=cold_readouts,
    )
    return g_masked, beta_masked, plan


def apply_gdn_resink_readout(
    core_attn_out: torch.Tensor,
    plan: GDNReSinkPlan,
) -> torch.Tensor:
    """Overwrite post-eviction boundary rows of `core_attn_out` with cold readouts.

    Args:
        core_attn_out: `[1, T, Hv, Dv]`
        plan: `GDNReSinkPlan` returned by `prepare_gdn_resink_plan`.
    """
    total_tokens = core_attn_out.shape[1]
    if total_tokens == 0:
        return core_attn_out

    sentinel_row = core_attn_out.new_zeros((1, *core_attn_out.shape[2:]))
    padded_out = torch.cat([core_attn_out[0], sentinel_row], dim=0)
    padded_out[plan.boundary_dst] = plan.cold_readouts.to(core_attn_out.dtype)
    core_attn_out[0].copy_(padded_out[:total_tokens])
    return core_attn_out
