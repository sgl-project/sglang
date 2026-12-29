"""Owner-local full KV and a single contribution from replicated window KV.

Selection remains the cycle-0 global Top-K, in its original order. Neither
bank is gathered, and an overlapping token remains two distinct keys.
Partials use base-2 LSE to match the existing CUDA DSA DCP reduction.
"""

import torch


def configure_attention(attention) -> None:
    """The DCP RadixAttention has its own head count and loop read metadata."""
    if attention.dcp_size <= 1:
        return
    target = attention.attn_mqa_for_dcp_decode
    ordinary = attention.attn_mqa
    target.loop_force_mla = ordinary.loop_force_mla
    target.loop_prefix_layer_id = ordinary.loop_prefix_layer_id
    target.loop_window = ordinary.loop_window
    target.loop_current_bank = ordinary.loop_current_bank


def owner_slots(slots: torch.Tensor, size: int, rank: int) -> torch.Tensor:
    if size < 1 or not 0 <= rank < size:
        raise ValueError(f"invalid DCP size/rank: {size}/{rank}")
    if size == 1:
        return slots
    return torch.where((slots >= 0) & (slots % size == rank), slots // size, -1)


def window_owner_slots(slots: torch.Tensor, rank: int) -> torch.Tensor:
    return slots if rank == 0 else torch.full_like(slots, -1)


def compact_owner_slots(slots: torch.Tensor, size: int, rank: int):
    if slots.is_cuda:
        from sglang.kernels.ops.attention.dsa.transform_index import (
            transform_index_page_table_dcp,
        )

        return transform_index_page_table_dcp(slots, size, rank)
    local = owner_slots(slots, size, rank)
    valid = local >= 0
    order = torch.arange(slots.shape[-1], device=slots.device).expand_as(slots)
    permutation = torch.argsort(order + (~valid) * slots.shape[-1], dim=-1)
    return torch.gather(local, -1, permutation), valid.sum(-1).to(torch.int32)


def merge_partials(a, b):
    """Stable union softmax, including the all-empty (-inf, -inf) case."""
    if a[0].is_cuda:
        from sglang.kernels.ops.attention.glm_loop_dcp_merge import merge_glm_loop_dcp

        return merge_glm_loop_dcp(a, b)
    oa, la = a
    ob, lb = b
    la, lb = la.float(), lb.float()
    maximum = torch.maximum(la, lb)
    safe_maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    wa, wb = torch.exp2(la - safe_maximum), torch.exp2(lb - safe_maximum)
    total = wa + wb
    denominator = total.clamp_min(torch.finfo(total.dtype).tiny)
    # Empty sparse kernels may return undefined output; zero it before mixing.
    oa = torch.where(wa[..., None] > 0, oa.float(), 0)
    ob = torch.where(wb[..., None] > 0, ob.float(), 0)
    output = (oa * wa[..., None] + ob * wb[..., None]) / denominator[..., None]
    lse = torch.where(total > 0, safe_maximum + torch.log2(total), -torch.inf)
    return output.to(a[0].dtype), lse.contiguous()


def forward_owned(
    backend, *, layer, forward_batch, q_all, prefix_slots, sm_scale, v_head_dim
):
    """Read the local physical pools and return a DCP (output, LSE) partial."""
    size, rank = backend.attn_dcp_size, backend.attn_dcp_rank
    q_all = q_all[:, : layer.tp_q_head_num]
    slots, counts = compact_owner_slots(prefix_slots, size, rank)
    prefix_id = (
        layer.layer_id
        if layer.loop_prefix_layer_id is None
        else layer.loop_prefix_layer_id
    )
    kv = backend.kv_layers.read(prefix_id).key()
    if kv.dtype != torch.bfloat16:
        raise NotImplementedError("GLM owner-local DCP currently requires BF16 KV")
    prefix = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=kv,
        page_table_1=slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
        topk_length=counts,
    )
    if layer.loop_prefix_layer_id is None:
        valid = (counts > 0)[:, None]
        return (
            torch.where(valid[..., None], prefix[0], 0),
            torch.where(valid, prefix[1], -torch.inf).contiguous(),
        )
    from sglang.srt.layers.attention.dsa.dsa_loop import _current_bank_window

    current_slots, valid_rows, _ = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=q_all.shape[0],
        dtype=prefix_slots.dtype,
        leading_in_range=False,
    )
    current = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=backend.kv_layers.read(layer.layer_id).key(),
        page_table_1=window_owner_slots(current_slots, rank),
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )

    # Explicitly normalize empty-bank statistics, independent of kernel behavior.
    def mask(partial, valid):
        return (
            torch.where(valid[:, None, None], partial[0], 0),
            torch.where(valid[:, None], partial[1], -torch.inf),
        )

    merged = merge_partials(
        mask(prefix, counts > 0),
        mask(current, (current_slots >= 0).any(-1) & (rank == 0)),
    )
    return mask(merged, valid_rows)
