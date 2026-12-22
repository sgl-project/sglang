# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch reference for ``attention.minimax_m31.fp8.draft_prefix_gqa16_d128``."""

from __future__ import annotations

import torch


def reference_draft_prefix_stage1(
    *,
    bs: int,
    num_splits: int,
    q_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sliding_window_size: int = 4095,
) -> None:
    """Reference Stage 1 split-KV sliding-window attention (writes ``att_out`` and ``att_lse``)."""
    qk_scale = float(sm_scale * k_scale)
    v_s = float(v_scale)
    k_flat = k_buffer.view(k_buffer.shape[0], -1)
    v_flat = v_buffer.view(v_buffer.shape[0], -1)

    for b in range(bs):
        kv_start = int(kv_indptr[b].item())
        kv_end = int(kv_indptr[b + 1].item())
        seq_len = kv_end - kv_start
        active = max(1, min(int(num_splits), seq_len // 32))

        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())
        l_ext = q_end - q_start
        if l_ext <= 0:
            continue

        q_b = q_extend[q_start:q_end].to(torch.float32)  # [l_ext, H, D]
        kv_len_per_split = seq_len // active
        for s in range(active):
            sp_start = kv_len_per_split * s
            sp_end = seq_len if s == active - 1 else sp_start + kv_len_per_split
            if sp_end <= sp_start:
                att_out[b, :, s, :l_ext, :] = 0.0
                att_lse[b, :, s, :l_ext] = float("-inf")
                continue

            locs = kv_indices[kv_start + sp_start : kv_start + sp_end].long()
            k_sp = k_flat[locs].to(torch.float32)  # [N, D]
            v_sp = v_flat[locs].to(torch.float32)  # [N, D]
            # [H, l_ext, N]
            scores = torch.einsum("lhd,nd->hln", q_b, k_sp) * qk_scale
            if sliding_window_size > 0:
                key_pos = torch.arange(sp_start, sp_end, device=q_b.device)
                row_pos = torch.arange(l_ext, device=q_b.device)
                win_start = seq_len + row_pos - sliding_window_size
                mask = key_pos[None, :] >= win_start[:, None]
                scores = scores.masked_fill(~mask[None, :, :], float("-inf"))

            m = scores.amax(dim=-1)  # [H, l_ext]
            m_safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
            p = torch.exp(scores - m_safe[..., None])
            denom = p.sum(dim=-1)  # [H, l_ext]
            out = torch.einsum("hln,nd->hld", p, v_sp) * v_s
            out = torch.where(denom[..., None] > 0, out / denom[..., None], torch.zeros_like(out))
            lse = m + torch.log(denom)
            att_out[b, :, s, :l_ext, :] = out.to(att_out.dtype)
            att_lse[b, :, s, :l_ext] = lse.to(att_lse.dtype)
