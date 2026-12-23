#!/usr/bin/env python3
"""Layer-1 multi-rank: mid-h + conv windows bitwise-equal across CP ranks.

torchrun --nproc_per_node=2 check_kcp_midtrack_replica.py
torchrun --nproc_per_node=4 check_kcp_midtrack_replica.py
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.kda_kcp import (
    _flash_state_to_merge,
    build_hybrid_pcp_layout,
    build_kcp_plan,
    compute_kcp_track_mid_states,
    gather_kcp_raw_conv_windows,
    reference_affine_summary,
)
from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata


def _zigzag_meta(T: int, cp_size: int, cp_rank: int, device):
    # Mirror ZigzagContextParallelMetadata fields used by local_zigzag_segment_lengths.
    # For equal split: each rank gets early/late chunks from zigzag partitioning.
    from sglang.srt.layers.cp.kda_kcp import zigzag_slot_lengths_for_request

    slots = zigzag_slot_lengths_for_request(T, cp_size)
    early = slots[cp_rank]
    late = slots[2 * cp_size - 1 - cp_rank]
    return ZigzagContextParallelMetadata(
        per_rank_actual_token=[early + late],
        per_rank_logical_token=[T],
        actual_seq_q_prev_list=[early],
        actual_seq_q_next_list=[late],
        actual_seq_q_prev_tensor=torch.tensor(
            [early], device=device, dtype=torch.int32
        ),
        actual_seq_q_next_tensor=torch.tensor([late], device=device, dtype=torch.int32),
        total_q_prev_tokens=early,
        total_q_next_tokens=late,
    )


class _Mode:
    def is_target_verify(self):
        return False

    def is_draft_extend_v2(self):
        return False

    def is_context_parallel_extend(self):
        return True


class _DistGroup:
    def __init__(self, group):
        self._group = group

    def all_gather_into_tensor(self, output, input_tensor):
        dist.all_gather_into_tensor(output, input_tensor, group=self._group)

    def all_reduce(self, tensor):
        dist.all_reduce(tensor, group=self._group)

    @property
    def device_group(self):
        return self._group


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", torch.cuda.current_device())

    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    import sglang.srt.layers.cp.kda_kcp as kcp
    import sglang.srt.runtime_context as rc

    class _P:
        attn_cp_size = world
        attn_cp_rank = rank
        attn_cp_group = _DistGroup(dist.group.WORLD)

    rc.get_parallel = lambda: _P  # type: ignore
    kcp.get_parallel = lambda: _P  # type: ignore

    L = 128
    T_align = 96  # mid-slot for many P
    H, D, halo = 4, 32, 4
    scale = D**-0.5
    torch.manual_seed(0)
    # Broadcast chrono tensors from rank0 so every rank sees the same sequence.
    if rank == 0:
        q_c = torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16) * 0.02
        k_c = torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16) * 0.02
        v_c = torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16) * 0.02
        g_c = torch.randn(1, L, H, D, device=device, dtype=torch.float32) * 0.05
        b_c = torch.rand(1, L, H, device=device, dtype=torch.float32)
        mixed_c = torch.randn(L, 3 * H * D, device=device, dtype=torch.bfloat16)
        s_base = torch.randn(H, D, D, device=device, dtype=torch.float32) * 0.01
    else:
        q_c = torch.empty(1, L, H, D, device=device, dtype=torch.bfloat16)
        k_c = torch.empty_like(q_c)
        v_c = torch.empty_like(q_c)
        g_c = torch.empty(1, L, H, D, device=device, dtype=torch.float32)
        b_c = torch.empty(1, L, H, device=device, dtype=torch.float32)
        mixed_c = torch.empty(L, 3 * H * D, device=device, dtype=torch.bfloat16)
        s_base = torch.empty(H, D, D, device=device, dtype=torch.float32)
    for t in (q_c, k_c, v_c, g_c, b_c, mixed_c, s_base):
        dist.broadcast(t, src=0)

    batch = SimpleNamespace(
        forward_mode=_Mode(),
        extend_prefix_lens=torch.ones(1, device=device, dtype=torch.int32),
        extend_seq_lens=torch.tensor([L], device=device, dtype=torch.int32),
        extend_seq_lens_cpu=[L],
        attn_cp_metadata=_zigzag_meta(L, world, rank, device),
        sglang_kda_kcp_local=False,
    )
    layout = build_hybrid_pcp_layout(batch, device=device)
    plan = build_kcp_plan(layout, halo_size=halo)

    # Pack local early|late activation rows.
    from sglang.srt.layers.cp.kda_kcp import zigzag_slot_lengths_for_request

    slots = zigzag_slot_lengths_for_request(L, world)
    early_len = slots[rank]
    late_slot = 2 * world - 1 - rank
    late_len = slots[late_slot]
    early_start = sum(slots[:rank])
    late_start = sum(slots[:late_slot])

    def pack(x):
        return torch.cat(
            [
                x[:, early_start : early_start + early_len],
                x[:, late_start : late_start + late_len],
            ],
            dim=1,
        )

    q, k, v, g, beta = pack(q_c), pack(k_c), pack(v_c), pack(g_c), pack(b_c)
    mixed = torch.cat(
        [
            mixed_c[early_start : early_start + early_len],
            mixed_c[late_start : late_start + late_len],
        ],
        dim=0,
    )

    # Chrono slot summaries: each rank fills owned slots then all-reduce sum.
    n_slots = 2 * world
    s_slots = torch.zeros(n_slots, 1, H, D, D, device=device, dtype=torch.float32)
    m_slots = torch.zeros_like(s_slots)
    pos = 0
    for slot, length in enumerate(slots):
        if length <= 0:
            continue
        owner = slot if slot < world else (2 * world - 1 - slot)
        if owner == rank and length > 0:
            s_ext, m = reference_affine_summary(
                q_c[:, pos : pos + length],
                k_c[:, pos : pos + length],
                v_c[:, pos : pos + length],
                g_c[:, pos : pos + length],
                b_c[:, pos : pos + length],
                scale=scale,
            )
            s_slots[slot, 0] = s_ext
            m_slots[slot, 0] = m
        pos += length
    dist.all_reduce(s_slots)
    dist.all_reduce(m_slots)

    s_base_m = _flash_state_to_merge(s_base).unsqueeze(0)
    mid = compute_kcp_track_mid_states(
        plan,
        s_slots,
        m_slots,
        s_base_m,
        [T_align],
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
    )

    conv_states = torch.zeros(
        2, mixed.shape[-1], halo, device=device, dtype=torch.bfloat16
    )
    # Distinct prefix halo — must not be multiplied by world size.
    conv_states[0, :, -2:] = torch.arange(1, 3, device=device).float().view(1, 2)
    slots_idx = torch.tensor([0], device=device, dtype=torch.int32)
    win = gather_kcp_raw_conv_windows(
        plan,
        mixed,
        [T_align],
        conv_states=conv_states,
        cache_indices=slots_idx,
    )

    # Gather all ranks' tensors and assert bitwise equality.
    mids = [torch.empty_like(mid) for _ in range(world)]
    wins = [torch.empty_like(win) for _ in range(world)]
    dist.all_gather(mids, mid)
    dist.all_gather(wins, win)
    ok = True
    for i in range(1, world):
        if not torch.equal(mids[0], mids[i]):
            ok = False
            if rank == 0:
                print(f"FAIL mid rank0 vs {i} maxabs={(mids[0] - mids[i]).abs().max()}")
        if not torch.equal(wins[0], wins[i]):
            ok = False
            if rank == 0:
                print(
                    f"FAIL win rank0 vs {i} maxabs={(wins[0] - wins[i]).float().abs().max()}"
                )
    if rank == 0:
        print(f"CP={world} L={L} T={T_align} replica_ok={ok}")
    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
