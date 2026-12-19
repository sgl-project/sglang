#!/usr/bin/env python3
"""L3.3: quantify KCP track mid-h tax and s_base Python-fold merge fallback.

Compares (FlashKCP path, CP=1 identity group):
  A. full zigzag KCP, no track, s_base=None          (Triton merge)
  B. full zigzag KCP, no track, s_base nonzero       (Python fold merge)
  C. full zigzag KCP, mid-h track on, s_base=None
  D. merge_packed_flash_summaries only: zero vs s_base

Usage:
  PYTHONPATH=python:/path/to/flash_kda_prefix \\
    python3 bench_kcp_track_sbase_tax.py --lens 256,1024,4096 --heads 16
"""

from __future__ import annotations

import argparse
import statistics
from types import SimpleNamespace
from typing import List, Sequence

import torch

from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata
from sglang.srt.mem_cache.memory_pool import MambaPool


class _IdentityGroup:
    def all_gather_into_tensor(self, output, input_tensor):
        output.copy_(input_tensor)

    def all_reduce(self, tensor):
        return tensor

    @property
    def device_group(self):
        return None


class _Parallel:
    def __init__(self, cp_size: int = 1, cp_rank: int = 0):
        self.attn_cp_size = cp_size
        self.attn_cp_rank = cp_rank
        self.attn_cp_group = _IdentityGroup()


def _install_parallel(cp_size: int = 1, cp_rank: int = 0):
    import sglang.srt.layers.cp.kda_kcp as kcp
    import sglang.srt.runtime_context as rc

    parallel = _Parallel(cp_size=cp_size, cp_rank=cp_rank)
    orig_rc, orig_kcp = rc.get_parallel, kcp.get_parallel
    rc.get_parallel = lambda: parallel  # type: ignore
    kcp.get_parallel = lambda: parallel  # type: ignore
    return orig_rc, orig_kcp


def _restore_parallel(orig_rc, orig_kcp):
    import sglang.srt.layers.cp.kda_kcp as kcp
    import sglang.srt.runtime_context as rc

    rc.get_parallel = orig_rc  # type: ignore
    kcp.get_parallel = orig_kcp  # type: ignore


class _Mode:
    def __init__(self, cp: bool):
        self._cp = cp

    def is_target_verify(self):
        return False

    def is_draft_extend_v2(self):
        return False

    def is_context_parallel_extend(self):
        return self._cp


def _zigzag_meta_cp1(T: int, device: torch.device) -> ZigzagContextParallelMetadata:
    early = T - T // 2
    late = T // 2
    return ZigzagContextParallelMetadata(
        per_rank_actual_token=[T],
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


def _make_layer(heads: int, head_dim: int, device: torch.device):
    dim = 3 * heads * head_dim
    return SimpleNamespace(
        layer_id=0,
        num_q_heads=heads,
        num_k_heads=heads,
        num_v_heads=heads,
        head_q_dim=head_dim,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        q_dim=heads * head_dim,
        k_dim=heads * head_dim,
        v_dim=heads * head_dim,
        conv_weights=torch.randn(dim, 4, device=device, dtype=torch.bfloat16) * 0.02,
        bias=torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.02,
        A_log=torch.randn(heads, device=device, dtype=torch.float32) * 0.1,
        dt_bias=torch.randn(heads * head_dim, device=device, dtype=torch.float32) * 0.1,
        lower_bound=-5.0,
    )


def _make_backend(layer, slots: torch.Tensor, T: int, *, track: bool, aligned_len: int):
    num_slots = int(slots.max().item()) + 2
    heads = layer.num_v_heads
    head_dim = layer.head_v_dim
    dim = layer.q_dim + layer.k_dim + layer.v_dim
    state = MambaPool.State(
        conv=[
            torch.zeros(1, num_slots, 3, dim, device=slots.device, dtype=torch.bfloat16)
        ],
        temporal=torch.zeros(
            1,
            num_slots,
            heads,
            head_dim,
            head_dim,
            device=slots.device,
            dtype=torch.float32,
        ),
    )
    # Unaligned track metadata: one row requesting mid-h at aligned_len.
    if track and aligned_len < T:
        track_ssm_h_src = torch.tensor([0], device=slots.device, dtype=torch.int32)
        track_ssm_h_dst = torch.tensor([1], device=slots.device, dtype=torch.int32)
        track_ssm_h_batch_src = torch.tensor(
            [0], device=slots.device, dtype=torch.int32
        )
        has_track = True
        track_final_src = torch.tensor([], device=slots.device, dtype=torch.int32)
        track_final_dst = torch.tensor([], device=slots.device, dtype=torch.int32)
    elif track:
        # Aligned end: final copy only.
        track_ssm_h_src = torch.tensor([], device=slots.device, dtype=torch.int32)
        track_ssm_h_dst = torch.tensor([], device=slots.device, dtype=torch.int32)
        track_ssm_h_batch_src = None
        has_track = True
        track_final_src = torch.tensor([0], device=slots.device, dtype=torch.int32)
        track_final_dst = torch.tensor([1], device=slots.device, dtype=torch.int32)
    else:
        track_ssm_h_src = None
        track_ssm_h_dst = None
        track_ssm_h_batch_src = None
        has_track = False
        track_final_src = None
        track_final_dst = None

    backend = KDAAttnBackend.__new__(KDAAttnBackend)
    backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=state.at_layer_idx)
    backend.forward_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, T], device=slots.device, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, T], dtype=torch.int32),
        mamba_cache_indices=slots,
        logical_num_tokens=T,
        has_mamba_track_mask=has_track,
        track_chunk_idx=None,
        track_ssm_h_src=track_ssm_h_src,
        track_ssm_h_dst=track_ssm_h_dst,
        track_ssm_h_batch_src=track_ssm_h_batch_src,
        track_ssm_final_src=track_final_src,
        track_ssm_final_dst=track_final_dst,
        track_ssm_recompute_dst=None,
        conv_states_mask_indices=None,
        track_conv_indices=None,
    )
    backend.accept_lens_pool = None
    backend.kernel_dispatcher = KDAKernelDispatcher(
        LinearAttnKernelBackend.TRITON,
        LinearAttnKernelBackend.FLASHKDA,
        LinearAttnKernelBackend.TRITON,
    )

    # Patch _track_mamba_state_extend to no-op heavy pool logic; we only want
    # the KCP mid-h compute + gather_raw_conv cost inside _forward_extend_zigzag_kcp.
    backend._track_mamba_state_extend = lambda *a, **k: None  # type: ignore
    return backend, state


def _make_batch(T: int, device: torch.device, *, prefix: int = 0, aligned_len: int = 0):
    batch = SimpleNamespace(
        forward_mode=_Mode(True),
        extend_prefix_lens=torch.tensor([prefix], device=device, dtype=torch.int32),
        extend_seq_lens=torch.tensor([T], device=device, dtype=torch.int32),
        extend_seq_lens_cpu=[T],
        attn_cp_metadata=_zigzag_meta_cp1(T, device),
        sglang_kda_kcp_local=False,
    )

    def mamba_track_aligned_lens():
        return torch.tensor([aligned_len], device=device, dtype=torch.int32)

    batch.mamba_track_aligned_lens = mamba_track_aligned_lens  # type: ignore
    return batch


def _cuda_time_ms(fn, *, warmup: int, iters: int) -> List[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def _fmt(times: Sequence[float]) -> str:
    return (
        f"med={statistics.median(times):.3f}ms "
        f"mean={statistics.mean(times):.3f}ms "
        f"min={min(times):.3f}ms max={max(times):.3f}ms"
    )


def _bench_merge_only(
    T: int,
    *,
    heads: int,
    head_dim: int,
    warmup: int,
    iters: int,
):
    """Synthetic packed summaries → Triton merge vs Python s_base fold."""
    from sglang.srt.layers.cp.kda_kcp import merge_packed_flash_summaries

    device = torch.device("cuda")
    cp_size = 1
    n_slots = 2 * cp_size
    n_req = 1
    packed = (
        torch.randn(
            n_slots,
            n_req,
            heads,
            head_dim + head_dim,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.01
    )
    slot_present = torch.ones(n_req, n_slots, device=device, dtype=torch.bool)
    # CP=1 owns both chrono slots as local segments 0 and 1.
    segment_of_slot = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    s_base = (
        torch.randn(
            n_req, heads, head_dim, head_dim, device=device, dtype=torch.float32
        )
        * 0.01
    )

    def run_zero():
        return merge_packed_flash_summaries(
            packed,
            slot_present,
            segment_of_slot,
            cp_size=cp_size,
            s_base_flash=None,
            num_segments=2,
        )

    def run_sbase():
        return merge_packed_flash_summaries(
            packed,
            slot_present,
            segment_of_slot,
            cp_size=cp_size,
            s_base_flash=s_base,
            num_segments=2,
        )

    # touch once
    run_zero()
    run_sbase()
    t0 = _cuda_time_ms(run_zero, warmup=warmup, iters=iters)
    t1 = _cuda_time_ms(run_sbase, warmup=warmup, iters=iters)
    print(f"[merge-only T={T} H={heads} D={head_dim}]")
    print(f"  Triton  s_base=None   {_fmt(t0)}")
    print(f"  Python  s_base!=0     {_fmt(t1)}")
    print(
        f"  ratio python/triton={statistics.median(t1) / statistics.median(t0):.2f}x "
        f"delta={statistics.median(t1) - statistics.median(t0):+.3f}ms"
    )
    return {
        "merge_triton_ms": statistics.median(t0),
        "merge_python_ms": statistics.median(t1),
        "merge_ratio": statistics.median(t1) / statistics.median(t0),
    }


def _bench_full(
    T: int,
    *,
    heads: int,
    head_dim: int,
    warmup: int,
    iters: int,
):
    device = torch.device("cuda")
    torch.manual_seed(0)
    layer = _make_layer(heads, head_dim, device)
    slots = torch.tensor([0], device=device, dtype=torch.int32)
    dim = layer.q_dim + layer.k_dim + layer.v_dim
    mixed = torch.randn(T, dim, device=device, dtype=torch.bfloat16) * 0.02
    a = torch.randn(1, T, heads * head_dim, device=device, dtype=torch.bfloat16) * 0.02
    b = torch.rand(1, T, heads, device=device, dtype=torch.bfloat16)

    # Align track interval-ish: floor to 256 if T>256 else T//2 mid.
    aligned = (T // 256) * 256 if T >= 256 else max(T // 2, 1)
    if aligned == T:
        aligned = max(T - 1, 0)  # force unaligned mid-h path when possible

    init_cp_strategy(enable_prefill_cp=True, cp_size=1, cp_strategy="zigzag")

    def make_runner(*, track: bool, prefix: int):
        backend, state = _make_backend(
            layer, slots, T, track=track, aligned_len=aligned if track else 0
        )
        batch = _make_batch(
            T, device, prefix=prefix, aligned_len=aligned if track else 0
        )
        if prefix:
            # Seed live temporal so has_initial path reads nonzero s_base.
            state.temporal[0, 0].normal_(0, 0.01)

        def run():
            # Keep temporal seed for prefix hits; zero only when no prefix.
            if not prefix:
                state.temporal.zero_()
            state.conv[0].zero_()
            if prefix:
                state.temporal[0, 0].normal_(0, 0.01)
            return backend._forward_extend_zigzag_kcp(layer, batch, mixed, a, b)

        return run

    configs = [
        ("A kcp cold no-track", False, 0),
        ("B kcp hit  no-track (s_base)", False, 1),
        ("C kcp cold +mid-h track", True, 0),
        ("D kcp hit  +mid-h track", True, 1),
    ]
    print(f"[full-kcp T={T} aligned_for_track={aligned} H={heads} D={head_dim}]")
    meds = {}
    for name, track, prefix in configs:
        run = make_runner(track=track, prefix=prefix)
        run()  # smoke
        times = _cuda_time_ms(run, warmup=warmup, iters=iters)
        meds[name] = statistics.median(times)
        print(f"  {name:28s} {_fmt(times)}")

    a_ms, b_ms, c_ms, d_ms = (
        meds["A kcp cold no-track"],
        meds["B kcp hit  no-track (s_base)"],
        meds["C kcp cold +mid-h track"],
        meds["D kcp hit  +mid-h track"],
    )
    print(f"  s_base tax (B-A)     = {b_ms - a_ms:+.3f}ms  ({b_ms / a_ms:.2f}x)")
    print(f"  mid-h tax (C-A)      = {c_ms - a_ms:+.3f}ms  ({c_ms / a_ms:.2f}x)")
    print(f"  hit+track tax (D-A)  = {d_ms - a_ms:+.3f}ms  ({d_ms / a_ms:.2f}x)")
    return {
        "T": T,
        "A_cold_ms": a_ms,
        "B_hit_ms": b_ms,
        "C_track_ms": c_ms,
        "D_hit_track_ms": d_ms,
        "s_base_delta_ms": b_ms - a_ms,
        "midh_delta_ms": c_ms - a_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lens", type=str, default="256,1024,4096")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    assert torch.cuda.is_available()
    from sglang.srt.layers.cp.kda_kcp import flash_kda_kcp_available

    assert flash_kda_kcp_available(), "FlashKCP ops required — refuse Triton-path tax"
    print(f"flash_kda_kcp_available={flash_kda_kcp_available()}")

    lens = [int(x) for x in args.lens.split(",") if x.strip()]
    orig = _install_parallel(1, 0)
    rows = []
    try:
        # Merge-only microbench once (independent of T sequence content).
        _bench_merge_only(
            lens[0],
            heads=args.heads,
            head_dim=args.head_dim,
            warmup=args.warmup,
            iters=args.iters,
        )
        for T in lens:
            rows.append(
                _bench_full(
                    T,
                    heads=args.heads,
                    head_dim=args.head_dim,
                    warmup=args.warmup,
                    iters=args.iters,
                )
            )
    finally:
        _restore_parallel(*orig)
        init_cp_strategy(enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag")

    print("\n=== summary (median ms) ===")
    print(
        f"{'T':>8} {'A_cold':>10} {'B_hit':>10} {'C_track':>10} {'D_both':>10} "
        f"{'s_baseΔ':>10} {'midhΔ':>10}"
    )
    for r in rows:
        print(
            f"{r['T']:8d} {r['A_cold_ms']:10.3f} {r['B_hit_ms']:10.3f} "
            f"{r['C_track_ms']:10.3f} {r['D_hit_track_ms']:10.3f} "
            f"{r['s_base_delta_ms']:10.3f} {r['midh_delta_ms']:10.3f}"
        )


if __name__ == "__main__":
    main()
