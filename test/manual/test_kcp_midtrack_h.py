#!/usr/bin/env python3
"""Layer-1 correctness: KCP mid-h + raw conv windows vs chrono gold.

Single-GPU (CP=1 identity group). Mid-h is BF16-summary lineage vs fp32
recurrent gold — assert against a re-chunking baseline, not bitwise.

Run (CUDA + flash_kda / FLA):
  PYTHONPATH=python python3 -m pytest \\
    test/registered/cp/test_kcp_midtrack_h.py -q
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Tuple

import pytest
import torch

from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardMode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for KCP mid-h tests"
)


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

    def fake():
        return parallel

    rc.get_parallel = fake  # type: ignore[assignment]
    kcp.get_parallel = fake  # type: ignore[assignment]
    return orig_rc, orig_kcp


def _restore_parallel(orig_rc, orig_kcp):
    import sglang.srt.layers.cp.kda_kcp as kcp
    import sglang.srt.runtime_context as rc

    rc.get_parallel = orig_rc  # type: ignore[assignment]
    kcp.get_parallel = orig_kcp  # type: ignore[assignment]


class _Mode:
    def __init__(self, base, cp: bool):
        self._base = base
        self._cp = cp

    def is_target_verify(self):
        return False

    def is_draft_extend_v2(self):
        return False

    def is_context_parallel_extend(self):
        return self._cp

    def __getattr__(self, name):
        return getattr(self._base, name)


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


def _make_batch(T: int, device: torch.device, *, prefix: int = 0):
    mode = (
        ForwardMode.CONTEXT_PARALLEL_EXTEND
        if hasattr(ForwardMode, "CONTEXT_PARALLEL_EXTEND")
        else ForwardMode.EXTEND
    )
    return SimpleNamespace(
        forward_mode=_Mode(mode, True),
        extend_prefix_lens=torch.tensor([prefix], device=device, dtype=torch.int32),
        extend_seq_lens=torch.tensor([T], device=device, dtype=torch.int32),
        extend_seq_lens_cpu=[T],
        attn_cp_metadata=_zigzag_meta_cp1(T, device),
        sglang_kda_kcp_local=False,
    )


def _chrono_to_local(x: torch.Tensor, early: int) -> torch.Tensor:
    """``[1,T,...]`` chrono → early|late local pack."""
    return torch.cat([x[:, :early], x[:, early:]], dim=1)


def _rand_inputs(
    T: int, H: int, D: int, device: torch.device, seed: int = 0
) -> Tuple[torch.Tensor, ...]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=g) * 0.02
    k = torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=g) * 0.02
    v = torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=g) * 0.02
    gate = (
        torch.randn(1, T, H, D, device=device, dtype=torch.float32, generator=g) * 0.05
    )
    beta = torch.rand(1, T, H, device=device, dtype=torch.float32, generator=g)
    return q, k, v, gate, beta


def _fp32_scan_state(
    q, k, v, g, beta, *, scale: float, end: int, s_base_flash: Optional[torch.Tensor]
):
    """Gold: fp32 fused_recurrent over chrono ``[0, end)``."""
    from sglang.kernels.ops.attention.fla.kda import fused_recurrent_kda

    if end <= 0:
        if s_base_flash is None:
            H, D = k.shape[2], k.shape[3]
            return torch.zeros(H, D, D, device=k.device, dtype=torch.float32)
        return s_base_flash.float()

    init = s_base_flash
    if init is None:
        init = torch.zeros(
            1, k.shape[2], k.shape[3], k.shape[3], device=k.device, dtype=torch.float32
        )
    else:
        init = init.float().unsqueeze(0).contiguous()

    _, final = fused_recurrent_kda(
        q=q[:, :end].float(),
        k=k[:, :end].float(),
        v=v[:, :end].float(),
        g=g[:, :end].float(),
        beta=beta[:, :end].float(),
        scale=scale,
        initial_state=init,
        inplace_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
    )
    return final[0].float()


def _slot_summaries_chrono(plan, q_c, k_c, v_c, g_c, beta_c, *, scale: float):
    from sglang.srt.layers.cp.kda_kcp import reference_affine_summary

    layout = plan.layout
    n_req = layout.num_prefill_reqs
    num_slots = layout.num_slots
    H, D = k_c.shape[2], k_c.shape[3]
    s_slots = torch.zeros(
        num_slots, n_req, H, D, D, device=k_c.device, dtype=torch.float32
    )
    m_slots = torch.zeros(
        num_slots, n_req, H, D, D, device=k_c.device, dtype=torch.float32
    )
    for n in range(n_req):
        pos = 0
        for slot in range(num_slots):
            length = int(layout.slot_lens[n, slot].item())
            if length <= 0:
                continue
            qs = q_c[:, pos : pos + length]
            ks = k_c[:, pos : pos + length]
            vs = v_c[:, pos : pos + length]
            gs = g_c[:, pos : pos + length]
            bs = beta_c[:, pos : pos + length]
            s_ext, m = reference_affine_summary(qs, ks, vs, gs, bs, scale=scale)
            s_slots[slot, n] = s_ext
            m_slots[slot, n] = m
            pos += length
    return s_slots, m_slots


def _rechunk_mid_baseline(
    plan, q_c, k_c, v_c, g_c, beta_c, *, scale: float, T: int, s_base_merge
):
    """Same affine fold as mid-h but always re-summarize [0,T) as one chunk.

    Anchors tolerance: mid-h (slot fold + optional partial) should match this
    re-chunking baseline closer than raw fp32 scan noise.
    """
    from sglang.srt.layers.cp.kda_kcp import (
        _apply_transition,
        reference_affine_summary,
    )

    if T <= 0:
        if s_base_merge is None:
            H, D = k_c.shape[2], k_c.shape[3]
            return torch.zeros(H, D, D, device=k_c.device, dtype=torch.float32)
        return s_base_merge[0]

    s_ext, m = reference_affine_summary(
        q_c[:, :T], k_c[:, :T], v_c[:, :T], g_c[:, :T], beta_c[:, :T], scale=scale
    )
    if s_base_merge is None:
        return s_ext
    return s_ext + _apply_transition(m, s_base_merge[0])


@pytest.fixture
def cuda_device():
    return torch.device("cuda")


@pytest.mark.parametrize(
    "L,T,prefix,seed",
    [
        # T at late-slot boundary for CP1: early=L-L//2, late=L//2
        (64, 64, 0, 1),  # full length = both slots complete
        (64, 32, 0, 2),  # early-only end when early=32 (L=64 → early=32)
        (64, 40, 0, 3),  # mid late-slot (early=32, offset=8 into late)
        (64, 0, 0, 4),  # snapshot = zero / prefix
        (64, 40, 1, 5),  # with nonzero s_base
        (96, 48, 0, 6),  # early boundary (early=48 for L=96)
        (96, 60, 0, 7),  # mid late
    ],
)
def test_mid_h_vs_rechunk_and_fp32(cuda_device, L, T, prefix, seed):
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.layers.cp.kda_kcp import (
        _flash_state_to_merge,
        _merge_state_to_flash,
        build_hybrid_pcp_layout,
        build_kcp_plan,
        compute_kcp_track_mid_states,
        locate_track_boundaries,
        merge_affine_segment_states_batched,
    )

    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    device = cuda_device
    H, D = 4, 32  # small; reference identity trick needs V==K
    scale = D**-0.5
    orig = _install_parallel(1, 0)
    try:
        batch = _make_batch(L, device, prefix=prefix)
        layout = build_hybrid_pcp_layout(batch, device=device)
        plan = build_kcp_plan(layout, halo_size=4)

        q_c, k_c, v_c, g_c, beta_c = _rand_inputs(L, H, D, device, seed=seed)
        early = L - L // 2
        q = _chrono_to_local(q_c, early)
        k = _chrono_to_local(k_c, early)
        v = _chrono_to_local(v_c, early)
        g = _chrono_to_local(g_c, early)
        beta = _chrono_to_local(beta_c, early)

        s_base_merge = None
        s_base_flash = None
        if prefix:
            s_base_flash = (
                torch.randn(H, D, D, device=device, dtype=torch.float32) * 0.01
            )
            s_base_merge = _flash_state_to_merge(s_base_flash)

        s_slots, m_slots = _slot_summaries_chrono(
            plan, q_c, k_c, v_c, g_c, beta_c, scale=scale
        )
        num_slots = plan.layout.num_slots
        slot_lens_host = [[int(x) for x in plan.layout.slot_lens[0].tolist()]]
        dump_slots, offsets = locate_track_boundaries(slot_lens_host, [T], num_slots)
        s_in_all, s_final = merge_affine_segment_states_batched(
            s_slots,
            m_slots,
            plan.slot_present,
            s_base=(s_base_merge.unsqueeze(0) if s_base_merge is not None else None),
        )
        ds = dump_slots[0]
        if ds < 0:
            start = torch.zeros(1, H, D, D, device=device, dtype=torch.float32)
        elif ds >= num_slots:
            start = s_final
        else:
            start = s_in_all[ds]
        mid = compute_kcp_track_mid_states(
            plan,
            start,
            s_base_merge.unsqueeze(0) if s_base_merge is not None else None,
            [T],
            dump_slots,
            offsets,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
        )[0]

        rechunk = _rechunk_mid_baseline(
            plan,
            q_c,
            k_c,
            v_c,
            g_c,
            beta_c,
            scale=scale,
            T=T,
            s_base_merge=(
                s_base_merge.unsqueeze(0) if s_base_merge is not None else None
            ),
        )
        # Mid-h and single-chunk re-summary share the affine summary lineage.
        torch.testing.assert_close(mid, rechunk, rtol=2e-2, atol=2e-2)

        gold_flash = _fp32_scan_state(
            q_c, k_c, v_c, g_c, beta_c, scale=scale, end=T, s_base_flash=s_base_flash
        )
        mid_flash = _merge_state_to_flash(mid)
        # Looser vs pure fp32 scan (different numerics path).
        err = (mid_flash - gold_flash).abs().max().item()
        assert err < 5e-2, f"fp32-scan max abs err {err} too large (L={L} T={T})"
    finally:
        _restore_parallel(*orig)


@pytest.mark.parametrize("end,halo,prefix_cols", [(16, 4, 0), (8, 4, 0), (3, 4, 2)])
def test_gather_raw_conv_windows(cuda_device, end, halo, prefix_cols):
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.layers.cp.kda_kcp import (
        build_hybrid_pcp_layout,
        build_kcp_plan,
        gather_kcp_raw_conv_windows,
    )

    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    device = cuda_device
    L = 32
    C = 24
    orig = _install_parallel(1, 0)
    try:
        batch = _make_batch(L, device)
        layout = build_hybrid_pcp_layout(batch, device=device)
        plan = build_kcp_plan(layout, halo_size=halo)

        # Chrono mixed then pack early|late for local rows.
        mixed_c = torch.randn(L, C, device=device, dtype=torch.bfloat16)
        early = L - L // 2
        mixed = torch.cat([mixed_c[:early], mixed_c[early:]], dim=0)

        # Prefill conv cache [slots, C, halo] with known prefix halo.
        slots = torch.tensor([0], device=device, dtype=torch.int32)
        conv_states = torch.zeros(2, C, halo, device=device, dtype=torch.bfloat16)
        if prefix_cols:
            # Fill last prefix_cols of the window with distinctive values.
            for i in range(prefix_cols):
                conv_states[0, :, halo - prefix_cols + i] = float(10 + i)

        got = gather_kcp_raw_conv_windows(
            plan,
            mixed,
            [end],
            conv_states=conv_states if prefix_cols else None,
            cache_indices=slots if prefix_cols else None,
        )[0]

        # Gold: chrono window; positions <0 from conv cache.
        gold = torch.zeros(halo, C, device=device, dtype=torch.bfloat16)
        for col, position in enumerate(range(end - halo, end)):
            if position < 0:
                if prefix_cols:
                    gold[col] = conv_states[0, :, position + halo]
            else:
                gold[col] = mixed_c[position]

        torch.testing.assert_close(got, gold, rtol=0, atol=0)
    finally:
        _restore_parallel(*orig)


@pytest.mark.parametrize("T,offset", [(512, 200), (4096, 2047)])
def test_flash_partial_summary_vs_reference(cuda_device, T, offset):
    """Flash slice re-prepare + summary vs fused-recurrent reference.

    FlashKDA fuses gate/beta activation in-kernel (raw inputs + A_log/dt_bias/
    lower_bound); the fused-recurrent reference expects pre-activated g and
    post-sigmoid beta, so activate in torch before calling it.
    """
    from sglang.srt.layers.cp.kda_kcp import (
        _flash_partial_summary,
        flash_kda_kcp_available,
        reference_affine_summary,
    )

    if not flash_kda_kcp_available():
        pytest.skip("flash_kda kcp ops not available")

    device = cuda_device
    H, D = 16, 128  # FlashKDA requires head_dim=128
    lower_bound = -5.0
    scale = D**-0.5
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    q = (
        torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    k = (
        torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    v = (
        torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    g_raw = (
        torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.05
    )
    beta_raw = torch.rand(1, T, H, device=device, dtype=torch.bfloat16, generator=gen)
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(H * D, device=device, dtype=torch.float32) * 0.1

    qs, ks, vs = (
        q[:, :offset].contiguous(),
        k[:, :offset].contiguous(),
        v[:, :offset].contiguous(),
    )
    gs_raw, bs_raw = g_raw[:, :offset], beta_raw[:, :offset]

    # Reference with pre-activated inputs (safe gate), fp32.
    g_act = lower_bound * torch.sigmoid(
        torch.exp(A_log).view(1, 1, H, 1) * (gs_raw.float() + dt_bias.view(1, 1, H, D))
    )
    b_act = torch.sigmoid(bs_raw.float())
    s_ref, m_ref = reference_affine_summary(
        qs.float(), ks.float(), vs.float(), g_act, b_act, scale=scale
    )

    s_fl, m_fl = _flash_partial_summary(
        qs,
        ks,
        vs,
        gs_raw,
        bs_raw,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        scale=scale,
    )
    torch.testing.assert_close(s_fl, s_ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(m_fl, m_ref, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("L,T", [(4096, 3900), (2048, 2047)])
def test_flash_mid_h_via_appended_segment(cuda_device, L, T):
    """拼法 B end-to-end: partial 段搭主 prepare/summary/AG 的 flash 路径。

    CP=1 identity AG。mid-h 来自 merge dump + AG 回来的 partial 摘要（不再走
    函数内 reference/all-reduce），对 fp32 激活后扫描真值。
    """
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.layers.cp.kda_kcp import (
        build_hybrid_pcp_layout,
        build_kcp_plan,
        flash_kda_kcp_available,
        run_zigzag_kcp_flash,
    )

    if not flash_kda_kcp_available():
        pytest.skip("flash_kda kcp ops not available")

    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    device = cuda_device
    H, D = 16, 128
    lower_bound = -5.0
    scale = D**-0.5
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    q_c = (
        torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    k_c = (
        torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    v_c = (
        torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    g_raw = (
        torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.05
    )
    beta_raw = torch.rand(1, L, H, device=device, dtype=torch.bfloat16, generator=gen)
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(H * D, device=device, dtype=torch.float32) * 0.1

    orig = _install_parallel(1, 0)
    try:
        batch = _make_batch(L, device)
        layout = build_hybrid_pcp_layout(batch, device=device)
        plan = build_kcp_plan(layout, halo_size=4)

        early = L - L // 2
        q = _chrono_to_local(q_c, early)
        k = _chrono_to_local(k_c, early)
        v = _chrono_to_local(v_c, early)
        g = _chrono_to_local(g_raw, early)
        beta = _chrono_to_local(beta_raw, early)

        _core, _final, mid = run_zigzag_kcp_flash(
            q,
            k,
            v,
            g,
            beta,
            plan,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            s_base_flash=None,
            track_aligned_lens=[T],
        )

        # Gold: fp32 fused_recurrent over chrono [0, T), safe-gate activated.
        g_act = lower_bound * torch.sigmoid(
            torch.exp(A_log).view(1, 1, H, 1)
            * (g_raw.float() + dt_bias.view(1, 1, H, D))
        )
        b_act = torch.sigmoid(beta_raw.float())
        gold = _fp32_scan_state(
            q_c, k_c, v_c, g_act, b_act, scale=scale, end=T, s_base_flash=None
        )
        err = (mid[0].float() - gold).abs().max().item()
        assert err < 5e-2, f"flash mid-h max abs err {err} (L={L} T={T})"

        # Regression (拼法 B): with a partial appended to the workspace, the
        # main scan must still walk the extended cu — assert the core output
        # too, not just mid-h (this used to silently produce garbage).
        from sglang.kernels.ops.attention.fla.kda import fused_recurrent_kda

        gold_out, _ = fused_recurrent_kda(
            q=q_c.float(),
            k=k_c.float(),
            v=v_c.float(),
            g=g_act,
            beta=b_act,
            scale=scale,
            initial_state=torch.zeros(1, H, D, D, device=device, dtype=torch.float32),
            inplace_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        scale_ref = gold_out[0].float().abs().max()
        core_err = (
            (_core[0].float() - gold_out[0].float()).abs().max() / scale_ref
        ).item()
        assert core_err < 2e-2, (
            f"flash core with appended partial rel err {core_err} (L={L} T={T})"
        )
    finally:
        _restore_parallel(*orig)


def test_mid_h_batch_mixed_track_rows(cuda_device):
    """bs>1 mixed: 部分请求 track（深 partial / 边界），部分未 track（垃圾 aligned_len）。

    验证：被 track 的行 mid 对 gold；垃圾行不崩、不触发错误 partial、不污染
    其他行；all-reduce 的 any_partial 判定基于全局 layout（各 rank 一致）。
    """
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.layers.cp.kda_kcp import (
        build_hybrid_pcp_layout,
        build_kcp_plan,
        flash_kda_kcp_available,
        run_zigzag_kcp_flash,
        zigzag_slot_lengths_for_request,
    )
    from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata

    if not flash_kda_kcp_available():
        pytest.skip("flash_kda kcp ops not available")

    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    device = cuda_device
    H, D = 16, 128
    lower_bound = -5.0
    scale = D**-0.5
    lens = [2048, 1024, 512]
    # r0: 深 partial（T=2000 落在 late slot 内）；r1: 未 track（垃圾 -5）；
    # r2: 边界（CP=1 时 early=late=256，T=256 恰在两 slot 边界）
    T_track = [2000, -5, 256]
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    qs_c, ks_c, vs_c, gs_c, bs_c = [], [], [], [], []
    for L in lens:
        qs_c.append(
            torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
            * 0.02
        )
        ks_c.append(
            torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
            * 0.02
        )
        vs_c.append(
            torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
            * 0.02
        )
        gs_c.append(
            torch.randn(1, L, H, D, device=device, dtype=torch.bfloat16, generator=gen)
            * 0.05
        )
        bs_c.append(
            torch.rand(1, L, H, device=device, dtype=torch.bfloat16, generator=gen)
        )
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(H * D, device=device, dtype=torch.float32) * 0.1

    cp_size = 1
    early = [zigzag_slot_lengths_for_request(L, cp_size)[0] for L in lens]
    late = [zigzag_slot_lengths_for_request(L, cp_size)[1] for L in lens]
    orig = _install_parallel(1, 0)
    try:
        batch = SimpleNamespace(
            forward_mode=_Mode(ForwardMode.EXTEND, True),
            extend_prefix_lens=torch.zeros(3, device=device, dtype=torch.int32),
            extend_seq_lens=torch.tensor(lens, device=device, dtype=torch.int32),
            extend_seq_lens_cpu=lens,
            attn_cp_metadata=ZigzagContextParallelMetadata(
                per_rank_actual_token=[sum(early) + sum(late)],
                per_rank_logical_token=[sum(lens)],
                actual_seq_q_prev_list=early,
                actual_seq_q_next_list=late,
                actual_seq_q_prev_tensor=torch.tensor(
                    early, device=device, dtype=torch.int32
                ),
                actual_seq_q_next_tensor=torch.tensor(
                    late, device=device, dtype=torch.int32
                ),
                total_q_prev_tokens=sum(early),
                total_q_next_tokens=sum(late),
            ),
            sglang_kda_kcp_local=False,
        )
        layout = build_hybrid_pcp_layout(batch, device=device)
        plan = build_kcp_plan(layout, halo_size=4)

        # CP=1 本地打包：early-all then late-all
        def pack(x_list):
            rows = []
            for n, L in enumerate(lens):
                rows.append(x_list[n][:, : early[n]])
            for n, L in enumerate(lens):
                rows.append(x_list[n][:, early[n] : early[n] + late[n]])
            return torch.cat(rows, dim=1)

        _core, _final, mid = run_zigzag_kcp_flash(
            pack(qs_c),
            pack(ks_c),
            pack(vs_c),
            pack(gs_c),
            pack(bs_c),
            plan,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            s_base_flash=None,
            track_aligned_lens=T_track,
        )

        # gold：只校验被 track 的行（r0 深 partial、r2 边界）
        for n in (0, 2):
            g_act = lower_bound * torch.sigmoid(
                torch.exp(A_log).view(1, 1, H, 1)
                * (gs_c[n].float() + dt_bias.view(1, 1, H, D))
            )
            b_act = torch.sigmoid(bs_c[n].float())
            gold = _fp32_scan_state(
                qs_c[n],
                ks_c[n],
                vs_c[n],
                g_act,
                b_act,
                scale=scale,
                end=T_track[n],
                s_base_flash=None,
            )
            err = (mid[n].float() - gold).abs().max().item()
            assert err < 5e-2, f"req{n} mixed-track mid err {err}"
        # r1（垃圾 -5）未崩即达标：dump_slot=-1 → base（全零）
        assert torch.isfinite(mid[1].float()).all()
    finally:
        _restore_parallel(*orig)


@pytest.mark.parametrize("sbase_kind", ["gold", "saved_mid"])
def test_flash_resume_sbase(cuda_device, sbase_kind):
    """Resume (radix hit): KCP prefill seeded with s_base vs continuous gold.

    Covers the resume read path end to end at CP=1: merge fold seeded from
    cache + scan initial layout. ``gold`` seeds with the fp32 boundary state;
    ``saved_mid`` runs the full save->restore cycle (tracked first extend
    saves mid-h, resume consumes it).
    """
    from sglang.kernels.ops.attention.fla.kda import fused_recurrent_kda
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.layers.cp.kda_kcp import (
        build_hybrid_pcp_layout,
        build_kcp_plan,
        flash_kda_kcp_available,
        run_zigzag_kcp_flash,
    )

    if not flash_kda_kcp_available():
        pytest.skip("flash_kda kcp ops not available")
    try:
        init_cp_strategy("zigzag")
    except Exception:
        pass

    device = cuda_device
    H, D = 16, 128
    lower_bound = -5.0
    scale = D**-0.5
    L1, T, L2 = 300, 256, 64
    total = T + L2
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    q = (
        torch.randn(1, total, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    k = (
        torch.randn(1, total, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    v = (
        torch.randn(1, total, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    g_raw = (
        torch.randn(1, total, H, D, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.05
    )
    beta_raw = torch.rand(
        1, total, H, device=device, dtype=torch.bfloat16, generator=gen
    )
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(H * D, device=device, dtype=torch.float32) * 0.1

    g_act = lower_bound * torch.sigmoid(
        torch.exp(A_log).view(1, 1, H, 1) * (g_raw.float() + dt_bias.view(1, 1, H, D))
    )
    b_act = torch.sigmoid(beta_raw.float())

    def gold_scan(qq, kk, vv, gg, bb, init=None):
        if init is None:
            init = torch.zeros(1, H, D, D, device=device, dtype=torch.float32)
        else:
            init = init.float().unsqueeze(0).contiguous()
        out, final = fused_recurrent_kda(
            q=qq.float(),
            k=kk.float(),
            v=vv.float(),
            g=gg.float(),
            beta=bb.float(),
            scale=scale,
            initial_state=init,
            inplace_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        return out.float(), final[0].float()

    gold_out, gold_state_end = gold_scan(q, k, v, g_act, b_act)
    _, gold_state_T = gold_scan(
        q[:, :T], k[:, :T], v[:, :T], g_act[:, :T], b_act[:, :T]
    )

    orig = _install_parallel(1, 0)
    try:
        if sbase_kind == "gold":
            s_base = gold_state_T
        else:
            batch1 = _make_batch(L1, device, prefix=0)
            plan1 = build_kcp_plan(
                build_hybrid_pcp_layout(batch1, device=device), halo_size=4
            )
            _, _, mid = run_zigzag_kcp_flash(
                q[:, :L1],
                k[:, :L1],
                v[:, :L1],
                g_raw[:, :L1],
                beta_raw[:, :L1],
                plan1,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                lower_bound=lower_bound,
                s_base_flash=None,
                track_aligned_lens=[T],
            )
            s_base = mid[0].detach().clone()
            save_err = (s_base.float() - gold_state_T).abs().max().item()
            assert save_err < 5e-2, f"saved mid-h err {save_err}"

        batch2 = _make_batch(L2, device, prefix=T)
        plan2 = build_kcp_plan(
            build_hybrid_pcp_layout(batch2, device=device), halo_size=4
        )
        core, final, _ = run_zigzag_kcp_flash(
            q[:, T:],
            k[:, T:],
            v[:, T:],
            g_raw[:, T:],
            beta_raw[:, T:],
            plan2,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            s_base_flash=s_base.float().unsqueeze(0).contiguous(),
            track_aligned_lens=None,
        )
        out_ref = gold_out[0, T:].float().abs().max()
        e_out = (
            (core[0].float() - gold_out[0, T:].float()).abs().max() / out_ref
        ).item()
        fin_ref = gold_state_end.abs().max()
        e_fin = ((final[0].float() - gold_state_end).abs().max() / fin_ref).item()
        assert e_out < 5e-2, f"resume out rel err {e_out} ({sbase_kind})"
        assert e_fin < 5e-2, f"resume final rel err {e_fin} ({sbase_kind})"
    finally:
        _restore_parallel(*orig)
