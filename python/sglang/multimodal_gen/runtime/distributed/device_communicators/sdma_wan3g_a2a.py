# SPDX-License-Identifier: Apache-2.0
"""3-group zero-exposed-SDMA fused-MHA pipeline for Wan2.2 on AMD CDNA 4 (gfx950).

Separated from ``sdma_a2a.py`` so Wan2.2's across-heads QK-Norm split-post
3-group schedule stays modular and decoupled from generic transport code.
"""

from __future__ import annotations

import os

import torch

from sglang.kernels.ops.diffusion.rope.rocm_wan_sdma_pack_triton import (
    merge_wan3g_sdma_out_into,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
    SDMA_A2A,
    SdmaA2AState,
    _AttentionLayout,
    _PipelinePlan,
)


def _suspend_attention_fastpaths() -> list[tuple[object, str, bool]]:
    """Temporarily suspend tail-split and opt-in FP8 attention during first-sight checks."""
    saved: list[tuple[object, str, bool]] = []
    for mod_path, attrs in (
        (
            "sglang.multimodal_gen.runtime.layers.attention.backends.aiter",
            ("_SUSPEND_TAIL_SPLIT", "_SUSPEND_OPTIN_FP8_ATTN"),
        ),
        (
            "sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4",
            ("_SUSPEND_OPTIN_FP8_ATTN",),
        ),
    ):
        try:
            mod = __import__(mod_path, fromlist=["*"])
        except Exception:
            continue
        for attr in attrs:
            if hasattr(mod, attr):
                saved.append((mod, attr, bool(getattr(mod, attr))))
                setattr(mod, attr, True)
    return saved


def _restore_attention_fastpaths(saved: list[tuple[object, str, bool]]) -> None:
    for mod, attr, prev in saved:
        setattr(mod, attr, prev)


def resolve_wan3g_mha_plan(
    *,
    s_local: int,
    num_heads: int,
    head_dim: int,
    groups: int = -1,
    state: SdmaA2AState = SDMA_A2A,
) -> _PipelinePlan | None:
    """Return a cached 3-group ``_PipelinePlan`` for Wan2.2 on 256-CU gfx950 GPUs.

    Selects:
      - ``(1, 8, 1)`` on 8G (``world=4, hl=10``) under dense BF16 attention
      - ``(2, 6, 2)`` on 8G (``world=4, hl=10``) when ``SGLANG_ROCM_MHA_V4_FP8_MODE``
        is enabled (so ``attend(g0)`` with H=2 hides ``post(g1)`` with H=6)
      - ``(4, 12, 4)`` on 4G (``world=2, hl=20``)
    """
    q_attn = bool(os.getenv("SGLANG_ROCM_MHA_V4_FP8_MODE", "").strip())
    heads = (num_heads, num_heads, num_heads)
    cache_key = ("fused_mha_wan3g", s_local, heads, head_dim, groups, q_attn)
    if cache_key in state.plans:
        return state.plans[cache_key]

    plan: _PipelinePlan | None = None
    if (
        groups < 0
        and state.world >= 2
        and s_local > 0
        and head_dim == 128
        and num_heads % state.world == 0
        and state._device_cus() == 256
    ):
        hl = num_heads // state.world
        rows = state.world * s_local
        g3: tuple[int, int, int] | None = None
        if state.world == 4 and hl == 10 and rows >= 32768:
            g3 = (2, 6, 2) if q_attn else (1, 8, 1)
        elif state.world == 2 and hl == 20 and rows >= 32768:
            g3 = (4, 12, 4)
        if g3 is not None:
            plan = _PipelinePlan(
                batch=1,
                s_local=s_local,
                heads=heads,
                head_dim=head_dim,
                replicated=(0, 0, 0),
                replicated_first=True,
                world=state.world,
                groups=3,
                group_sizes=g3,
            )
    state.plans[cache_key] = plan
    return plan


def fused_mha_attention_3g_wan(
    *,
    s_local: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    groups: int,
    produce_qk,
    produce_v0,
    produce_v_rest,
    attend,
    project_first,
    project_last_add,
    sequential_attn=None,
    signature=None,
    state: SdmaA2AState = SDMA_A2A,
) -> torch.Tensor | None:
    """3-group zero-exposed-SDMA MHA pipeline for Wan2.2 across-heads QK-Norm.

    Timeline (G == 3 groups, e.g. ``(1, 8, 1)`` / ``(2, 6, 2)`` on 8G, ``(4, 12, 4)`` on 4G):
      1. ``produce_qk`` runs QK GEMM + fused across-heads QK-RMSNorm+RoPE+3g-pack;
         immediately posts ``(qs0, ks0)`` on SDMA.
      2. ``produce_v0`` runs V0 GEMM + pack while ``(qs0, ks0)`` flies; posts ``vs0``.
      3. ``produce_v_rest`` runs V_rest GEMM + 2g-pack while ``(qs0, ks0, vs0)``
         finishes on SDMA (hides exposed input SDMA wait).
      4. ``wait(g0) -> post(g1) -> attend(g0) -> post(ret0)``.
      5. ``wait(g1) -> post(g2) -> attend(g1) -> post(ret1)``.
      6. ``wait(g2) -> attend(g2) -> post(ret2)``.
      7. ``wait(ret0, ret1) -> merge(g0+g1 -> buf_first) -> project_first(buf_first)``
         (hides ``ret2`` on SDMA).
      8. ``wait(ret2) -> merge(g2 -> buf_last) -> project_last_add(buf_last, out)``.
    """
    world, r, peers = state.world, state.rank, state.peers
    plan = resolve_wan3g_mha_plan(
        s_local=s_local,
        num_heads=num_heads,
        head_dim=head_dim,
        groups=groups,
        state=state,
    )
    if plan is None or plan.groups != 3 or plan.kv_shared:
        return None
    group_sizes = plan.part_group_sizes(0)
    g0, g1, g2 = group_sizes[0], group_sizes[1], group_sizes[2]

    key = ("sdma_fused_mha_wan3g", plan, dtype)
    check = None if sequential_attn is None else (key, signature)
    if check in state.mismatched:
        return None
    if check in state.verified:
        check = None

    reference_attn = None
    saved_fastpaths: list[tuple[object, str, bool]] = []
    if check is not None:
        saved_fastpaths = _suspend_attention_fastpaths()
        reference_attn = sequential_attn()

    esz = torch.empty((), dtype=dtype).element_size()
    total_rows = world * s_local
    kv_spans = plan.kv_exchange_groups()
    layout = _AttentionLayout(plan, esz, kv_spans)
    slot = state._begin_attention(layout, device, needs_send=True)
    if slot is None:
        _restore_attention_fastpaths(saved_fastpaths)
        return None

    q_off, k_off, v_off = layout.q_off, layout.k_off, layout.v_off
    out_off, out_peer_bytes = layout.out_off, layout.out_peer_bytes
    alloc_send = state._send_allocator(dtype, esz)
    sr = r * s_local

    def slot_3d(dst_base: int, gh: int) -> torch.Tensor:
        return state.view(
            slot + dst_base, total_rows * gh * head_dim * esz, dtype
        ).view(total_rows, gh, head_dim)

    def seg_for_peer(
        buf: torch.Tensor, peer: int, dst_base: int, gh: int
    ) -> tuple[int, int, int]:
        pb = s_local * gh * head_dim * esz
        return (
            buf.data_ptr() + peer * pb,
            pb,
            slot + dst_base + r * pb,
        )

    in_keep: list[torch.Tensor] = []
    arrivals: list[tuple[int, int, int]] = []
    returns: list[tuple[int, int, int]] = []
    out_keep: list[torch.Tensor] = []
    local_h = plan.local_heads(0)
    h_first = g0 + g1
    buf_first = torch.empty(
        (s_local, world * h_first * head_dim), dtype=dtype, device=device
    )
    buf_last = torch.empty(
        (s_local, world * g2 * head_dim), dtype=dtype, device=device
    )
    merged_check = (
        torch.empty(
            (s_local, world * local_h * head_dim), dtype=dtype, device=device
        )
        if check is not None
        else None
    )

    try:
        qs = [alloc_send((world, s_local, gh, head_dim)) for gh in group_sizes]
        ks = [alloc_send((world, s_local, gh, head_dim)) for gh in group_sizes]
        vs = [alloc_send((world, s_local, gh, head_dim)) for gh in group_sizes]
        in_keep.extend(qs + ks + vs)

        own_q = [
            slot_3d(q_off[i], gh)[sr : sr + s_local]
            for i, gh in enumerate(group_sizes)
        ]
        own_k = [
            slot_3d(k_off[i], gh)[sr : sr + s_local]
            for i, gh in enumerate(group_sizes)
        ]
        own_v = [
            slot_3d(v_off[i], gh)[sr : sr + s_local]
            for i, gh in enumerate(group_sizes)
        ]

        # 1. QK GEMM + single-launch across-heads norm+rope+3g-pack -> immediately post Q0/K0
        produce_qk(
            qs[0], ks[0], own_q[0], own_k[0],
            qs[1], ks[1], own_q[1], own_k[1],
            qs[2], ks[2], own_q[2], own_k[2],
        )
        arr0_qk = state.post_multi(
            {
                p: [
                    seg_for_peer(qs[0], p, q_off[0], g0),
                    seg_for_peer(ks[0], p, k_off[0], g0),
                ]
                for p in peers
            }
        )
        arrivals.append(arr0_qk)

        # 2. V0 GEMM + pack while Q0/K0 flies -> post V0
        produce_v0(vs[0], own_v[0])
        arr0_v = state.post_multi(
            {p: [seg_for_peer(vs[0], p, v_off[0], g0)] for p in peers}
        )
        arrivals.append(arr0_v)

        # 3. Overlap V_rest (g1+g2) GEMM + 2g-pack behind Q0/K0/V0 SDMA
        produce_v_rest(vs[1], own_v[1], vs[2], own_v[2])

        # 4. Wait g0 -> post g1 -> attend(g0) -> post ret0
        state.wait(arr0_qk)
        state.wait(arr0_v)
        arr1 = state.post_multi(
            {
                p: [
                    seg_for_peer(qs[1], p, q_off[1], g1),
                    seg_for_peer(ks[1], p, k_off[1], g1),
                    seg_for_peer(vs[1], p, v_off[1], g1),
                ]
                for p in peers
            }
        )
        arrivals.append(arr1)
        out0 = attend(
            slot_3d(q_off[0], g0), slot_3d(k_off[0], g0), slot_3d(v_off[0], g0)
        ).contiguous()
        out_keep.append(out0)
        rb0 = g0 * head_dim * esz
        op0 = out0.data_ptr()
        pd0 = slot + out_off[0] + r * out_peer_bytes[0]
        ret0 = state.post_multi(
            {p: [(op0 + p * s_local * rb0, s_local * rb0, pd0)] for p in peers}
        )
        returns.append(ret0)
        own_out0 = out0[sr : sr + s_local]
        recv0 = state.view(slot + out_off[0], world * out_peer_bytes[0], dtype).view(
            world, s_local, g0, head_dim
        )

        # 5. Wait g1 -> post g2 -> attend(g1) -> post ret1
        state.wait(arr1)
        arr2 = state.post_multi(
            {
                p: [
                    seg_for_peer(qs[2], p, q_off[2], g2),
                    seg_for_peer(ks[2], p, k_off[2], g2),
                    seg_for_peer(vs[2], p, v_off[2], g2),
                ]
                for p in peers
            }
        )
        arrivals.append(arr2)
        out1 = attend(
            slot_3d(q_off[1], g1), slot_3d(k_off[1], g1), slot_3d(v_off[1], g1)
        ).contiguous()
        out_keep.append(out1)
        rb1 = g1 * head_dim * esz
        op1 = out1.data_ptr()
        pd1 = slot + out_off[1] + r * out_peer_bytes[1]
        ret1 = state.post_multi(
            {p: [(op1 + p * s_local * rb1, s_local * rb1, pd1)] for p in peers}
        )
        returns.append(ret1)
        own_out1 = out1[sr : sr + s_local]
        recv1 = state.view(slot + out_off[1], world * out_peer_bytes[1], dtype).view(
            world, s_local, g1, head_dim
        )

        # 6. Wait g2 -> attend(g2) -> post ret2
        state.wait(arr2)
        out2 = attend(
            slot_3d(q_off[2], g2), slot_3d(k_off[2], g2), slot_3d(v_off[2], g2)
        ).contiguous()
        out_keep.append(out2)
        rb2 = g2 * head_dim * esz
        op2 = out2.data_ptr()
        pd2 = slot + out_off[2] + r * out_peer_bytes[2]
        ret2 = state.post_multi(
            {p: [(op2 + p * s_local * rb2, s_local * rb2, pd2)] for p in peers}
        )
        returns.append(ret2)
        own_out2 = out2[sr : sr + s_local]
        recv2 = state.view(slot + out_off[2], world * out_peer_bytes[2], dtype).view(
            world, s_local, g2, head_dim
        )

        # 7. Wait ret0 & ret1 -> merge into buf_first -> project_first (hides ret2!)
        state.wait(ret0)
        state.wait(ret1)
        merge_wan3g_sdma_out_into(
            recv0,
            own_out0,
            buf_first,
            world=world,
            rank=r,
            dst_h0=0,
            dst_hl=h_first,
            head_dim=head_dim,
        )
        merge_wan3g_sdma_out_into(
            recv1,
            own_out1,
            buf_first,
            world=world,
            rank=r,
            dst_h0=g0,
            dst_hl=h_first,
            head_dim=head_dim,
        )
        if merged_check is not None:
            merge_wan3g_sdma_out_into(
                recv0,
                own_out0,
                merged_check,
                world=world,
                rank=r,
                dst_h0=0,
                dst_hl=local_h,
                head_dim=head_dim,
            )
            merge_wan3g_sdma_out_into(
                recv1,
                own_out1,
                merged_check,
                world=world,
                rank=r,
                dst_h0=g0,
                dst_hl=local_h,
                head_dim=head_dim,
            )
        out = project_first(buf_first)

        # 8. Wait ret2 -> merge into buf_last -> project_last_add
        state.wait(ret2)
        merge_wan3g_sdma_out_into(
            recv2,
            own_out2,
            buf_last,
            world=world,
            rank=r,
            dst_h0=0,
            dst_hl=g2,
            head_dim=head_dim,
        )
        if merged_check is not None:
            merge_wan3g_sdma_out_into(
                recv2,
                own_out2,
                merged_check,
                world=world,
                rank=r,
                dst_h0=h_first,
                dst_hl=local_h,
                head_dim=head_dim,
            )
        out = project_last_add(buf_last, out)
    except BaseException:
        state._drain_on_error(
            arrivals + returns,
            keep=tuple(in_keep) + tuple(out_keep) + (state._send_scratch,),
        )
        raise
    finally:
        _restore_attention_fastpaths(saved_fastpaths)

    if check is not None:
        ref_flat = reference_attn.reshape(s_local, world * local_h * head_dim)
        state._first_sight(check, merged_check, ref_flat)
        if check in state.mismatched:
            return None
    return out
