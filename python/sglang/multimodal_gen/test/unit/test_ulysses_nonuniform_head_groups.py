# SPDX-License-Identifier: Apache-2.0
"""CPU planner, buffer-offset, and multi-rank execution tests for non-uniform
Ulysses head-group pipelining (e.g. prime 7 heads/rank -> (2, 3, 2) on 8xB200)."""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    ipc_a2a_multi,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcA2AMultiState,
    _auto_pipeline_group_sizes,
    _auto_pipeline_groups,
    _balanced_head_partition,
    _PipelinePlan,
    _PipelineSlots,
)


def _plan(
    rows: int,
    heads: int | tuple[int, int, int],
    world: int,
    *,
    batch: int = 1,
    replicated: tuple[int, int, int] = (0, 0, 0),
    groups: int = -1,
    group_sizes: tuple[int, ...] = (),
) -> _PipelinePlan:
    head_tuple = (heads,) * 3 if isinstance(heads, int) else heads
    return _PipelinePlan(
        batch=batch,
        s_local=rows // world,
        heads=head_tuple,
        head_dim=128,
        replicated=replicated,
        replicated_first=True,
        world=world,
        groups=groups,
        group_sizes=group_sizes,
    )


def test_balanced_head_partition_keeps_entry_and_exit_groups_smallest():
    assert _balanced_head_partition(7, 3) == (2, 3, 2)
    assert _balanced_head_partition(7, 2) == (3, 4)
    assert _balanced_head_partition(5, 2) == (2, 3)
    assert _balanced_head_partition(8, 3) == (2, 3, 3)
    assert _balanced_head_partition(10, 4) == (2, 3, 3, 2)
    assert _balanced_head_partition(11, 5) == (2, 2, 3, 2, 2)
    assert _balanced_head_partition(14, 7) == (2,) * 7


@pytest.mark.parametrize(
    ("sms", "rows", "heads", "world", "expected"),
    [
        # B200 8g (148 SMs, 7 heads/rank): 5s 1344x768 has 295 tiles (< 2*148=296)
        (148, 37760, 56, 8, (2, 3, 2)),
        (148, 37120, 56, 8, (2, 3, 2)),
        # B200 8g 10s clip: 575 tiles >= 296 -> uniform 7x1
        (148, 73504, 56, 8, (1,) * 7),
        # B200 8g short clip (2s, 120 tiles): needs >= 3 heads/group -> (3, 4)
        (148, 15360, 56, 8, (3, 4)),
        # B200 8g tiny clip (1s, 60 tiles): needs 5 heads/group -> cannot split -> sequential
        (148, 7680, 56, 8, ()),
        # H200 / H100 8g (132 SMs, 7 heads/rank): 290 tiles >= 2*132=264 -> uniform 7x1
        (132, 37120, 56, 8, (1,) * 7),
        (132, 37760, 56, 8, (1,) * 7),
        # H200 / H100 8g shorter clip (235 tiles < 264) -> non-uniform (2, 3, 2)
        (132, 30016, 56, 8, (2, 3, 2)),
        # A100 8g (108 SMs, 7 heads/rank): 290 tiles >= 2*108=216 -> uniform 7x1
        (108, 37120, 56, 8, (1,) * 7),
        (108, 37760, 56, 8, (1,) * 7),
        # A100 8g shorter clip (188 tiles < 216) -> non-uniform (2, 3, 2)
        (108, 24064, 56, 8, (2, 3, 2)),
        # Existing 14 heads/rank (Ulysses 4) and 28 heads/rank (Ulysses 2): unchanged
        (148, 33024, 56, 4, (2,) * 7),
        (148, 37120, 56, 4, (2,) * 7),
        (148, 37760, 56, 4, (2,) * 7),
        (148, 37120, 56, 2, (4,) * 7),
        (132, 37120, 56, 4, (2,) * 7),
        (132, 37120, 56, 2, (4,) * 7),
        (108, 37120, 56, 4, (2,) * 7),
        (108, 37120, 56, 2, (4,) * 7),
        # Wan 1.3B at Ulysses 4 (3 heads/rank, 256 tiles < 296): stays sequential
        (148, 32768, 12, 4, ()),
        # Wan 14B at Ulysses 8 (5 heads/rank): 256 tiles < 296 -> (2, 3); 300 tiles -> 5x1
        (148, 32768, 40, 8, (2, 3)),
        (148, 38400, 40, 8, (1,) * 5),
    ],
)
def test_auto_pipeline_group_sizes_matrix(sms, rows, heads, world, expected):
    plan = _plan(rows, heads, world)
    with (
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=sms),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=(9, 0)),
    ):
        sizes = _auto_pipeline_group_sizes(plan)
        count = _auto_pipeline_groups(plan)
    assert sizes == expected
    assert count == len(expected)
    if sizes:
        assert sum(sizes) == heads // world
        tiles = -(-rows // 128)
        assert all(s * tiles >= ipc_a2a_multi._MIN_GROUP_WAVES * sms for s in sizes)


@pytest.mark.parametrize(
    ("rows", "heads", "world", "expected"),
    [
        # 2xB200 H3 (28 heads/rank): min(4, 28//4)=4 -> (7, 7, 7, 7)
        (37760, 56, 2, (7, 7, 7, 7)),
        # 2xB200 Wan 14B (20 heads/rank): min(4, 20//4)=4 -> (5, 5, 5, 5)
        (75600, 40, 2, (5, 5, 5, 5)),
        # 4xB200 H3 (14 heads/rank): min(4, 14//4)=3 -> (4, 5, 5) (all >= 4 heads, beats (7, 7) by 0.25s)
        (37760, 56, 4, (4, 5, 5)),
        (33024, 56, 4, (4, 5, 5)),
        # 4xB200 Wan 14B (10 heads/rank): min(4, 10//4)=2 -> (5, 5) (avoids H=3)
        (75600, 40, 4, (5, 5)),
        # 2xB200 16 heads (8 heads/rank): min(4, 8//4)=2 -> (4, 4)
        (56832, 16, 2, (4, 4)),
        # 8xB200 H3 (7 heads/rank < 8): prime rescue -> (2, 3, 2)
        (37760, 56, 8, (2, 3, 2)),
        (37120, 56, 8, (2, 3, 2)),
        # 8xB200 H3 10s (7 heads/rank, 575 tiles): keeps >=2 heads/group -> (2, 3, 2)
        (73504, 56, 8, (2, 3, 2)),
        # 8xB200 H3 short 2s (120 tiles, min_q_wave=3): -> (3, 4)
        (15360, 56, 8, (3, 4)),
        # 8xB200 Wan 14B (5 heads/rank < 8): keeps >=2 heads/group -> (2, 3)
        (75600, 40, 8, (2, 3)),
        # 4xB200 16 heads (4 heads/rank < 8): -> (2, 2)
        (56832, 16, 4, (2, 2)),
        # 4xB200 Wan 1.3B (3 heads/rank): stays sequential
        (32768, 12, 4, ()),
        # Tiny sequence (64*world rows): wave floor rejects -> sequential
        (256, 16, 4, ()),
    ],
)
def test_sm100_auto_pipeline_caps_groups_to_avoid_cga_contention(
    rows, heads, world, expected
):
    plan = _plan(rows, heads, world)
    with (
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=148),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=(10, 0)),
    ):
        sizes = _auto_pipeline_group_sizes(plan)
    assert sizes == expected
    if sizes:
        assert len(sizes) <= ipc_a2a_multi._SM100_MAX_AUTO_PIPELINE_GROUPS
        assert sum(sizes) == heads // world
        if heads // world >= 8:
            assert min(sizes) >= ipc_a2a_multi._SM100_MIN_GROUP_HEADS
        tiles = -(-rows // 128)
        assert all(s * tiles >= ipc_a2a_multi._MIN_GROUP_WAVES * 148 for s in sizes)


def test_serialize_group_attention_defaults_sm100_and_respects_override():
    from sglang.multimodal_gen import envs

    with (
        mock.patch.object(
            envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN", None
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
    ):
        with mock.patch.object(
            ipc_a2a_multi, "_device_capability", return_value=(10, 0)
        ):
            assert ipc_a2a_multi._serialize_group_attention() is True
        for cap in ((8, 0), (9, 0), (10, 3), None):
            with mock.patch.object(
                ipc_a2a_multi, "_device_capability", return_value=cap
            ):
                assert ipc_a2a_multi._serialize_group_attention() is False

    for override in (False, True):
        with (
            mock.patch.object(
                envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN", override
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(
                ipc_a2a_multi, "_device_capability", return_value=(10, 0)
            ),
        ):
            assert ipc_a2a_multi._serialize_group_attention() is override


@pytest.mark.parametrize("capability", [(9, 0), (10, 0)])
def test_auto_pipeline_group_sizes_gqa_preserves_kv_ratio(capability):
    # 8 ranks, 112 Q / 56 KV -> local 14 Q / 7 KV (ratio 2);
    # 145 tiles: 2 Q/group=290 < 296 -> needs >= 2 KV = 4 Q per group -> (4, 6, 4)
    plan = _plan(18560, (112, 56, 56), world=8)
    with (
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=148),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=capability),
    ):
        sizes = _auto_pipeline_group_sizes(plan)
    assert sizes == (4, 6, 4)
    resolved = _PipelinePlan(
        batch=1,
        s_local=18560 // 8,
        heads=(112, 56, 56),
        head_dim=128,
        replicated=(0, 0, 0),
        replicated_first=True,
        world=8,
        groups=len(sizes),
        group_sizes=sizes,
    )
    assert resolved.part_group_sizes(0) == (4, 6, 4)
    assert resolved.part_group_sizes(1) == (2, 3, 2)
    assert resolved.part_group_sizes(2) == (2, 3, 2)


def test_plan_rejects_single_gpu_and_invalid_explicit_groups_and_supports_nonuniform_explicit():
    q12 = torch.zeros(1, 32, 12, 64, dtype=torch.bfloat16)
    q56 = torch.zeros(1, 32, 56, 64, dtype=torch.bfloat16)
    k28 = torch.zeros(1, 32, 28, 64, dtype=torch.bfloat16)
    with (
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=148),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=(10, 0)),
        mock.patch.object(IpcA2AMultiState, "_prebuild_group_copies"),
    ):
        # Single GPU (world=1) must decline
        st1 = IpcA2AMultiState()
        st1.world = 1
        assert st1._plan(q12, q12, q12, (None, None, None), True, -1, False) is None
        assert st1._plan(q12, q12, q12, (None, None, None), True, 2, False) is None

        # Explicit non-uniform groups in [2, local_heads] work; groups < 2 or > local_heads decline
        st2 = IpcA2AMultiState()
        st2.world = 2
        p4 = st2._plan(q12, q12, q12, (None, None, None), True, 4, False)
        assert p4 is not None and p4.group_sizes == (1, 2, 2, 1)
        assert st2._plan(q12, q12, q12, (None, None, None), True, 7, False) is None
        assert st2._plan(q12, q12, q12, (None, None, None), True, 1, False) is None
        assert st2._plan(q12, q12, q12, (None, None, None), True, 0, False) is None

        # 4xB200 H3 (14 local heads): explicit GROUPS=2 -> (7, 7), GROUPS=3 -> (4, 5, 5), GROUPS=7 -> (2,)*7
        st4 = IpcA2AMultiState()
        st4.world = 4
        p4_2 = st4._plan(q56, q56, q56, (None, None, None), True, 2, False)
        p4_3 = st4._plan(q56, q56, q56, (None, None, None), True, 3, False)
        p4_7 = st4._plan(q56, q56, q56, (None, None, None), True, 7, False)
        assert p4_2 is not None and p4_2.group_sizes == (7, 7)
        assert p4_3 is not None and p4_3.group_sizes == (4, 5, 5)
        assert p4_7 is not None and p4_7.group_sizes == (2,) * 7
        assert st4._plan(q56, q56, q56, (None, None, None), True, 15, False) is None

        # GQA: 56 Q / 28 KV on world=4 -> local 14 Q / 7 KV; GROUPS=3 -> Q=(4,6,4), KV=(2,3,2); GROUPS=8 -> None
        p_gqa = st4._plan(q56, k28, k28, (None, None, None), True, 3, False)
        assert p_gqa is not None
        assert p_gqa.part_group_sizes(0) == (4, 6, 4)
        assert p_gqa.part_group_sizes(1) == (2, 3, 2)
        assert st4._plan(q56, k28, k28, (None, None, None), True, 8, False) is None


def test_slots_buffer_offsets_are_tightly_packed_and_disjoint():
    plan = _PipelinePlan(
        batch=2,
        s_local=5,
        heads=(56, 56, 56),
        head_dim=16,
        replicated=(3, 4, 4),
        replicated_first=False,
        world=8,
        groups=3,
        group_sizes=(2, 3, 2),
    )
    slots = _PipelineSlots(plan, torch.bfloat16)
    # Receive slots: exact coverage of [0, in_total)
    in_ranges = []
    for part in range(3):
        for g in range(plan.groups):
            lo = slots.group_slot_offset[part][g]
            hi = lo + slots.group_slot_numel[part][g]
            in_ranges.append((lo, hi))
    assert in_ranges[0][0] == 0 and in_ranges[-1][1] == slots.in_total
    for (_, prev_hi), (next_lo, _) in zip(in_ranges[:-1], in_ranges[1:]):
        assert prev_hi == next_lo

    # Output blocks: exact coverage of [0, out_total)
    fake_pool = SimpleNamespace(
        inb_ptr=[0] * plan.world,
        outb_ptr=[0] * plan.world,
    )
    out_ranges = []
    for src in range(plan.world):
        for g in range(plan.groups):
            lo = slots.out_block_ptr(fake_pool, 0, src, g) // slots.esz
            hi = lo + slots.group_out_numel[g]
            out_ranges.append((lo, hi))
    assert out_ranges[0][0] == 0 and out_ranges[-1][1] == slots.out_total
    for (_, prev_hi), (next_lo, _) in zip(out_ranges[:-1], out_ranges[1:]):
        assert prev_hi == next_lo

    # Send blocks: exact coverage of [0, send_total)
    send_ranges = []
    for peer in range(plan.world):
        for g in range(plan.groups):
            lo = peer * slots.send_peer_numel + slots.group_send_offset[g]
            hi = lo + slots.group_send_numel[g]
            send_ranges.append((lo, hi))
    assert send_ranges[0][0] == 0 and send_ranges[-1][1] == slots.send_total
    for (_, prev_hi), (next_lo, _) in zip(send_ranges[:-1], send_ranges[1:]):
        assert prev_hi == next_lo


# ---------------------------------------------------------------------------
# Multi-rank pure-CPU functional simulation of pipelined_attention
# ---------------------------------------------------------------------------


class _FakeEvent:
    pass


class _FakeStream:
    def record_event(self):
        return _FakeEvent()

    def wait_event(self, _event):
        pass

    def wait_stream(self, _other):
        pass


class _CpuMemOps:
    """Byte-exact CPU implementation of _StreamMemOps over real tensor memory."""

    def copy2d(self, _stream, dst, dst_pitch, src, src_pitch, width, height):
        for row in range(height):
            ctypes.memmove(dst + row * dst_pitch, src + row * src_pitch, width)

    def write(self, _stream, ptr, value):
        ctypes.c_int32.from_address(ptr).value = value & 0xFFFFFFFF

    def wait(self, _stream, ptr, value):
        deadline = time.monotonic() + 5.0
        while ctypes.c_int32.from_address(ptr).value < value:
            if time.monotonic() > deadline:
                raise TimeoutError(f"CPU memops wait timed out waiting for {value}")
            time.sleep(0.0005)


def _cpu_copy_head_groups(src: torch.Tensor, dst: torch.Tensor) -> None:
    assert src.dim() == 4 and src.shape == dst.shape
    assert src.stride(-1) == 1 and dst.stride(-1) == 1
    dst.copy_(src)


def _ref_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Head-independent attention (supports MHA and GQA, 3D or 4D)."""
    squeeze = q.dim() == 3
    if squeeze:
        q, k, v = q[None], k[None], v[None]
    # [B, S, H, D] -> [B, H, S, D]
    qt, kt, vt = (
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
    )
    if qt.shape[1] != kt.shape[1]:
        ratio = qt.shape[1] // kt.shape[1]
        kt = kt.repeat_interleave(ratio, dim=1)
        vt = vt.repeat_interleave(ratio, dim=1)
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(qt, kt.transpose(-2, -1)) * scale
    out = torch.matmul(torch.softmax(scores, dim=-1), vt).transpose(1, 2).to(q.dtype)
    return out[0] if squeeze else out


def _run_cpu_multirank_pipeline(
    *,
    world: int,
    batch: int,
    s_local: int,
    heads: tuple[int, int, int],
    head_dim: int,
    group_sizes: tuple[int, ...],
    squeeze: bool = False,
    replicated: tuple[int, int, int] = (0, 0, 0),
    replicated_first: bool = True,
    mode: str = "plain",  # plain | fill | fill_all | attend_into
):
    torch.manual_seed(42 + world + len(group_sizes))
    full = [
        torch.randn(batch, world * s_local, h, head_dim, dtype=torch.bfloat16)
        for h in heads
    ]
    reps = [
        torch.randn(batch, n, h, head_dim, dtype=torch.bfloat16) if n else None
        for n, h in zip(replicated, heads)
    ]

    def joined(t, rep):
        if rep is None:
            return t
        return torch.cat([rep, t] if replicated_first else [t, rep], dim=1)

    global_out = _ref_attend(*(joined(t, rep) for t, rep in zip(full, reps)))

    plan = _PipelinePlan(
        batch=batch,
        s_local=s_local,
        heads=heads,
        head_dim=head_dim,
        replicated=replicated,
        replicated_first=replicated_first,
        world=world,
        groups=len(group_sizes),
        group_sizes=group_sizes,
    )
    slots = _PipelineSlots(plan, torch.bfloat16)
    shared_inb = [
        torch.zeros(slots.in_total, dtype=torch.bfloat16) for _ in range(world)
    ]
    shared_outb = [
        torch.zeros(slots.out_total, dtype=torch.bfloat16) for _ in range(world)
    ]
    shared_fin = [torch.zeros(world, dtype=torch.int32) for _ in range(world)]
    shared_fout = [
        torch.zeros(plan.groups * world, dtype=torch.int32) for _ in range(world)
    ]

    results: list[torch.Tensor | None] = [None] * world
    errors: list[BaseException] = []
    seen_group_heads: list[list[int]] = [[] for _ in range(world)]

    def make_pool():
        pool = SimpleNamespace(
            sizes=(slots.in_total, slots.out_total, plan.groups),
            inb=shared_inb,
            outb=shared_outb,
            fin=shared_fin,
            fout=shared_fout,
            inb_ptr=[t.data_ptr() for t in shared_inb],
            outb_ptr=[t.data_ptr() for t in shared_outb],
            fin_ptr=[t.data_ptr() for t in shared_fin],
            fout_ptr=[t.data_ptr() for t in shared_fout],
            calls=0,
            groups_sent=0,
            send=None,
        )
        return pool

    def worker(rank: int):
        try:
            st = IpcA2AMultiState()
            st.world = world
            st.rank = rank
            st.memops = _CpuMemOps()
            st.pipe_in = _FakeStream()
            st.pipe_group_streams = [_FakeStream() for _ in range(plan.groups)]
            st.pools[torch.bfloat16] = make_pool()
            st.slots[("pipeline", plan, torch.bfloat16)] = slots

            def wait_peers(flags_ptr, target, _code, rows=1):
                deadline = time.monotonic() + 5.0
                for row in range(rows):
                    for p in range(world):
                        if p == rank:
                            continue
                        addr = flags_ptr + 4 * (row * world + p)
                        while ctypes.c_int32.from_address(addr).value < target:
                            if time.monotonic() > deadline:
                                raise TimeoutError(
                                    f"rank {rank} wait_peers timed out for row {row} peer {p} -> {target}"
                                )
                            time.sleep(0.0005)

            st.wait_peers = wait_peers
            st._plan = lambda *args, **kwargs: plan

            mine = [
                t[:, rank * s_local : (rank + 1) * s_local].contiguous() for t in full
            ]
            q_in, k_in, v_in = (t[0] for t in mine) if squeeze else mine

            def attend(qg, kg, vg):
                seen_group_heads[rank].append(qg.shape[-2])
                return _ref_attend(qg, kg, vg)

            kwargs = dict(
                replicated=tuple(
                    None if r is None else (r[0] if squeeze else r) for r in reps
                ),
                replicated_first=replicated_first,
            )
            if mode == "fill":
                # Simulate QK-norm/RoPE writing scaled q/k into destination blocks
                def fill(h0, hc, q_dst, k_dst):
                    q_dst.copy_(mine[0][0, :, h0 : h0 + hc])
                    k_dst.copy_(mine[1][0, :, h0 : h0 + hc])

                kwargs["fill"] = fill
            elif mode == "fill_all":

                def fill_all(blocks, part):
                    src_t = mine[part][0]
                    for h0, hc, q_dst, k_dst in blocks:
                        (q_dst if part == 0 else k_dst).copy_(src_t[:, h0 : h0 + hc])

                kwargs["fill_all"] = fill_all
            elif mode == "attend_into":

                def attend_into(qg, kg, vg, out):
                    if out is None:
                        return True
                    out.copy_(_ref_attend(qg, kg, vg))
                    return True

                kwargs["attend_into"] = attend_into

            got = st.pipelined_attention(q_in, k_in, v_in, attend, -1, **kwargs)
            results[rank] = got.clone()
        except BaseException as exc:
            errors.append(exc)

    with (
        mock.patch.object(ipc_a2a_multi, "copy_head_groups", _cpu_copy_head_groups),
        mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        mock.patch.object(
            torch.cuda, "stream", side_effect=lambda _s: contextlib.nullcontext()
        ),
    ):
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"Worker failed: {errors[0]!r}"
    for rank in range(world):
        got = results[rank]
        assert got is not None
        lo = (replicated[0] if replicated_first else 0) + rank * s_local
        expected = global_out[:, lo : lo + s_local]
        if replicated[0]:
            rep_out = (
                global_out[:, : replicated[0]]
                if replicated_first
                else global_out[:, world * s_local :]
            )
            expected = torch.cat(
                [rep_out, expected] if replicated_first else [expected, rep_out], dim=1
            )
        if squeeze:
            expected = expected[0]
        assert torch.equal(got, expected), f"rank {rank} mismatch in mode={mode}"
        if mode != "attend_into":
            assert seen_group_heads[rank] == list(group_sizes)


@pytest.mark.parametrize("mode", ["plain", "fill", "fill_all", "attend_into"])
def test_nonuniform_7_heads_2_3_2_on_8_ranks_bitwise_exact(mode: str):
    """End-to-end 8-rank exchange + attention with non-uniform (2, 3, 2) heads
    (MiniMax-H3 on 8xB200) across every input/output transport mode."""
    squeeze = mode in ("fill", "fill_all")
    _run_cpu_multirank_pipeline(
        world=8,
        batch=1,
        s_local=4,
        heads=(56, 56, 56),
        head_dim=8,
        group_sizes=(2, 3, 2),
        squeeze=squeeze,
        mode=mode,
    )


@pytest.mark.parametrize("replicated_first", [True, False])
def test_nonuniform_groups_with_batch_replicated_rows_and_gqa(replicated_first: bool):
    """Non-uniform GQA (Q=(4,6,4), KV=(2,3,2)), batch=2, and replicated rows."""
    _run_cpu_multirank_pipeline(
        world=4,
        batch=2,
        s_local=3,
        heads=(56, 28, 28),
        head_dim=8,
        group_sizes=(4, 6, 4),
        squeeze=False,
        replicated=(2, 3, 3),
        replicated_first=replicated_first,
        mode="plain",
    )


def test_nonuniform_3_4_split_two_groups_bitwise_exact():
    _run_cpu_multirank_pipeline(
        world=8,
        batch=1,
        s_local=3,
        heads=(56, 56, 56),
        head_dim=8,
        group_sizes=(3, 4),
        squeeze=True,
        mode="fill",
    )


@pytest.mark.parametrize("serialize_attn", [False, True])
def test_4x_b200_explicit_3_groups_4_5_5_bitwise_exact(serialize_attn: bool):
    """4xB200 H3 explicit GROUPS=3 -> (4, 5, 5) with serialized & unserialized attention."""
    with mock.patch.object(
        ipc_a2a_multi, "_serialize_group_attention", return_value=serialize_attn
    ):
        _run_cpu_multirank_pipeline(
            world=4,
            batch=1,
            s_local=4,
            heads=(56, 56, 56),
            head_dim=8,
            group_sizes=(4, 5, 5),
            squeeze=True,
            mode="plain",
        )


def test_12_heads_world2_4_groups_1_2_2_1_bitwise_exact():
    """Explicit 12 heads, world=2, groups=4 -> local 6 -> (1, 2, 2, 1) matches sequential."""
    _run_cpu_multirank_pipeline(
        world=2,
        batch=1,
        s_local=8,
        heads=(12, 12, 12),
        head_dim=16,
        group_sizes=(1, 2, 2, 1),
        squeeze=True,
        mode="plain",
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
