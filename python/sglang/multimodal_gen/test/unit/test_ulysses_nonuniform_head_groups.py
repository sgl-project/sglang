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
        for cap in ((10, 0), (10, 3)):
            with mock.patch.object(
                ipc_a2a_multi, "_device_capability", return_value=cap
            ):
                assert ipc_a2a_multi._serialize_group_attention() is True
        for cap in ((8, 0), (9, 0), (12, 0), None):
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


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3)])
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
    def __init__(self, stream_name: str, seq: int):
        self.stream_name = stream_name
        self.seq = seq


class _FakeStream:
    def __init__(self, name: str = "stream", log: list[tuple] | None = None):
        self.name = name
        self._log = log
        self._seq = 0

    def record_event(self):
        ev = _FakeEvent(self.name, self._seq)
        self._seq += 1
        if self._log is not None:
            self._log.append(("record_event", self.name, ev))
        return ev

    def wait_event(self, event):
        if self._log is not None:
            self._log.append(("wait_event", self.name, event))

    def wait_stream(self, other):
        if self._log is not None:
            self._log.append(("wait_stream", self.name, other.name))


class _CpuMemOps:
    """Byte-exact CPU implementation of _StreamMemOps over real tensor memory."""

    def copy2d(self, stream, dst, dst_pitch, src, src_pitch, width, height):
        if getattr(stream, "_log", None) is not None:
            stream._log.append(("copy2d", stream.name))
        for row in range(height):
            ctypes.memmove(dst + row * dst_pitch, src + row * src_pitch, width)

    def write(self, stream, ptr, value):
        if getattr(stream, "_log", None) is not None:
            stream._log.append(("mem_write", stream.name))
        ctypes.c_int32.from_address(ptr).value = value & 0xFFFFFFFF

    def wait(self, stream, ptr, value):
        if getattr(stream, "_log", None) is not None:
            stream._log.append(("mem_wait", stream.name))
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
    stream_logs: list[list[tuple]] = [[] for _ in range(world)]
    tls = threading.local()

    def current_stream():
        stack = getattr(tls, "stream_stack", None)
        return stack[-1] if stack else tls.main_stream

    @contextlib.contextmanager
    def use_stream(stream):
        stack = getattr(tls, "stream_stack", None)
        if stack is None:
            stack = tls.stream_stack = []
        stack.append(stream)
        try:
            yield
        finally:
            stack.pop()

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
            log = stream_logs[rank]
            tls.main_stream = _FakeStream("main", log)
            tls.stream_stack = []
            st = IpcA2AMultiState()
            st.world = world
            st.rank = rank
            st.memops = _CpuMemOps()
            st.pipe_in = _FakeStream("cin", log)
            st.pipe_group_streams = [
                _FakeStream(f"group{g}", log) for g in range(plan.groups)
            ]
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
                cur = current_stream()
                log.append(("attend", cur.name, qg.shape[-2]))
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
                    cur = current_stream()
                    log.append(("attend", cur.name, qg.shape[-2]))
                    seen_group_heads[rank].append(qg.shape[-2])
                    out.copy_(_ref_attend(qg, kg, vg))
                    return True

                kwargs["attend_into"] = attend_into

            got = st.pipelined_attention(q_in, k_in, v_in, attend, -1, **kwargs)
            results[rank] = got.clone()
        except BaseException as exc:
            errors.append(exc)

    with (
        mock.patch.object(ipc_a2a_multi, "copy_head_groups", _cpu_copy_head_groups),
        mock.patch.object(torch.cuda, "current_stream", side_effect=current_stream),
        mock.patch.object(torch.cuda, "stream", side_effect=use_stream),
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
        assert seen_group_heads[rank] == list(group_sizes)
    return stream_logs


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


@pytest.mark.parametrize("mode", ["plain", "attend_into"])
@pytest.mark.parametrize("serialize_attn", [False, True])
def test_4x_b200_explicit_3_groups_4_5_5_bitwise_exact(mode: str, serialize_attn: bool):
    """4xB200 H3 explicit GROUPS=3 -> (4, 5, 5) with serialized & unserialized
    attention, verifying both bitwise parity and inter-group CUDA event ordering."""
    group_sizes = (4, 5, 5)
    with mock.patch.object(
        ipc_a2a_multi, "_serialize_group_attention", return_value=serialize_attn
    ):
        stream_logs = _run_cpu_multirank_pipeline(
            world=4,
            batch=1,
            s_local=4,
            heads=(56, 56, 56),
            head_dim=8,
            group_sizes=group_sizes,
            squeeze=(mode == "plain"),
            mode=mode,
        )

    n_groups = len(group_sizes)
    for rank, log in enumerate(stream_logs):
        attend_done_events: list[_FakeEvent] = []
        final_done_events: list[_FakeEvent] = []
        for g in range(n_groups):
            sname = f"group{g}"
            ops = [entry for entry in log if entry[1] == sname]
            attend_idxs = [i for i, e in enumerate(ops) if e[0] == "attend"]
            assert len(attend_idxs) == 1, f"rank {rank} {sname} ops={ops}"
            attend_idx = attend_idxs[0]

            group_waits = [
                (i, e[2])
                for i, e in enumerate(ops)
                if e[0] == "wait_event" and e[2].stream_name.startswith("group")
            ]
            if serialize_attn and g > 0:
                assert len(group_waits) == 1, (
                    f"rank {rank} {sname} expected 1 serialization wait, got {group_waits}"
                )
                wait_idx, waited_ev = group_waits[0]
                assert waited_ev is attend_done_events[g - 1]
                assert wait_idx < attend_idx
                input_wait_idxs = [
                    i for i, e in enumerate(ops[:attend_idx]) if e[0] == "mem_wait"
                ]
                assert input_wait_idxs and max(input_wait_idxs) < wait_idx
            else:
                assert group_waits == [], (
                    f"rank {rank} {sname} unexpected inter-group waits: {group_waits}"
                )

            first_out_io = next(
                i
                for i, e in enumerate(ops[attend_idx + 1 :], start=attend_idx + 1)
                if e[0] in ("copy2d", "mem_write")
            )
            post_attend_records = [
                e[2]
                for e in ops[attend_idx + 1 : first_out_io]
                if e[0] == "record_event"
            ]
            assert len(post_attend_records) == 1, (
                f"rank {rank} {sname} expected post-attend record before output IO"
            )
            attend_done_events.append(post_attend_records[0])

            assert ops[-1][0] == "record_event"
            final_done_events.append(ops[-1][2])
            if serialize_attn:
                # Must wait on the post-attend event, not end-of-stream done,
                # so prior group's output peer copies stay overlapped.
                assert attend_done_events[-1] is not final_done_events[-1]

        main_waits = [e[2] for e in log if e[0] == "wait_event" and e[1] == "main"]
        for ev in final_done_events:
            assert ev in main_waits
        if serialize_attn:
            assert attend_done_events[-1] in main_waits
        else:
            for ev in attend_done_events:
                assert ev in main_waits
        assert ("wait_stream", "main", "cin") in log


def _init_heterogeneous_states(
    rank_sms: tuple[int, ...],
    rank_caps: tuple[tuple[int, int] | None, ...],
    *,
    states: list[IpcA2AMultiState] | None = None,
) -> tuple[list[IpcA2AMultiState], int]:
    """Run ``IpcA2AMultiState.init()`` concurrently across simulated ranks with
    per-rank SM counts / capabilities and a synchronized ``all_gather_object``."""
    world = len(rank_sms)
    assert len(rank_caps) == world
    fake_group = object()
    tls = threading.local()
    lock = threading.Lock()
    barrier = threading.Barrier(world, timeout=5.0)
    inbox: list = [None] * world
    gather_calls = 0

    def fake_all_gather_object(output, value, group=None):
        nonlocal gather_calls
        assert group is fake_group
        r = tls.rank
        with lock:
            inbox[r] = value
            gather_calls += 1
        barrier.wait()
        output[:] = list(inbox)
        barrier.wait()

    if states is None:
        states = [IpcA2AMultiState() for _ in range(world)]
    errors: list[BaseException] = []
    real_zeros, real_tensor = torch.zeros, torch.tensor

    def worker(rank: int):
        try:
            tls.rank = rank
            st = states[rank]
            with (
                mock.patch.object(st, "_share", side_effect=lambda t, _g: [t] * world),
                mock.patch.object(st, "_peer_writes_delivered", return_value=True),
            ):
                st.init(fake_group)
        except BaseException as exc:
            errors.append(exc)

    with (
        mock.patch.object(
            ipc_a2a_multi.dist, "get_rank", side_effect=lambda group=None: tls.rank
        ),
        mock.patch.object(ipc_a2a_multi.dist, "get_world_size", return_value=world),
        mock.patch.object(
            ipc_a2a_multi.dist,
            "all_gather_object",
            side_effect=fake_all_gather_object,
        ),
        mock.patch.object(ipc_a2a_multi.dist, "all_reduce"),
        mock.patch.object(torch.cuda, "current_device", side_effect=lambda: tls.rank),
        mock.patch.object(torch.cuda, "can_device_access_peer", return_value=True),
        mock.patch.object(
            ipc_a2a_multi, "_sm_count", side_effect=lambda dev: rank_sms[dev]
        ),
        mock.patch.object(
            ipc_a2a_multi, "_device_capability", side_effect=lambda dev: rank_caps[dev]
        ),
        mock.patch.object(ipc_a2a_multi, "_StreamMemOps"),
        mock.patch.object(ipc_a2a_multi, "load_ipc_a2a_sync"),
        mock.patch.object(
            ipc_a2a_multi,
            "ipc_shareable_zeros",
            side_effect=lambda *shape, dtype: real_zeros(*shape, dtype=dtype),
        ),
        mock.patch.object(
            ipc_a2a_multi.torch,
            "zeros",
            side_effect=lambda *shape, dtype=None, device=None: real_zeros(
                *shape, dtype=dtype
            ),
        ),
        mock.patch.object(
            ipc_a2a_multi.torch,
            "tensor",
            side_effect=lambda data, dtype=None, device=None: real_tensor(
                data, dtype=dtype
            ),
        ),
        mock.patch("ctypes.CDLL"),
    ):
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"Init worker failed: {errors[0]!r}"
    return states, gather_calls


def _run_heterogeneous_group_planning(
    *,
    rank_sms: tuple[int, ...],
    rank_caps: tuple[tuple[int, int] | None, ...],
    rows: int,
    heads: int,
    call_pipelined_attention: bool = False,
):
    """Initialize simulated heterogeneous ranks via ``init()``, then run auto
    planning with ``dist.all_gather_object`` forbidden to verify zero
    collectives occur inside ``_plan()`` / ``pipelined_attention()``."""
    world = len(rank_sms)
    states, init_gather_calls = _init_heterogeneous_states(rank_sms, rank_caps)
    s_local = rows // world
    q = torch.zeros(1, s_local, heads, 64, dtype=torch.bfloat16)
    fits_calls = 0
    outputs: list = []

    def spy_fits(*args, **kwargs):
        nonlocal fits_calls
        fits_calls += 1
        return False

    with (
        mock.patch.object(
            ipc_a2a_multi.dist,
            "all_gather_object",
            side_effect=AssertionError("must not call all_gather_object during _plan"),
        ),
        mock.patch.object(
            ipc_a2a_multi,
            "_sm_count",
            side_effect=AssertionError("must use cached profile after init"),
        ),
        mock.patch.object(
            ipc_a2a_multi,
            "_device_capability",
            side_effect=AssertionError("must use cached profile after init"),
        ),
        mock.patch.object(IpcA2AMultiState, "_prebuild_group_copies"),
    ):
        for st in states:
            st._fits_on_every_rank = spy_fits
            if call_pipelined_attention:
                res1 = st.pipelined_attention(q, q, q, lambda qg, kg, vg: qg, -1)
                res2 = st.pipelined_attention(q, q, q, lambda qg, kg, vg: qg, -1)
                outputs.append((res1, res2))
            else:
                p1 = st._plan(q, q, q, (None, None, None), True, -1, False)
                p2 = st._plan(q, q, q, (None, None, None), True, -1, False)
                outputs.append((p1, p2))

    return outputs, states, init_gather_calls, fits_calls


def test_heterogeneous_sm_counts_114_vs_132_15_heads_36_tiles_agree_collectively():
    """With 15 local heads and 36 tiles, a 114-SM rank would pick (7, 8) while
    a 132-SM peer returns (). Device profiles are gathered once during init()
    so both ranks return None from pipelined_attention with zero collectives
    in _plan() and before either rank enters _fits_on_every_rank."""
    plan = _plan(rows=36 * 128, heads=30, world=2)
    assert _auto_pipeline_group_sizes(plan, sm_count=114, capability=(9, 0)) == (7, 8)
    assert _auto_pipeline_group_sizes(plan, sm_count=132, capability=(9, 0)) == ()

    outputs, states, init_gather_calls, fits_calls = _run_heterogeneous_group_planning(
        rank_sms=(114, 132),
        rank_caps=((9, 0), (9, 0)),
        rows=36 * 128,
        heads=30,
        call_pipelined_attention=True,
    )
    assert outputs == [(None, None), (None, None)]
    assert fits_calls == 0
    # Exactly one all_gather_object per rank (member-device + profile exchange in init).
    assert init_gather_calls == 2
    assert all(st.plan_device_profile == (132, (9, 0)) for st in states)


def test_heterogeneous_sm_counts_and_capabilities_share_agreed_partition():
    """Heterogeneous peers that can still share a valid partition agree on the
    exact same group sizes (using max SM count and SM100 cap when present)
    without running any collective inside _plan()."""
    # SM80 108-SM wants (5, 5, 5), SM90 132-SM wants (7, 8) at 15 local heads, 48 tiles.
    plan48 = _plan(rows=48 * 128, heads=30, world=2)
    assert _auto_pipeline_group_sizes(plan48, sm_count=108, capability=(8, 0)) == (
        5,
        5,
        5,
    )
    assert _auto_pipeline_group_sizes(plan48, sm_count=132, capability=(9, 0)) == (7, 8)

    outputs, states, init_gather_calls, _ = _run_heterogeneous_group_planning(
        rank_sms=(108, 132),
        rank_caps=((8, 0), (9, 0)),
        rows=48 * 128,
        heads=30,
    )
    assert init_gather_calls == 2
    for p1, p2 in outputs:
        assert p1 is not None and p1.group_sizes == (7, 8)
        assert p2 == p1
    assert all(st.plan_device_profile == (132, None) for st in states)

    # SM100 (148 SMs) vs SM90 (132 SMs) at 14 local heads, 290 tiles:
    # individually (4, 5, 5) vs (2,)*7; collectively agree on (4, 5, 5).
    plan_mixed = _plan(rows=290 * 128, heads=56, world=4)
    assert _auto_pipeline_group_sizes(plan_mixed, sm_count=148, capability=(10, 0)) == (
        4,
        5,
        5,
    )
    assert (
        _auto_pipeline_group_sizes(plan_mixed, sm_count=132, capability=(9, 0))
        == (2,) * 7
    )

    outputs_m, states_m, init_gather_calls_m, _ = _run_heterogeneous_group_planning(
        rank_sms=(148, 132, 132, 132),
        rank_caps=((10, 0), (9, 0), (9, 0), (9, 0)),
        rows=290 * 128,
        heads=56,
    )
    assert init_gather_calls_m == 4
    for p1, p2 in outputs_m:
        assert p1 is not None and p1.group_sizes == (4, 5, 5)
        assert p2 == p1
    assert all(st.plan_device_profile == (148, (10, 0)) for st in states_m)


def test_plan_device_profile_resets_and_never_runs_collectives_without_init():
    """reset() clears plan_device_profile and re-init repopulates it; _plan()
    never runs dist.all_gather_object whether group is None (local fallback)
    or group is set without an initialized profile (safe decline)."""
    states, gather_calls = _init_heterogeneous_states((114, 132), ((9, 0), (9, 0)))
    assert gather_calls == 2
    assert all(st.plan_device_profile == (132, (9, 0)) for st in states)

    for st in states:
        st.reset()
        assert st.plan_device_profile is None
        assert st.inited is False

    states, gather_calls_reinit = _init_heterogeneous_states(
        (148, 148), ((10, 0), (10, 0)), states=states
    )
    assert gather_calls_reinit == 2
    assert all(st.plan_device_profile == (148, (10, 0)) for st in states)

    q = torch.zeros(1, 24 * 128, 30, 64, dtype=torch.bfloat16)
    with (
        mock.patch.object(
            ipc_a2a_multi.dist,
            "all_gather_object",
            side_effect=AssertionError("must not run collective during _plan"),
        ),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=132),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=(9, 0)),
        mock.patch.object(IpcA2AMultiState, "_prebuild_group_copies"),
    ):
        # group is None -> local device query fallback, zero collectives.
        local_st = IpcA2AMultiState()
        local_st.world = 2
        plan = local_st._plan(q, q, q, (None, None, None), True, -1, False)
        assert plan is not None and plan.group_sizes == (7, 8)

        # group is set without an agreed profile -> safely declines, zero collectives.
        uninit_st = IpcA2AMultiState()
        uninit_st.world = 2
        uninit_st.rank = 0
        uninit_st.group = object()
        assert uninit_st._plan(q, q, q, (None, None, None), True, -1, False) is None
        assert uninit_st.pipelined_attention(q, q, q, lambda qg, kg, vg: qg, -1) is None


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


@pytest.mark.parametrize(
    "rows,heads,world,expected",
    [
        # MiniMax-H3 4x B300 (56 heads, world=4 -> 14 local -> 7x2 on FA4)
        (37760, 56, 4, (2,) * 7),
        # MiniMax-H3 2x B300 (56 heads, world=2 -> 28 local -> 7x4 on FA4)
        (37760, 56, 2, (4,) * 7),
        # Wan2.2 4x B300 cfg2-ulysses2 (40 heads, world=2 -> 20 local -> 5x4 on FA4)
        (75600, 40, 2, (4,) * 5),
        # Wan2.2 4x B300 ulysses4 (40 heads, world=4 -> 10 local -> 5x2 on FA4)
        (75600, 40, 4, (2,) * 5),
    ],
)
def test_sm103_auto_pipeline_preserves_fine_fa4_head_groups(
    rows, heads, world, expected
):
    plan = _plan(rows, heads, world)
    with (
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(ipc_a2a_multi, "_sm_count", return_value=148),
        mock.patch.object(ipc_a2a_multi, "_device_capability", return_value=(10, 3)),
    ):
        sizes = _auto_pipeline_group_sizes(plan)
    assert sizes == expected


@pytest.mark.parametrize("mode", ["plain", "fill", "fill_all", "attend_into"])
def test_per_peer_copy_streams_4_ranks_bitwise_exact_and_parallel_dag(mode: str):
    """Verify 4-rank per-peer input/output streams match sequential attention
    bit-for-bit, launch exactly 2 wait_peers per call, and route each peer's
    copies onto its own input and output stream."""
    world = 4
    batch = 1
    s_local = 4
    heads = (56, 56, 56)
    head_dim = 8
    group_sizes = (4, 5, 5)
    squeeze = mode in ("plain", "fill", "fill_all")

    torch.manual_seed(123)
    full = [
        torch.randn(batch, world * s_local, h, head_dim, dtype=torch.bfloat16)
        for h in heads
    ]
    global_out = _ref_attend(*full)

    plan = _PipelinePlan(
        batch=batch,
        s_local=s_local,
        heads=heads,
        head_dim=head_dim,
        replicated=(0, 0, 0),
        replicated_first=True,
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
    stream_logs: list[list[tuple]] = [[] for _ in range(world)]
    wait_counts = [0] * world
    tls = threading.local()

    def current_stream():
        stack = getattr(tls, "stream_stack", None)
        return stack[-1] if stack else tls.main_stream

    @contextlib.contextmanager
    def use_stream(stream):
        stack = getattr(tls, "stream_stack", None)
        if stack is None:
            stack = tls.stream_stack = []
        stack.append(stream)
        try:
            yield
        finally:
            stack.pop()

    def make_pool():
        from types import SimpleNamespace

        pool = SimpleNamespace()
        pool.sizes = (slots.in_total, slots.out_total, plan.groups)
        pool.inb = shared_inb
        pool.outb = shared_outb
        pool.fin = shared_fin
        pool.fout = shared_fout
        pool.inb_ptr = [t.data_ptr() for t in shared_inb]
        pool.outb_ptr = [t.data_ptr() for t in shared_outb]
        pool.fin_ptr = [t.data_ptr() for t in shared_fin]
        pool.fout_ptr = [t.data_ptr() for t in shared_fout]
        pool.calls = 0
        pool.groups_sent = 0
        pool.send = None
        return pool

    def worker(rank: int):
        try:
            log = stream_logs[rank]
            tls.main_stream = _FakeStream("main", log)
            tls.stream_stack = []
            st = IpcA2AMultiState()
            st.world = world
            st.rank = rank
            st.memops = _CpuMemOps()
            st.pipe_in_peers = [_FakeStream(f"in_p{i}", log) for i in range(world - 1)]
            st.pipe_in = st.pipe_in_peers[0]
            st.pipe_out_peers = [
                _FakeStream(f"out_p{i}", log) for i in range(world - 1)
            ]
            st.pipe_group_streams = [
                _FakeStream(f"group{g}", log) for g in range(plan.groups)
            ]
            st.pools[torch.bfloat16] = make_pool()
            st.slots[("pipeline", plan, torch.bfloat16)] = slots

            def wait_peers(flags_ptr, target, _code, rows=1):
                wait_counts[rank] += 1
                deadline = time.monotonic() + 5.0
                for row in range(rows):
                    for p in range(world):
                        if p == rank:
                            continue
                        addr = flags_ptr + 4 * (row * world + p)
                        while ctypes.c_int32.from_address(addr).value < target:
                            if time.monotonic() > deadline:
                                raise TimeoutError("wait_peers timeout")
                            time.sleep(0.0005)

            st.wait_peers = wait_peers
            st._plan = lambda *args, **kwargs: plan

            mine = [
                t[:, rank * s_local : (rank + 1) * s_local].contiguous() for t in full
            ]
            q_in, k_in, v_in = (t[0] for t in mine) if squeeze else mine

            def attend(qg, kg, vg):
                return _ref_attend(qg, kg, vg)

            kwargs = {}
            if mode == "fill":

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
        mock.patch.object(
            ipc_a2a_multi, "_serialize_group_attention", return_value=True
        ),
        mock.patch.object(torch.cuda, "current_stream", side_effect=current_stream),
        mock.patch.object(torch.cuda, "stream", side_effect=use_stream),
    ):
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"worker errors: {errors}"
    for rank in range(world):
        expected = global_out[:, rank * s_local : (rank + 1) * s_local]
        if squeeze:
            expected = expected[0]
        assert torch.equal(results[rank], expected), f"rank {rank} mismatch"
        expected_waits = 3 if mode == "attend_into" else 2
        assert wait_counts[rank] == expected_waits, (
            f"expected {expected_waits} wait_peers, got {wait_counts[rank]}"
        )
        log = stream_logs[rank]
        # Every peer stream did input & output copies and main drained all of them.
        for pi in range(world - 1):
            assert ("copy2d", f"in_p{pi}") in log
            assert ("copy2d", f"out_p{pi}") in log
            assert ("wait_stream", "main", f"in_p{pi}") in log
            assert ("wait_stream", "main", f"out_p{pi}") in log
        # Zero copy2d calls on group streams or main (all DtoD copies eliminated).
        for g in range(len(group_sizes)):
            assert ("copy2d", f"group{g}") not in log
        assert ("copy2d", "main") not in log
