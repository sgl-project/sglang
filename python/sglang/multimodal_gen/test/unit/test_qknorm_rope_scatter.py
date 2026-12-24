# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 2-wave QK-RMSNorm + RoPE scatter kernel and 3D attend_into Ulysses path."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    build_qknorm_rope_scatter_table,
    can_use_fused_qknorm_rope_scatter,
    fused_qknorm_rope_out_of_place,
    fused_qknorm_rope_scatter,
)
from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import _jit_qknorm_rope_module
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _minimax_h3_group_attend_into,
)

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA GPU required",
)


def test_scatter_capability_guards():
    assert not can_use_fused_qknorm_rope_scatter(
        64, 48, True, torch.bfloat16, torch.bfloat16, True, False
    )
    assert not can_use_fused_qknorm_rope_scatter(
        256, 128, True, torch.bfloat16, torch.bfloat16, True, False
    )
    assert not can_use_fused_qknorm_rope_scatter(
        128, 96, True, torch.bfloat16, torch.bfloat16, False, False
    )
    assert not can_use_fused_qknorm_rope_scatter(
        128, 88, True, torch.bfloat16, torch.bfloat16, True, False
    )
    assert not can_use_fused_qknorm_rope_scatter(
        128, 96, True, torch.float32, torch.float32, True, False
    )
    with patch(
        "sglang.kernels.ops.diffusion.rope.qknorm_rope_scatter_jit.current_arch"
    ) as mock_arch:
        mock_arch.return_value.cuda = None
        # Bypass @cache_once by probing an uncached rope_dim=64 config
        assert not can_use_fused_qknorm_rope_scatter(
            128, 64, True, torch.bfloat16, torch.bfloat16, True, False
        )


@requires_nvidia_cuda
def test_scatter_table_guards_and_cache():
    dev = torch.device("cuda:0")
    assert build_qknorm_rope_scatter_table([], device=dev) is None

    q_dst = torch.empty(16, 2, 128, dtype=torch.bfloat16, device=dev)
    k_dst = torch.empty(16, 2, 128, dtype=torch.bfloat16, device=dev)
    t1 = build_qknorm_rope_scatter_table([(0, 2, q_dst, k_dst)], device=dev)
    t2 = build_qknorm_rope_scatter_table([(0, 2, q_dst, k_dst)], device=dev)
    assert t1 is not None
    assert t1 is t2
    assert t1.shape == (4, 3)
    assert t1.dtype == torch.int64

    # Misaligned destination pointer (offset by 1 bf16 = 2 bytes) is rejected.
    flat = torch.empty(16 * 2 * 128 + 8, dtype=torch.bfloat16, device=dev)
    bad_q = flat[1 : 1 + 16 * 2 * 128].view(16, 2, 128)
    assert build_qknorm_rope_scatter_table([(0, 2, bad_q, k_dst)], device=dev) is None

    # Non-unit inner stride is rejected.
    non_unit = torch.empty(16, 2, 256, dtype=torch.bfloat16, device=dev)[..., ::2]
    assert (
        build_qknorm_rope_scatter_table([(0, 2, non_unit, k_dst)], device=dev) is None
    )


@requires_nvidia_cuda
@pytest.mark.parametrize(
    (
        "num_tokens",
        "num_heads",
        "rope_dim",
        "is_neox",
        "dtype",
        "cache_dtype",
        "round_norm",
        "id_dtype",
        "group_sizes",
        "world",
    ),
    [
        # Real MiniMax-H3 4-GPU Ulysses shape (7 groups x 2 heads x 4 ranks)
        (
            9440,
            56,
            96,
            True,
            torch.bfloat16,
            torch.bfloat16,
            True,
            torch.int64,
            (2,) * 7,
            4,
        ),
        # Real MiniMax-H3 2-GPU Ulysses shape with int32 positions
        (
            2048,
            56,
            96,
            True,
            torch.bfloat16,
            torch.bfloat16,
            True,
            torch.int32,
            (7, 7, 7, 7),
            2,
        ),
        # Non-uniform odd head counts + small odd token count (< num_workers fallback)
        (
            37,
            16,
            96,
            True,
            torch.float16,
            torch.float32,
            True,
            torch.int64,
            (3, 3, 2),
            2,
        ),
        # Full rotary dim 128 + interleaved non-NeoX
        (
            1024,
            32,
            128,
            False,
            torch.bfloat16,
            torch.float32,
            True,
            torch.int64,
            (4, 4),
            4,
        ),
        (
            512,
            16,
            128,
            False,
            torch.float16,
            torch.float32,
            False,
            torch.int32,
            (2, 2),
            4,
        ),
    ],
)
@torch.no_grad()
def test_fused_qknorm_rope_scatter_bit_exact(
    num_tokens: int,
    num_heads: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    round_norm: bool,
    id_dtype: torch.dtype,
    group_sizes: tuple[int, ...],
    world: int,
):
    head_dim = 128
    assert can_use_fused_qknorm_rope_scatter(
        head_dim, rope_dim, is_neox, dtype, cache_dtype, round_norm, False
    )
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    qkv = torch.randn(num_tokens, 3, num_heads, head_dim, dtype=dtype, device=dev)
    q, k, _ = qkv.unbind(dim=1)
    qw = torch.randn(head_dim, dtype=dtype, device=dev)
    kw = torch.randn(head_dim, dtype=dtype, device=dev)
    cos_sin = torch.randn(num_tokens + 64, rope_dim, dtype=cache_dtype, device=dev)
    pos = torch.randint(0, num_tokens + 64, (num_tokens,), dtype=id_dtype, device=dev)

    local_h = num_heads // world
    assert sum(group_sizes) == local_h

    ref_outs = []
    w0_blocks = []
    w1_blocks = []
    for g, hg in enumerate(group_sizes):
        g_off = sum(group_sizes[:g])
        for p in range(world):
            h0 = p * local_h + g_off
            rq = torch.empty(num_tokens, hg, head_dim, dtype=dtype, device=dev)
            rk = torch.empty(num_tokens, hg, head_dim, dtype=dtype, device=dev)
            fused_qknorm_rope_out_of_place(
                q[:, h0 : h0 + hg],
                k[:, h0 : h0 + hg],
                rq,
                rk,
                qw,
                kw,
                cos_sin,
                pos,
                is_neox=is_neox,
                eps=1e-6,
                head_dim=head_dim,
                rope_dim=rope_dim,
                round_norm_before_rope=round_norm,
            )
            sq = torch.empty_like(rq)
            sk = torch.empty_like(rk)
            ref_outs.append((rq, rk, sq, sk))
            (w0_blocks if g == 0 else w1_blocks).append((h0, hg, sq, sk))

    # Also verify against scalar one-row-per-warp oracle (half_warp=False) on full q, k.
    oracle_mod = _jit_qknorm_rope_module(
        head_dim,
        rope_dim,
        is_neox,
        dtype,
        cache_dtype,
        round_norm,
        False,
        False,
        True,
        False,
    )
    oq = torch.empty(num_tokens, num_heads, head_dim, dtype=dtype, device=dev)
    ok = torch.empty(num_tokens, num_heads, head_dim, dtype=dtype, device=dev)
    oracle_mod.qknorm_rope_out_of_place(q, k, oq, ok, qw, kw, cos_sin, pos, 1e-6)

    for wave_blocks in (w0_blocks, w1_blocks):
        if not wave_blocks:
            continue
        tbl = build_qknorm_rope_scatter_table(wave_blocks, device=dev)
        assert tbl is not None
        fused_qknorm_rope_scatter(
            q,
            k,
            tbl,
            qw,
            kw,
            cos_sin,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            head_dim=head_dim,
            rope_dim=rope_dim,
            round_norm_before_rope=round_norm,
        )

    torch.cuda.synchronize()
    for rq, rk, sq, sk in ref_outs:
        assert torch.equal(sq, rq)
        assert torch.equal(sk, rk)

    # Check scalar oracle parity on every scattered head.
    for wave_blocks in (w0_blocks, w1_blocks):
        for h0, hg, sq, sk in wave_blocks:
            assert torch.equal(sq, oq[:, h0 : h0 + hg])
            assert torch.equal(sk, ok[:, h0 : h0 + hg])


@requires_nvidia_cuda
@torch.no_grad()
def test_fused_qknorm_rope_scatter_cuda_graph():
    dev = torch.device("cuda:0")
    S, H, D, R = 1024, 16, 128, 96
    qkv = torch.randn(S, 3, H, D, dtype=torch.bfloat16, device=dev)
    q, k, _ = qkv.unbind(dim=1)
    qw = torch.randn(D, dtype=torch.bfloat16, device=dev)
    kw = torch.randn(D, dtype=torch.bfloat16, device=dev)
    cos_sin = torch.randn(S + 32, R, dtype=torch.bfloat16, device=dev)
    pos = torch.arange(S, dtype=torch.int64, device=dev)

    blocks = [
        (
            h0,
            4,
            torch.empty(S, 4, D, dtype=torch.bfloat16, device=dev),
            torch.empty(S, 4, D, dtype=torch.bfloat16, device=dev),
        )
        for h0 in range(0, H, 4)
    ]
    tbl = build_qknorm_rope_scatter_table(blocks, device=dev)
    assert tbl is not None

    fused_qknorm_rope_scatter(
        q,
        k,
        tbl,
        qw,
        kw,
        cos_sin,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=D,
        rope_dim=R,
        round_norm_before_rope=True,
    )
    eager = [(qd.clone(), kd.clone()) for _, _, qd, kd in blocks]
    for _, _, qd, kd in blocks:
        qd.zero_()
        kd.zero_()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_qknorm_rope_scatter(
            q,
            k,
            tbl,
            qw,
            kw,
            cos_sin,
            pos,
            is_neox=True,
            eps=1e-6,
            head_dim=D,
            rope_dim=R,
            round_norm_before_rope=True,
        )
    g.replay()
    torch.cuda.synchronize()
    for (eq, ek), (_, _, gq, gk) in zip(eager, blocks):
        assert torch.equal(gq, eq)
        assert torch.equal(gk, ek)


def test_minimax_h3_group_attend_into_guards():
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
        DynamicCudnnSDPAImpl,
    )

    class FakeDynamicFA4(DynamicCudnnSDPAImpl):
        def __init__(self):
            self.calls = []

        def forward_into(self, q, k, v, out, attn_metadata=None):
            self.calls.append((q.shape, out is not None))
            if out is not None:
                out.copy_(v)
            return True

    impl = FakeDynamicFA4()
    # Multi-segment non-pad-only-tail returns None
    assert (
        _minimax_h3_group_attend_into(
            impl, cu_seqlens_host=(0, 20, 40, 64), max_seqlen=20
        )
        is None
    )
    # Missing sparse mask returns None
    assert (
        _minimax_h3_group_attend_into(
            impl,
            cu_seqlens_host=(0, 60, 64),
            max_seqlen=60,
            first_segment_sparse_query_block_mask=None,
        )
        is None
    )
    # Valid single active segment + trailing padding probes and executes on [:used]
    fn = _minimax_h3_group_attend_into(impl, cu_seqlens_host=(0, 60, 64), max_seqlen=60)
    assert fn is not None
    q = torch.randn(1, 64, 2, 16)
    k = torch.randn(1, 64, 2, 16)
    v = torch.randn(1, 64, 2, 16)
    assert fn(q, k, v, None) is True
    out = torch.zeros_like(q)
    assert fn(q, k, v, out) is True
    assert torch.equal(out[:, :60], v[:, :60])
    assert torch.equal(out[:, 60:], torch.zeros(1, 4, 2, 16))
    assert impl.calls == [((1, 60, 2, 16), False), ((1, 60, 2, 16), True)]


def test_ipc_a2a_3d_fill_blocks_attend_into_zero_tail():
    """Verify 3D squeeze=True with 2-wave fill_blocks, attend_into, and zero_tail_from."""

    # Confirm existing 4D non-uniform modes stay unaffected, then exercise 3D directly.
    import threading
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi as mod,
    )

    world, s_local, heads, head_dim, groups = 4, 8, 16, 8, 2
    used = world * s_local - 3  # 29 live tokens + 3 trailing alignment rows
    torch.manual_seed(17)
    q_full = torch.randn(world * s_local, heads, head_dim, dtype=torch.float32)
    k_full = torch.randn(world * s_local, heads, head_dim, dtype=torch.float32)
    v_full = torch.randn(world * s_local, heads, head_dim, dtype=torch.float32)

    # Reference: attention = (q + k + v) on [:used], zeros on [used:]
    ref_full = torch.zeros_like(q_full)
    ref_full[:used] = q_full[:used] + k_full[:used] + v_full[:used]

    # Reuse the CPU multi-rank fake transport from test_ulysses_nonuniform_head_groups
    from sglang.multimodal_gen.test.unit.test_ulysses_nonuniform_head_groups import (
        _CpuMemOps,
        _FakeStream,
    )

    q0 = q_full[:s_local]
    dummy_state = mod.IpcA2AMultiState()
    dummy_state.world = world
    dummy_state.rank = 0
    plan = dummy_state._plan(
        q0[None], q0[None], q0[None], (None, None, None), True, groups, True
    )
    slots = mod._PipelineSlots(plan, torch.float32)
    shared_inb = [
        torch.zeros(slots.in_total, dtype=torch.float32) for _ in range(world)
    ]
    shared_outb = [
        torch.zeros(slots.out_total, dtype=torch.float32) for _ in range(world)
    ]
    shared_fin = [torch.zeros(world, dtype=torch.int32) for _ in range(world)]
    shared_fout = [torch.zeros(groups * world, dtype=torch.int32) for _ in range(world)]

    import ctypes
    import time

    memops = _CpuMemOps()
    outputs = [None] * world
    wave_counts = [0] * world
    into_calls = [0] * world
    errors = []

    def _cpu_wait_peers(ptr, target, world_sz, rank, rows=1):
        deadline = time.monotonic() + 5.0
        for row in range(rows):
            for p in range(world_sz):
                if p == rank:
                    continue
                addr = ptr + 4 * (row * world_sz + p)
                while ctypes.c_int32.from_address(addr).value < target:
                    if time.monotonic() > deadline:
                        raise TimeoutError("wait_peers timeout")
                    time.sleep(0.0005)

    def worker(rank: int):
        try:
            st = mod.IpcA2AMultiState()
            st.world = world
            st.rank = rank
            st.memops = memops
            st.pipe_in = _FakeStream()
            st.pipe_group_streams = [_FakeStream() for _ in range(groups)]
            st.wait_peers = lambda ptr, target, timeout, rows=1: _cpu_wait_peers(
                ptr, target, world, rank, rows
            )
            pool = SimpleNamespace(
                sizes=(slots.in_total, slots.out_total, groups),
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
                scatter_tables={},
            )
            st.pools[torch.float32] = pool
            q_r = q_full[rank * s_local : (rank + 1) * s_local]
            k_r = k_full[rank * s_local : (rank + 1) * s_local]
            v_r = v_full[rank * s_local : (rank + 1) * s_local]

            def fill_blocks(blocks, table_cache, cache_key):
                wave_counts[rank] += 1
                if cache_key not in table_cache:
                    table_cache[cache_key] = blocks
                for h0, hc, qd, kd in table_cache[cache_key]:
                    qd.copy_(q_r[:, h0 : h0 + hc])
                    kd.copy_(k_r[:, h0 : h0 + hc])

            def attend_into(qg, kg, vg, out):
                if out is None:
                    return True
                into_calls[rank] += 1
                out[:, :used].copy_(qg[:, :used] + kg[:, :used] + vg[:, :used])
                return True

            def attend_unused(*args):
                raise AssertionError(
                    "fallback attend must not be invoked when into=True"
                )

            # Run 2 iterations to verify table_cache hits on call #2!
            for _ in range(2):
                out_r = st.pipelined_attention(
                    q_r,
                    k_r,
                    v_r,
                    attend_unused,
                    groups,
                    fill_blocks=fill_blocks,
                    attend_into=attend_into,
                    zero_tail_from=used,
                )
            outputs[rank] = out_r
        except BaseException as exc:
            errors.append(exc)

    from contextlib import nullcontext

    with (
        patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        patch.object(torch.cuda, "stream", side_effect=lambda s: nullcontext()),
        patch.object(
            mod, "copy_head_groups", side_effect=lambda src, dst: dst.copy_(src)
        ),
        patch.object(mod, "_serialize_group_attention", return_value=False),
    ):
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"Worker failed: {errors[0]!r}"
    for r in range(world):
        assert wave_counts[r] == 4  # 2 waves x 2 calls
        assert into_calls[r] == 2 * groups
        expected = ref_full[r * s_local : (r + 1) * s_local]
        assert outputs[r].shape == expected.shape
        assert torch.equal(outputs[r], expected)
