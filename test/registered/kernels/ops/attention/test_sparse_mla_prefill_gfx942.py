"""The gfx942 sparse MLA prefill kernel against an FP32 reference and the Triton path."""

import sys

import pytest
import torch

import sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx942 as fly
import sglang.kernels.ops.attention.dsa.triton_sparse_mla as tsm
from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

_GFX942 = is_hip() and current_arch().hip.gcn_arch == "gfx942"
pytestmark = pytest.mark.skipif(not _GFX942, reason="gfx942 only")

SCALE = 0.05
TOPK = 2048


# Rows at the end of a context of ctx keys; each picks TOPK of the keys up to its own.
def _inputs(rows, ctx, heads=16, pool=None, base=0):
    gen = torch.Generator("cuda").manual_seed(rows + ctx + heads)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda").to(torch.bfloat16)

    kv = torch.zeros(pool or ctx, 1, 576, device="cuda", dtype=torch.bfloat16)
    kv[base : base + ctx] = rand(ctx, 1, 576)
    noise = torch.rand(rows, ctx, generator=gen, device="cuda")
    seen = torch.arange(ctx - rows + 1, ctx + 1, device="cuda")[:, None]
    noise.masked_fill_(torch.arange(ctx, device="cuda")[None] >= seen, -1.0)
    val, pick = noise.topk(min(TOPK, ctx), dim=1)
    pick = torch.where(val < 0, 1 << 30, pick).sort(dim=1)[0].to(torch.int32)
    idx = torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device="cuda")
    idx[:, 0, : pick.shape[1]] = torch.where(pick == 1 << 30, -1, pick + base)
    return rand(rows, heads, 512), rand(rows, heads, 64), kv, idx


def _reference(q, r, kv, idx, some):
    idx = idx[some, 0]
    keys = kv[idx.clamp(min=0).long(), 0].float()
    s = torch.einsum("thd,tkd->thk", torch.cat([q, r], -1)[some].float(), keys)
    s = (s * SCALE).masked_fill((idx < 0)[:, None], float("-inf"))
    p = torch.softmax(s, -1).nan_to_num(0.0)
    return torch.einsum("thk,tkd->thd", p, keys[..., :512])


def _check(out, args):
    rows = args[0].shape[0]
    some = torch.tensor([0, 1, 7, rows // 2, rows - 2, rows - 1], device="cuda")
    ref = _reference(*args, some)
    assert out.shape == (1, *args[0].shape) and out.dtype == torch.bfloat16
    assert out.isfinite().all()
    # The Triton kernel's own error on these inputs is up to 0.6% of a row's largest value.
    limit = 0.015 * ref.abs().amax(-1, keepdim=True) + 1e-3
    assert ((out[0, some].float() - ref).abs() <= limit).all()


@pytest.mark.parametrize(
    "rows, ctx, heads",
    [
        (256, 1024, 16),
        (1217, 8192, 16),
        (4096, 4096, 16),
        (2048, 16384, 8),
        (300, 4096, 12),
    ],
)
def test_matches_reference(rows, ctx, heads):
    args = _inputs(rows, ctx, heads)
    assert fly.supports_sparse_mla_prefill_gfx942(*args, 512)
    _check(fly.sparse_mla_prefill_gfx942(*args, SCALE), args)


def test_short_context_stops_at_its_last_key():
    args = _inputs(512, 1000)
    whole = fly.sparse_mla_prefill_gfx942(*args, SCALE)
    short = fly.sparse_mla_prefill_gfx942(*args, SCALE, max_topk_length=1000)
    assert torch.equal(whole, short)


def test_row_without_keys_is_zero_and_rows_do_not_depend_on_the_batch():
    q, r, kv, idx = _inputs(600, 8192)
    idx[5] = -1
    out = fly.sparse_mla_prefill_gfx942(q, r, kv, idx, SCALE)
    assert (out[0, 5] == 0).all()
    part = fly.sparse_mla_prefill_gfx942(q[:301], r[:301], kv, idx[:301], SCALE)
    assert torch.equal(out[:, :301], part)


@pytest.mark.parametrize("rows, ctx, heads", [(1024, 1024, 16), (1217, 8192, 12)])
def test_two_banks_share_one_softmax(rows, ctx, heads):
    q, r, kv, idx = _inputs(rows, ctx, heads)
    kv_b = _inputs(1, ctx, heads)[2].flip(0)
    last = torch.arange(ctx - rows, ctx, device="cuda", dtype=torch.int32)[:, None]
    idx_b = last - torch.arange(128, device="cuda", dtype=torch.int32)
    idx_b = torch.where(idx_b < 0, -1, idx_b)
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    valid[5] = False
    q[5] = torch.nan  # what a padding row holds is undefined

    def run(n):
        return fly.sparse_mla_prefill_gfx942(
            *(q[:n], r[:n], kv, idx[:n], SCALE),
            kv_b=kv_b,
            indices_b=idx_b[:n],
            valid_rows=valid[:n],
        )

    out = run(rows)
    # the same keys as one bank of twice the pool
    both = torch.where(idx_b < 0, -1, idx_b + ctx)[:, None]
    _check(out, (q, r, torch.cat([kv, kv_b]), torch.cat([idx, both], -1)))
    assert (out[0, 5] == 0).all()
    assert torch.equal(out[:, :300], run(300))


def test_query_views_and_a_pool_over_4_gib():
    base = 3_800_000  # rows of 1152 bytes
    q, r, kv, idx = _inputs(256, 4096, pool=base + 4096, base=base)
    joined = torch.cat([q, r], -1)
    args = joined[..., :512], joined[..., 512:], kv, idx
    assert fly.supports_sparse_mla_prefill_gfx942(*args, 512)
    _check(fly.sparse_mla_prefill_gfx942(*args, SCALE), args)


def test_replays_from_a_graph():
    q, r, kv, idx = _inputs(256, 4096)
    fly.sparse_mla_prefill_gfx942(q, r, kv, idx, SCALE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fly.sparse_mla_prefill_gfx942(q, r, kv, idx, SCALE)
    q.copy_(q.flip(0))
    graph.replay()
    _check(out, (q, r, kv, idx))


def test_entry_point_routes_prefill_only(monkeypatch):
    calls = []
    real = fly.sparse_mla_prefill_gfx942
    monkeypatch.setattr(
        fly,
        "sparse_mla_prefill_gfx942",
        lambda *a, **k: calls.append(a[0].shape[0]) or real(*a, **k),
    )
    for rows in (fly.MIN_ROWS - 1, fly.MIN_ROWS):
        args = _inputs(rows, 4096)
        _check(tsm.triton_sparse_mla_fwd(*args, SCALE), args)
    args = _inputs(fly.MIN_ROWS, 4096)
    _, lse = tsm.triton_sparse_mla_fwd(*args, SCALE, return_lse=True)
    assert lse.isfinite().all()
    fp8 = args[2].to(torch.float8_e4m3fnuz)
    assert not fly.supports_sparse_mla_prefill_gfx942(*args[:2], fp8, args[3], 512)
    assert calls == [fly.MIN_ROWS]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
