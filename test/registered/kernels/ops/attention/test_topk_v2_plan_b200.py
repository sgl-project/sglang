"""Top-k v2 plan and transforms under the Blackwell wave admission policy (sm_100, sm_103)."""

from __future__ import annotations

import random
import subprocess
import sys

import pytest
import test_topk_v2
import torch
from test_topk_v2 import (
    _assert_smallest_index_ties,
    _assert_topk_values,
    _invert,
    _make_page_table,
)

from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_kpool_v2,
    topk_transform_paged_v2,
    topk_v2_plan_is_written,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

PAGE_SIZE = 64
TOPK = 512
NONE = 0xFFFFFFFF  # cluster_threshold when no row goes to the pool


def _has_b200_policy() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    from sglang.kernels.jit.utils.arch import _jit_cuda_version
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    if _jit_cuda_version() < (12, 9):
        return False
    try:
        return get_max_active_clusters(cluster_size=8, occupancy=2) > 0
    except NoSchedulableClustersError:
        return False


requires_b200 = pytest.mark.skipif(
    not _has_b200_policy(),
    reason="the wave policy needs sm_100 or sm_103 with a C8 cluster pool",
)


def _mix(batch: int, *groups: tuple[int, int], rest: int = 4096) -> list[int]:
    lens = [n for count, n in groups for _ in range(count)]
    return lens + [rest] * (batch - len(lens))


def _plan(lens, static_threshold=-1):
    lens = list(lens)
    random.Random(len(lens)).shuffle(lens)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    plan = plan_topk_v2(seq_lens, static_threshold).cpu()
    threshold, count = int(plan[0, 0]) & NONE, int(plan[0, 1])
    items = list(map(tuple, plan[1 : 1 + count].tolist()))
    return lens, (threshold, count), items


@pytest.mark.parametrize(
    "static_threshold,expected",
    [(0, (32768, 16)), (50000, (50000, 16)), (200000, (200000, 0))],
)
def test_plan_static_threshold(static_threshold: int, expected) -> None:
    lens = _mix(64, (16, 65536), rest=8192)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    if not topk_v2_plan_is_written(seq_lens):
        pytest.skip("this device writes no plan")
    lens, header, items = _plan(lens, static_threshold)
    assert header == expected
    assert sorted(items) == [(i, n) for i, n in enumerate(lens) if n > expected[0]]


# Lengths per batch that move rows between Streaming and the pool: empty, partial
# and full pools, the default-table fallback, and wave-only admission.
GRAPH_SETS = {
    64: [
        _mix(64),
        _mix(64, (1, 262144)),
        _mix(64, (16, 65536), rest=8192),
        _mix(64, (16, 65536), rest=32768),
        _mix(64, (40, 131072), rest=32768),
        _mix(64, (64, 262144)),
        [1, 511, 512, 513] * 16,
    ],
    128: [
        _mix(128),
        _mix(128, (1, 262144)),
        _mix(128, (16, 65536), rest=8192),
        _mix(128, (16, 65536), rest=32768),
        _mix(128, (40, 131072), rest=32768),
        _mix(128, (128, 262144)),
        [1, 511, 512, 513] * 32,
    ],
}


def _capture(seq_lens, plan, step):
    def run():
        plan_topk_v2(seq_lens, out=plan)
        # A plain kernel between the plan and the transform, whose PDL prologue reads the plan.
        step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    return graph


@requires_b200
@pytest.mark.parametrize("topk", [512, 2048])  # DSV4 C4, DSA
@pytest.mark.parametrize("batch", [64, 128])
@torch.inference_mode()
def test_b200_plan_graph_replay(batch: int, topk: int) -> None:
    """One graph replays plans that move rows between Streaming and the pool."""
    sets = GRAPH_SETS[batch]
    width = max(max(lens) for lens in sets)
    num_pages = width // PAGE_SIZE
    torch.manual_seed(batch)
    scores = torch.empty(batch, width, device="cuda")
    page_table, inv = _make_page_table(batch, num_pages, "perm", "cuda", per_row=True)
    seq_lens = torch.empty(batch, dtype=torch.int32, device="cuda")
    out = torch.empty(batch, topk, dtype=torch.int32, device="cuda")
    seq_lens.copy_(torch.tensor(sets[0], dtype=torch.int32))
    plan = plan_topk_v2(seq_lens)

    def step():
        out.fill_(-7)
        topk_transform_paged_v2(scores, seq_lens, page_table, out, PAGE_SIZE, plan)

    scores.normal_()
    graph = _capture(seq_lens, plan, step)
    order = list(range(len(sets))) + [3, 0, 5, 1, 6, 2, 4, 5, 3]
    pool_sizes = set()
    for i in order:
        lens = sets[i]
        scores.normal_()
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        graph.replay()
        pool_sizes.add(int(plan[0, 1]))
        out_cpu, scores_cpu = out.cpu().tolist(), scores.cpu()
        for row, length in enumerate(lens):
            raw = torch.tensor(_invert(out_cpu[row], inv[row]))
            _assert_topk_values(scores_cpu[row, :length], raw, min(topk, length))
    assert 0 in pool_sizes and len(pool_sizes) > 2, pool_sizes


@requires_b200
@torch.inference_mode()
def test_b200_plan_graph_replay_cutoff_ties() -> None:
    """Mode 2 resolves ties at the cut by smallest index both in the pool and
    when the same rows stream."""
    batch, num_ties = 64, 100
    # The 16 long rows go to the pool beside 8192-column rows, and stream beside
    # 32768-column ones.
    sets = [
        (_mix(batch, (16, 65536), rest=8192), True),
        (_mix(batch, (16, 65536), rest=32768), False),
    ]
    width = 65536
    g = torch.Generator(device="cuda").manual_seed(0)
    scores = torch.randn(batch, width, generator=g, device="cuda")
    seq_lens = torch.empty(batch, dtype=torch.int32, device="cuda")
    out = torch.empty(batch, TOPK, dtype=torch.int32, device="cuda")
    data = []
    for lens, pooled in sets:
        tied = scores.clone()
        for row, length in enumerate(lens):
            cut = tied[row, :length].topk(TOPK - num_ties // 2).values[-1]
            pos = torch.randperm(length, generator=g, device="cuda")[:num_ties]
            tied[row, pos] = cut
        data.append((lens, pooled, tied))
    seq_lens.copy_(torch.tensor(sets[0][0], dtype=torch.int32))
    plan = plan_topk_v2(seq_lens)

    def step():
        out.fill_(-7)
        topk_transform_paged_v2(
            scores, seq_lens, None, out, PAGE_SIZE, plan, deterministic=True
        )

    scores.copy_(data[0][2])
    graph = _capture(seq_lens, plan, step)
    for lens, pooled, tied in [data[0], data[1], data[0], data[1]]:
        scores.copy_(tied)
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        graph.replay()
        assert (int(plan[0, 1]) > 0) == pooled
        our_raw = [[v for v in row if v != -1] for row in out.cpu().tolist()]
        _assert_smallest_index_ties(tied.cpu(), our_raw, batch, lens, TOPK)


@requires_b200
@torch.inference_mode()
def test_b200_admission_kpool_matches_streaming() -> None:
    """GLM k-pool decode reads the same plan over pool lengths: the rows the wave
    admission pools select the same slots as when every row streams."""
    batch, pool_size, group_topk = 64, 4, 512
    lens = _mix(batch, (16, 65536), rest=8192)
    width = max(lens)
    g = torch.Generator(device="cuda").manual_seed(0)
    scores = torch.randn(batch, width, generator=g, device="cuda")
    pool_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    token_lens = pool_lens * pool_size + 1  # a one-token tail past the last pool
    num_pages = (width * pool_size + PAGE_SIZE - 1) // PAGE_SIZE + 1
    page_table = torch.stack(
        [torch.randperm(num_pages, generator=g, device="cuda") for _ in range(batch)]
    ).int()
    outs = []
    for static_threshold, pooled in ((-1, True), (2**31 - 1, False)):
        plan = plan_topk_v2(pool_lens, static_threshold)
        torch.cuda.synchronize()
        assert (int(plan[0, 1]) > 0) == pooled
        out = torch.full(
            (batch, group_topk * pool_size + pool_size - 1), -7, dtype=torch.int32
        ).cuda()
        topk_transform_kpool_v2(
            scores,
            pool_lens,
            out,
            pool_size,
            plan,
            token_seq_lens=token_lens,
            page_table=page_table,
            page_size=PAGE_SIZE,
        )
        outs.append(out.sort(dim=1).values.cpu())
    assert (outs[0] != -7).all()
    assert torch.equal(outs[0], outs[1])


@requires_b200
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_b200_topk_modes(mode: int) -> None:
    """test_topk_v2's mode check on sm_100 and sm_103: the Blackwell small-batch cluster floor
    and the wave admission (64 x 131072) in every top-k mode."""
    with envs.SGLANG_TOPK_V2_MODE.override(mode):
        proc = subprocess.run(
            [sys.executable, test_topk_v2.__file__, "--mode-check"],
            capture_output=True,
            text=True,
            timeout=1800,
        )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-8000:]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
