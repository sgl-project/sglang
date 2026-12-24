"""Top-k v2 plan routing under the B200 admission policy (sm_100, 33 C8 clusters)."""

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
NUM_CLUSTERS = 33  # the B200 C8 pool
DEFAULT_THRESHOLD = 122880  # the smallest threshold of the default table


def _has_b200_policy() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        return False
    from sglang.kernels.jit.utils.arch import _jit_cuda_version
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    if _jit_cuda_version() < (12, 9):
        return False
    try:
        return get_max_active_clusters(cluster_size=8, occupancy=2) == 33
    except NoSchedulableClustersError:
        return False


requires_b200 = pytest.mark.skipif(
    not _has_b200_policy(), reason="the B200 policy needs sm_100 with 33 C8 clusters"
)


def _held_out_b96_0() -> list[int]:
    """Mix #0 of the tuning suite's held-out B96 set."""
    rng = random.Random(1096)
    frac = rng.choice((0.05, 0.1, 0.25, 0.4, 0.6, 0.8))
    lens = [
        (
            int(32768 * 8 ** rng.random())
            if rng.random() < frac
            else int(1024 * 32 ** rng.random())
        )
        for _ in range(96)
    ]
    # 82 rows stream above 16384 columns, so its B200 choice (90112, 34 rows) is rejected.
    assert [sum(n > t for n in lens) for t in (16384, 90112, 122880)] == [82, 34, 25]
    return lens


def _mix(batch: int, *groups: tuple[int, int], rest: int = 4096) -> list[int]:
    lens = [n for count, n in groups for _ in range(count)]
    return lens + [rest] * (batch - len(lens))


# (lengths, expected (cluster_threshold, pool size))
ROUTING_CASES = {
    "b96_held_out_0": (_held_out_b96_0(), (122880, 25)),
    "b64_16x65536_rest_16384": (_mix(64, (16, 65536), rest=16384), (32768, 16)),
    "b64_one_streaming_16385": (
        _mix(64, (16, 65536), (1, 16385), rest=16384),
        (122880, 0),
    ),
    "b96_34x131072_rest_32768": (_mix(96, (34, 131072), rest=32768), (122880, 34)),
    "b64_32x32769": (_mix(64, (32, 32769)), (32768, 32)),
    "b64_33x32769": (_mix(64, (33, 32769)), (122880, 0)),
    "b64_32x32768": (_mix(64, (32, 32768)), (122880, 0)),
    "b64_34x49153": (_mix(64, (34, 49153)), (49152, 34)),
    "b64_35x65536": (_mix(64, (35, 65536)), (65535, 35)),
    "b64_48x65536": (_mix(64, (48, 65536)), (65535, 48)),
    "b64_49x65536": (_mix(64, (49, 65536)), (122880, 0)),
    "b64_48x65535": (_mix(64, (48, 65535)), (122880, 0)),
    "b64_64x90113": (_mix(64, (64, 90113)), (90112, 64)),
    "b96_66x163841": (_mix(96, (66, 163841)), (163840, 66)),
    "b128_100x229377": (_mix(128, (100, 229377)), (229376, 100)),
    "b128_128x262144": (_mix(128, (128, 262144)), (229376, 128)),
    "b129_100x229377": (_mix(129, (100, 229377)), (NONE, 0)),
    "b63_16x65536": (_mix(63, (16, 65536)), (122880, 0)),
    "b128_16x65536": (_mix(128, (16, 65536)), (32768, 16)),
    "b129_16x65536": (_mix(129, (16, 65536)), (122880, 0)),
    # At the default thresholds the B200 caps only admit more long rows, even
    # while a row wider than 16384 streams.
    "b128_100x229377_one_streaming_20000": (
        _mix(128, (100, 229377), (1, 20000)),
        (229376, 100),
    ),
    "b96_40x131072_30x100000": (_mix(96, (40, 131072), (30, 100000)), (122880, 40)),
    # The B200 walk passes over 122880 (no cap of its own): the smaller default
    # threshold stands, and no more rows past it than the default admits.
    "b128_64x131072_30x100000": (
        _mix(128, (64, 131072), (30, 100000)),
        (163840, 0),
    ),
    "b128_56x131072": (_mix(128, (56, 131072)), (90112, 56)),
    "b128_65x131072": (_mix(128, (65, 131072)), (163840, 0)),
    # A pool of more items than clusters, with long rows among the medium ones.
    "b96_1x262144_47x65537": (
        _mix(96, (1, 262144), (47, 65537), rest=1000),
        (65535, 48),
    ),
    "b96_8x262144_40x65537": (
        _mix(96, (8, 262144), (40, 65537), rest=1000),
        (65535, 48),
    ),
    "b96_1x262144_33x65537": (
        _mix(96, (1, 262144), (33, 65537), rest=1000),
        (49152, 34),
    ),
    "b128_20x262144_44x90113": (_mix(128, (20, 262144), (44, 90113)), (90112, 64)),
    # No row past the walk's lowest threshold: the plan writes an empty pool.
    "b64_all_8192": (_mix(64, rest=8192), (32768, 0)),
    "b256_all_8192": (_mix(256, rest=8192), (122880, 0)),
}


def _plan(lens, static_threshold=-1):
    lens = list(lens)
    random.Random(len(lens)).shuffle(lens)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    plan = plan_topk_v2(seq_lens, static_threshold).cpu()
    threshold, count = int(plan[0, 0]) & NONE, int(plan[0, 1])
    items = list(map(tuple, plan[1 : 1 + count].tolist()))
    return lens, (threshold, count), items


def _pool_list(lens, threshold):
    # Past one wave the long rows take the last items of the light clusters.
    items = [(i, n) for i, n in enumerate(lens) if n > threshold]
    if len(items) <= NUM_CLUSTERS:
        return items
    long = [item for item in items if item[1] > DEFAULT_THRESHOLD]
    medium = [item for item in items if item[1] <= DEFAULT_THRESHOLD]
    first_light = (len(items) - 1) % NUM_CLUSTERS + 1
    first_long = min(
        max(first_light, NUM_CLUSTERS - min(len(long), NUM_CLUSTERS)), len(medium)
    )
    return medium[:first_long] + long + medium[first_long:]


def _assert_plan(lens, static_threshold, expected) -> None:
    lens, header, items = _plan(lens, static_threshold)
    assert header == expected
    assert items == _pool_list(lens, expected[0])


@requires_b200
def test_b200_plan_long_rows_run_alone() -> None:
    """Cluster c runs items N-1-c, N-1-c-33, ...: past one wave every long row
    lands on a cluster that runs no other item, the lowest such clusters first."""
    for count in (1, 8, 18):
        lens, (_, num_items), items = _plan(
            _mix(96, (count, 262144), (48 - count, 65537), rest=1000)
        )
        assert num_items == 48
        clusters = [(num_items - 1 - i) % NUM_CLUSTERS for i in range(len(items))]
        long = [c for c, (_, n) in zip(clusters, items) if n > DEFAULT_THRESHOLD]
        assert all(clusters.count(c) == 1 for c in long), count
        assert sorted(long) == list(
            range(num_items - NUM_CLUSTERS, num_items - NUM_CLUSTERS + count)
        )


@requires_b200
def test_b200_plan_long_rows_past_the_light_clusters() -> None:
    """20 long rows, 2 light clusters: no two long rows share a cluster."""
    lens, (_, num_items), items = _plan(_mix(128, (20, 262144), (44, 90113)))
    assert num_items == 64
    clusters = [(num_items - 1 - i) % NUM_CLUSTERS for i in range(num_items)]
    long = [c for c, (_, n) in zip(clusters, items) if n > DEFAULT_THRESHOLD]
    assert len(long) == len(set(long)) == 20
    light = [c for c in set(clusters) if clusters.count(c) == 1]
    assert len(light) == 2 and set(light) <= set(long)


@requires_b200
@pytest.mark.parametrize("name", ROUTING_CASES)
def test_b200_plan_routing(name: str) -> None:
    lens, expected = ROUTING_CASES[name]
    _assert_plan(lens, -1, expected)


@pytest.mark.parametrize(
    "static_threshold,expected",
    [(0, (32768, 16)), (50000, (50000, 16)), (200000, (200000, 0))],
)
def test_plan_static_threshold(static_threshold: int, expected) -> None:
    lens = _mix(64, (16, 65536), rest=8192)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    if not topk_v2_plan_is_written(seq_lens):
        pytest.skip("this device writes no plan")
    _assert_plan(lens, static_threshold, expected)


# (lengths, expected header) per batch: empty, partial and full pools, the
# default-table fallback, and B200-only admission.
GRAPH_SETS = {
    64: [
        (_mix(64), (32768, 0)),
        (_mix(64, (1, 262144)), (32768, 1)),
        (_mix(64, (16, 65536), rest=8192), (32768, 16)),
        (_mix(64, (16, 65536), rest=32768), (122880, 0)),
        (_mix(64, (40, 131072), rest=32768), (122880, 40)),
        (_mix(64, (64, 262144)), (90112, 64)),
        ([1, 511, 512, 513] * 16, (32768, 0)),
    ],
    128: [
        (_mix(128), (32768, 0)),
        (_mix(128, (1, 262144)), (32768, 1)),
        (_mix(128, (16, 65536), rest=8192), (32768, 16)),
        (_mix(128, (16, 65536), rest=32768), (122880, 0)),
        (_mix(128, (40, 131072), rest=32768), (122880, 40)),
        (_mix(128, (128, 262144)), (229376, 128)),
        ([1, 511, 512, 513] * 32, (32768, 0)),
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
    width = max(max(lens) for lens, _ in sets)
    num_pages = width // PAGE_SIZE
    torch.manual_seed(batch)
    scores = torch.empty(batch, width, device="cuda")
    page_table, inv = _make_page_table(batch, num_pages, "perm", "cuda", per_row=True)
    seq_lens = torch.empty(batch, dtype=torch.int32, device="cuda")
    out = torch.empty(batch, topk, dtype=torch.int32, device="cuda")
    seq_lens.copy_(torch.tensor(sets[0][0], dtype=torch.int32))
    plan = plan_topk_v2(seq_lens)

    def step():
        out.fill_(-7)
        topk_transform_paged_v2(scores, seq_lens, page_table, out, PAGE_SIZE, plan)

    scores.normal_()
    graph = _capture(seq_lens, plan, step)
    order = list(range(len(sets))) + [3, 0, 5, 1, 6, 2, 4, 5, 3]
    for i in order:
        lens, expected = sets[i]
        scores.normal_()
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        graph.replay()
        header = plan[0].tolist()
        assert (header[0] & NONE, header[1]) == expected, i
        out_cpu, scores_cpu = out.cpu().tolist(), scores.cpu()
        for row, length in enumerate(lens):
            raw = torch.tensor(_invert(out_cpu[row], inv[row]))
            _assert_topk_values(scores_cpu[row, :length], raw, min(topk, length))


@requires_b200
@torch.inference_mode()
def test_b200_plan_graph_replay_cutoff_ties() -> None:
    """Mode 2 resolves ties at the cut by smallest index both in the pool and
    when the same rows stream."""
    batch, num_ties = 64, 100
    sets = [
        (_mix(batch, (16, 65536), rest=8192), (32768, 16)),
        (_mix(batch, (16, 65536), rest=32768), (122880, 0)),
    ]
    width = 65536
    g = torch.Generator(device="cuda").manual_seed(0)
    scores = torch.randn(batch, width, generator=g, device="cuda")
    seq_lens = torch.empty(batch, dtype=torch.int32, device="cuda")
    out = torch.empty(batch, TOPK, dtype=torch.int32, device="cuda")
    data = []
    for lens, expected in sets:
        tied = scores.clone()
        for row, length in enumerate(lens):
            cut = tied[row, :length].topk(TOPK - num_ties // 2).values[-1]
            pos = torch.randperm(length, generator=g, device="cuda")[:num_ties]
            tied[row, pos] = cut
        data.append((lens, expected, tied))
    seq_lens.copy_(torch.tensor(sets[0][0], dtype=torch.int32))
    plan = plan_topk_v2(seq_lens)

    def step():
        out.fill_(-7)
        topk_transform_paged_v2(
            scores, seq_lens, None, out, PAGE_SIZE, plan, deterministic=True
        )

    scores.copy_(data[0][2])
    graph = _capture(seq_lens, plan, step)
    for lens, expected, tied in [data[0], data[1], data[0], data[1]]:
        scores.copy_(tied)
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        graph.replay()
        header = plan[0].tolist()
        assert (header[0] & NONE, header[1]) == expected
        our_raw = [[v for v in row if v != -1] for row in out.cpu().tolist()]
        _assert_smallest_index_ties(tied.cpu(), our_raw, batch, lens, TOPK)


@requires_b200
@torch.inference_mode()
def test_b200_admission_kpool_matches_streaming() -> None:
    """GLM k-pool decode reads the same plan over pool lengths: the rows the B200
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
    for static_threshold, expected in ((-1, (32768, 16)), (2**31 - 1, (2**31 - 1, 0))):
        plan = plan_topk_v2(pool_lens, static_threshold)
        torch.cuda.synchronize()
        assert (int(plan[0, 0]) & NONE, int(plan[0, 1])) == expected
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


@pytest.mark.parametrize("width", [32768, 131072])
@torch.inference_mode()
def test_no_pool_launch_below_the_plan_floor(width: int) -> None:
    """Past the small-batch kernel the cluster floor gates the persistent pool launch:
    a score width the plan never pools from (32768 columns or fewer) launches none."""
    batch, k = 64, 2048
    seq_lens = torch.full((batch,), width, dtype=torch.int32, device="cuda")
    if not topk_v2_plan_is_written(seq_lens):
        pytest.skip("this device has no persistent pool")
    scores = torch.randn(batch, width, device="cuda")
    metadata = plan_topk_v2(seq_lens)
    torch.cuda.synchronize()
    out = torch.empty(batch, k, dtype=torch.int32, device="cuda")
    topk_transform_paged_v2(scores, seq_lens, None, out, PAGE_SIZE, metadata)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        topk_transform_paged_v2(scores, seq_lens, None, out, PAGE_SIZE, metadata)
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    assert any("topk_main_kernel" in name for name in kernels), kernels
    pool = any("topk_persistent_cluster_kernel" in name for name in kernels)
    assert pool == (width > 32768), kernels


@requires_b200
@pytest.mark.parametrize(
    "batch,topk,width,columns,cluster",
    [
        (30, 512, 16385, 16385, True),
        (31, 512, 20480, 20480, False),
        (33, 512, 20481, 20481, True),
        (31, 2048, 16385, 16385, True),
        (32, 512, 18432, 65536, True),
    ],
)
@torch.inference_mode()
def test_small_batch_cluster_floor(
    batch: int, topk: int, width: int, columns: int, cluster: bool
) -> None:
    """A top-k 512 batch that leaves at most two C8 clusters free launches the
    small-batch cluster only for scores past 20480 columns, however short the rows;
    the selection stays within each row's length."""
    seq_lens = torch.full((batch,), width, dtype=torch.int32, device="cuda")
    # Rows of 16-byte-aligned stride.
    scores = torch.randn(batch, (columns + 3) // 4 * 4, device="cuda")[:, :columns]
    metadata = plan_topk_v2(seq_lens)
    out = torch.empty(batch, topk, dtype=torch.int32, device="cuda")
    topk_transform_paged_v2(scores, seq_lens, None, out, PAGE_SIZE, metadata)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        topk_transform_paged_v2(scores, seq_lens, None, out, PAGE_SIZE, metadata)
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    used = any("topk_small_batch_cluster_kernel" in n for n in kernels)
    assert used == cluster, kernels
    _assert_topk_values(scores[0, :width].cpu(), out.cpu()[0], topk)


@requires_b200
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_b200_topk_modes(mode: int) -> None:
    """test_topk_v2's mode check on sm_100: the Blackwell small-batch cluster floor
    and the B200 admission (64 x 131072) in every top-k mode."""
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
