"""Correctness test for the symmetric-memory multimem all-gather kernel.

Compares ``all_gather_inner`` (concat-along-hidden multimem.st gather) against
NCCL all-gather for a sweep of token counts, hidden widths, and the
``safe`` / ``skip_entry_sync`` knobs, in both eager and CUDA-graph modes.

Usage::

    # Run on the default world sizes (2, 4, 8 GPUs):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py
    # Pick a specific world size (or comma-separated list):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py --num-gpu 4
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py --num-gpu 2,4,8
    # Extra pytest args (forwarded to each torchrun worker):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py -k 16384
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemDpRowGatherer,
    all_gather_inner,
    create_state,
    dp_rows_gather_inner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=39, stage="extra-b", runner_config="8-gpu-h200")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=70, stage="nightly", runner_config="8-gpu-h200")

# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

# Full gathered hidden width H (per-rank shard is H / world_size). Each value
# is a multiple of 8 * 8 so it stays valid for world sizes 2 / 4 / 8.
TEST_HIDDEN = [2048, 7168, 16384]
TEST_NUM_TOKENS = [1, 8, 16, 128]
TEST_LOOP = 8

TEST_HIDDEN = get_ci_test_range(TEST_HIDDEN, [7168])
TEST_NUM_TOKENS = get_ci_test_range(TEST_NUM_TOKENS, [16])

MAX_HIDDEN = max(TEST_HIDDEN)
MAX_TOKENS = max(TEST_NUM_TOKENS)

# ---------------------------------------------------------------------------
# Per-rank distributed setup (run once per torchrun worker)
# ---------------------------------------------------------------------------


@cache_once
def _init_cpu_group_once() -> dist.ProcessGroup:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=ps._WORLD)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    cpu_group = ps._WORLD.cpu_group
    assert isinstance(cpu_group, dist.ProcessGroup)
    return cpu_group


@cache_once
def _init_nccl_group_once() -> dist.ProcessGroup:
    _init_cpu_group_once()
    coord = ps._WORLD
    assert coord is not None and coord.device_group is not None
    return coord.device_group


@cache_once
def _init_state_once():
    _init_cpu_group_once()
    coord = ps._WORLD
    return create_state(
        group=coord.device_group,
        rank_in_group=coord.rank_in_group,
        max_tokens=MAX_TOKENS,
        hidden_size=MAX_HIDDEN,
    )


def _nccl_all_gather(x: torch.Tensor, group: dist.ProcessGroup, world_size: int):
    """Reference gather matching ``tensor_model_parallel_all_gather(dim=-1)``:
    concat per-rank ``[T, H/W]`` shards in rank order into ``[T, H]``."""
    num_tokens, local_hidden = x.shape
    gathered = torch.empty(
        world_size * num_tokens, local_hidden, dtype=x.dtype, device=x.device
    )
    dist.all_gather_into_tensor(gathered, x.contiguous(), group=group)
    return (
        gathered.reshape(world_size, num_tokens, local_hidden)
        .movedim(0, 1)
        .reshape(num_tokens, world_size * local_hidden)
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skip_entry_sync", [False, True])
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("hidden", TEST_HIDDEN)
@pytest.mark.parametrize("num_tokens", TEST_NUM_TOKENS)
@torch.inference_mode()
def test_symm_mem_all_gather(
    num_tokens: int,
    hidden: int,
    safe: bool,
    skip_entry_sync: bool,
) -> None:
    nccl_group = _init_nccl_group_once()
    state = _init_state_once()
    world_size = state.world_size
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")

    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={world_size}")

    local_hidden = hidden // world_size
    if hidden % world_size != 0 or local_hidden % 8 != 0:
        pytest.skip(f"hidden={hidden} incompatible with world_size={world_size}")

    def gather(x: torch.Tensor) -> torch.Tensor:
        return all_gather_inner(
            state,
            x,
            tp_hidden_dim=hidden,
            skip_entry_sync=skip_entry_sync,
            safe=safe,
        ).clone()

    for _ in range(TEST_LOOP):
        # Entry barrier may be skipped on the kernel side; make sure every rank's
        # input is ready and the buffer is free before the next gather.
        dist.barrier(nccl_group)
        x = torch.randn(num_tokens, local_hidden, dtype=torch.bfloat16, device=device)
        ref = _nccl_all_gather(x, nccl_group, world_size)
        out = gather(x)
        # Pure copy gather: exact bitwise equality.
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


DP_ROWS_HIDDEN = 2048
DP_ROWS_MAX = 64


@cache_once
def _init_dp_rows_state_once():
    _init_cpu_group_once()
    coord = ps._WORLD
    return create_state(
        group=coord.device_group,
        rank_in_group=coord.rank_in_group,
        max_tokens=DP_ROWS_MAX,
        hidden_size=DP_ROWS_HIDDEN,
    )


@torch.inference_mode()
def test_dp_rows_gather_matches_all_reduce_gather() -> None:
    """The multimem DP row gather (--enable-logits-dp-gather-multimem) must equal the
    SUM_LEN gather by all-reduce bit for bit: one writer per DP group, a group with no
    rows, -0.0 inputs (the sum makes them +0.0), zero rows past the counts, and
    non-writers' rows never landing."""
    nccl_group = _init_nccl_group_once()
    state = _init_dp_rows_state_once()
    world_size, rank = state.world_size, state.rank_in_group
    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={world_size}")
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    attn_tp, num_dp = 2, world_size // 2
    dp, writes = rank // attn_tp, rank % attn_tp == 0
    for step in range(3):
        counts = [(3 * g + 5 * step + 1) % 7 for g in range(num_dp)]
        counts[-1] = 0 if step == 1 else counts[-1]
        starts = [sum(counts[:g]) for g in range(num_dp)]
        rows = sum(counts) + 3
        gen = torch.Generator(device=device).manual_seed(100 * step + dp)
        local = torch.randn(
            max(counts[dp], 1), DP_ROWS_HIDDEN, generator=gen, device=device
        ).to(torch.bfloat16)[: counts[dp]]
        local = local.contiguous()
        if local.numel():
            local[0, :4] = -0.0
        if not writes:
            local = torch.full_like(local, 7.0)
        expected = torch.zeros(
            rows, DP_ROWS_HIDDEN, dtype=torch.bfloat16, device=device
        )
        if writes and counts[dp]:
            expected[starts[dp] : starts[dp] + counts[dp]] = local
        dist.all_reduce(expected, group=nccl_group)
        out = torch.full_like(expected, 3.0)
        counts_gpu = torch.tensor(counts, dtype=torch.int64, device=device)
        dp_rows_gather_inner(
            state,
            out,
            local if local.numel() else expected[:0],
            start=torch.tensor(starts[dp], dtype=torch.int64, device=device),
            num=counts_gpu[dp],
            counts=counts_gpu,
            writes=writes,
        )
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), step


DP_ROWS_SHIFTED_ROWS = 32
DP_ROWS_SHIFTED_LOOP = 16
# Arbitrary; far longer than the other blocks' copy-out of these rows takes.
DP_ROWS_WRITER_DELAY_NS = 50_000


def _shifted_counts(num_dp: int, it: int) -> list[int]:
    # At H=2048 the copy-out partition is 16 rows (4 blocks of 1024 chunks); these
    # starts fall inside it, so a writer's rows cross the blocks that copy them out.
    head = [[1, 4], [4, 1], [3, 9], [9, 3]][it % 4]
    return (head + [(it + g) % 5 + 1 for g in range(num_dp)])[:num_dp]


@pytest.mark.parametrize("writer_delay_ns", [0, DP_ROWS_WRITER_DELAY_NS])
@torch.inference_mode()
def test_dp_rows_gather_writer_start_off_partition(writer_delay_ns: int) -> None:
    """Every writer's rows must land when its start is not on a copy-out block boundary,
    in eager calls and in CUDA-graph replays, with fresh rows on every call. With the
    writer's block 0 delayed, a copy-out that reads rows another block stored without
    waiting for that block returns the previous call's rows."""
    nccl_group = _init_nccl_group_once()
    state = _init_dp_rows_state_once()
    world_size, rank = state.world_size, state.rank_in_group
    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={world_size}")
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    attn_tp, num_dp = 2, world_size // 2
    dp, writes = rank // attn_tp, rank % attn_tp == 0
    rows = DP_ROWS_SHIFTED_ROWS
    local = torch.empty(rows, DP_ROWS_HIDDEN, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(local)
    start = torch.zeros((), dtype=torch.int64, device=device)
    num = torch.zeros((), dtype=torch.int64, device=device)
    counts_gpu = torch.zeros(num_dp, dtype=torch.int64, device=device)

    def gather() -> None:
        dp_rows_gather_inner(
            state,
            out,
            local,
            start=start,
            num=num,
            counts=counts_gpu,
            writes=writes,
            writer_delay_ns=writer_delay_ns,
        )

    def check(it: int, run) -> None:
        counts = _shifted_counts(num_dp, it)
        starts = [sum(counts[:g]) for g in range(num_dp)]
        gen = torch.Generator(device=device).manual_seed(1000 * it + dp)
        local.copy_(torch.randn(local.shape, generator=gen, device=device))
        if not writes:
            local.fill_(7.0)
        expected = torch.zeros_like(out)
        if writes:
            expected[starts[dp] : starts[dp] + counts[dp]] = local[: counts[dp]]
        dist.all_reduce(expected, group=nccl_group)
        start.fill_(starts[dp])
        num.fill_(counts[dp])
        counts_gpu.copy_(torch.tensor(counts, dtype=torch.int64))
        out.fill_(float(it))
        run()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
            it,
            counts,
        )

    for it in range(DP_ROWS_SHIFTED_LOOP):
        check(it, gather)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    for it in range(DP_ROWS_SHIFTED_LOOP, 2 * DP_ROWS_SHIFTED_LOOP):
        check(it, graph.replay)


@torch.inference_mode()
def test_dp_row_gatherer_prebuild_serves_capture(monkeypatch) -> None:
    """With CUDA graph persistence no eager forward precedes capture, so the gatherer is
    prebuilt: its first call, made while capturing, must take the multimem gather, and
    the replays must equal the all-reduce gather bit for bit."""
    nccl_group = _init_nccl_group_once()
    coord = ps._WORLD
    monkeypatch.setattr(ps, "get_tp_group", lambda: coord)
    world_size, rank = coord.world_size, coord.rank_in_group
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    gatherer = MultimemDpRowGatherer(DP_ROWS_MAX, enabled=True)
    assert gatherer.prebuild_pending
    if not gatherer.prebuild(hidden_size=DP_ROWS_HIDDEN, dtype=torch.bfloat16):
        pytest.skip(f"multimem multicast unavailable for world_size={world_size}")
    assert not gatherer.prebuild_pending
    attn_tp, num_dp = 2, world_size // 2
    dp, writes = rank // attn_tp, rank % attn_tp == 0
    rows = DP_ROWS_SHIFTED_ROWS
    local = torch.empty(rows, DP_ROWS_HIDDEN, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(local)
    start = torch.zeros((), dtype=torch.int64, device=device)
    num = torch.zeros((), dtype=torch.int64, device=device)
    counts_gpu = torch.zeros(num_dp, dtype=torch.int64, device=device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        took = gatherer.gather(
            out, local, start=start, num=num, counts=counts_gpu, writes=writes
        )
    assert took

    for it in range(DP_ROWS_SHIFTED_LOOP):
        counts = _shifted_counts(num_dp, it)
        starts = [sum(counts[:g]) for g in range(num_dp)]
        gen = torch.Generator(device=device).manual_seed(1000 * it + dp)
        local.copy_(torch.randn(local.shape, generator=gen, device=device))
        expected = torch.zeros_like(out)
        if writes:
            expected[starts[dp] : starts[dp] + counts[dp]] = local[: counts[dp]]
        dist.all_reduce(expected, group=nccl_group)
        start.fill_(starts[dp])
        num.fill_(counts[dp])
        counts_gpu.copy_(torch.tensor(counts, dtype=torch.int64))
        out.fill_(float(it))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
            it,
            counts,
        )


if __name__ == "__main__":
    # multimem multicast needs world_size in {4, 6, 8} (cc9) or {6, 8} (cc10);
    # unsupported sizes self-skip via the multicast_ptr guard above.
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
