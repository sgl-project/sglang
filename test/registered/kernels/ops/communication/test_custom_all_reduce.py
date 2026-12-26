"""Correctness test for the JIT custom all-reduce (v2) kernel.

Compares the JIT custom all-reduce output against NCCL all-reduce for a sweep
of tensor sizes, dtypes, and algorithms, in both eager and CUDA-graph modes.

Usage::

    # Run the test on the default world sizes (2, 4, 8 GPUs):
    python tests/test_custom_all_reduce.py
    # Pick a specific world size (or comma-separated list), e.g. the rarer
    # odd / non-power-of-two counts that the default sweep skips:
    python tests/test_custom_all_reduce.py --num-gpu 3
    python tests/test_custom_all_reduce.py --num-gpu 2,4,6,8
"""

from __future__ import annotations

import atexit
import itertools
import logging
import multiprocessing
import os
from multiprocessing.context import SpawnProcess
from types import SimpleNamespace
from typing import List

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    get_all_reduce_module,
)
from sglang.kernels.ops.communication.lamport_two_shot import (
    SUPPORTED_WORLD_SIZES as LAMPORT_WORLD_SIZES,
)
from sglang.kernels.ops.communication.lamport_two_shot import (
    get_lamport_two_shot_module,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    Range,
    Route,
    RouteTable,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
    choose_route,
)
from sglang.srt.distributed.device_communicators.lamport_two_shot_all_reduce import (
    LamportTwoShotAllReduce,
    agree_on_build,
    build_lamport_two_shot,
)
from sglang.srt.distributed.device_communicators.ring_simple_all_reduce import (
    HIER_RING_SIMPLE_BUFFER_SIZE,
    RING_SIMPLE_BUFFER_SIZE,
    HierRingSimpleAllReduce,
    RingSimpleAllReduce,
)
from sglang.srt.kernel_plugins.nvidia import collective_binding
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(
    est_time=300,
    stage="extra-b",
    runner_config="8-gpu-h200",
)
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=110, stage="nightly", runner_config="8-gpu-h200")

# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

TEST_SIZES = [
    16,
    32,
    512,
    1024,
    1024 + 16,  # weird case
    4 * 1024,
    32 * 1024,
    256 * 1024,
    2 * 1024 * 1024,
    3 * 1024 * 1024 + 24,  # chunks not a multiple of world_size
    4 * 1024 * 1024,
]
TEST_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
TEST_ALGOS = [
    AllReduceAlgo.ONE_SHOT_PULL,
    AllReduceAlgo.ONE_SHOT_PUSH,
    AllReduceAlgo.TWO_SHOT_PUSH,
    AllReduceAlgo.TWO_SHOT_PULL,
]
# 2 KB slices per ring channel: every size streams through many FIFO loops
RING_SMALL_FIFO_BYTES = 4 * 1024
USE_GRAPH_OPTIONS = [False, True]
TEST_LAYERS = 4
TEST_LOOP = 16

# hier_2shot_push in bytes: pair chunks on both sides of the unrolled pair kernel's
# 2 MB cutoff, one with a partial hunk, and a large one
HIER_TEST_BYTES = [
    4 * 1024 * 1024 - 32,
    4 * 1024 * 1024,
    4 * 1024 * 1024 + 32,
    16 * 1024 * 1024,
]
HIER_MAX_BYTES = 32 * 1024 * 1024

LAMPORT_SERVED = Range(96 * 1024, 2 * 1024 * 1024)
# lamport_two_shot (bf16) in bytes, 16 * 16 B multiples. At 8 ranks: a partial last
# tile at each launch width (the second after a whole round of tiles), one tile per
# block, and the top of the range
LAMPORT_TEST_BYTES = [96 * 1024 + 256, 256 * 1024, 1024 * 1024 + 768, 2 * 1024 * 1024]
# Both ends of the served range, and the sizes / dtypes it leaves to the other kernels
LAMPORT_COMM_CASES = [
    (torch.bfloat16, 96 * 1024 - 256),
    (torch.bfloat16, 96 * 1024),
    (torch.bfloat16, 192 * 1024),
    (torch.bfloat16, 256 * 1024),
    (torch.bfloat16, 1024 * 1024),
    (torch.bfloat16, 1024 * 1024 + 16),
    (torch.bfloat16, 2 * 1024 * 1024),
    (torch.bfloat16, 2 * 1024 * 1024 + 256),
    (torch.float16, 1024 * 1024),
    (torch.float32, 1024 * 1024),
]

TEST_SIZES = get_ci_test_range(TEST_SIZES, [16, 1024, 32 * 1024, 2 * 1024 * 1024])
TEST_DTYPES = get_ci_test_range(TEST_DTYPES, [torch.bfloat16])

# ---------------------------------------------------------------------------
# Parallel JIT precompile (outer process, before any torchrun child starts)
# ---------------------------------------------------------------------------


def _compile_one(dtype: torch.dtype, world_size: int) -> None:
    """Compile the all-reduce module for a single (dtype, world_size).

    Top-level so it survives ``spawn`` pickling. Compiled artifacts are
    cached on disk by ``tvm_ffi``; torchrun children will reuse them.
    """
    get_all_reduce_module(dtype, world_size)


def _compile_lamport(world_size: int) -> None:
    get_lamport_two_shot_module(world_size)


def _precompile_kernels(num_gpus: List[int]) -> None:
    """Fan out one process per (dtype, world_size) to warm the JIT cache.

    Without this, every torchrun child serial-compiles its kernels on first
    use, multiplying the wall-clock cost of the run by ~(#dtypes * #ranks).
    """
    ctx = multiprocessing.get_context("spawn")
    procs: list[tuple[str, SpawnProcess]] = []
    for dtype, world_size in itertools.product(TEST_DTYPES, num_gpus):
        p = ctx.Process(target=_compile_one, args=(dtype, world_size))
        p.start()
        procs.append((f"{dtype=} {world_size=}", p))
    if not torch.version.hip:
        for world_size in set(num_gpus) & set(LAMPORT_WORLD_SIZES):
            p = ctx.Process(target=_compile_lamport, args=(world_size,))
            p.start()
            procs.append((f"lamport_two_shot {world_size=}", p))
    for name, p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(
                f"Custom-all-reduce precompile failed for {name} (exit {p.exitcode})"
            )


# ---------------------------------------------------------------------------
# Per-rank distributed setup (run once per torchrun worker)
# ---------------------------------------------------------------------------


@cache_once
def _init_cpu_group_once() -> dist.ProcessGroup:
    """Initialize gloo world group + cuda device for this rank."""
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    cpu_group = coord.cpu_group
    assert isinstance(cpu_group, dist.ProcessGroup)
    # Suppress chatty internal logging for cleaner test output.
    logging.disable(logging.INFO)
    # Use a non-default stream (mirrors prior behavior).
    torch.cuda.set_stream(torch.cuda.Stream())
    return cpu_group


@cache_once
def _init_nccl_group_once() -> dist.ProcessGroup:
    # Reference NCCL group allocated independently of the parallel_state
    # world group, so the test does not couple to framework internals.
    _init_cpu_group_once()
    local_rank = int(os.environ["LOCAL_RANK"])
    device_group = dist.new_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    assert isinstance(device_group, dist.ProcessGroup)
    return device_group


@cache_once
def _init_comm_once(max_push_blocks: int | None = None) -> CustomAllReduceV2:
    cpu_group = _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    max_size = max(TEST_SIZES) * max(
        torch.tensor([], dtype=d).element_size() for d in TEST_DTYPES
    )
    comm = CustomAllReduceV2(
        cpu_group,
        device,
        max_pull_size=max_size,
        max_push_size=max_size,
        max_push_blocks=max_push_blocks,
    )
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


def _is_gfx1250() -> bool:
    return bool(torch.version.hip) and torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).gcnArchName.startswith("gfx1250")


@cache_once
def _init_ring_once(buffer_size: int) -> RingSimpleAllReduce | None:
    """A ring plane whatever the tuned table picks; None off ROCm gfx1250."""
    comm = _init_comm_once()
    if not _is_gfx1250():
        return None
    ring = RingSimpleAllReduce(
        group=comm.group,
        device=comm.device,
        rank=comm.rank,
        world_size=comm.world_size,
        num_channels=comm.config.num_ring_simple_channels,
        slot_bytes=buffer_size // 2,
    )
    register_comm_cleanup(ring)
    return ring


@cache_once
def _init_hier_ring_once(buffer_size: int) -> HierRingSimpleAllReduce | None:
    """A hier ring plane whatever the tuned table picks; None unless partition pairs."""
    comm = _init_comm_once()
    if not _is_gfx1250():
        return None
    from sglang.srt.distributed.device_communicators.gfx1250_fabric import (
        probe_dpx_pairs,
    )

    pairs = probe_dpx_pairs(comm.group, comm.device)
    if pairs is None or len(pairs) < 2:
        return None
    hier_ring = HierRingSimpleAllReduce(
        group=comm.group,
        device=comm.device,
        rank=comm.rank,
        world_size=comm.world_size,
        pairs=pairs,
        num_channels=comm.config.num_ring_simple_channels,
        slot_bytes=buffer_size // 2,
    )
    register_comm_cleanup(hier_ring)
    return hier_ring


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("algo", TEST_ALGOS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_custom_all_reduce(
    size: int,
    dtype: torch.dtype,
    algo: AllReduceAlgo,
    use_graph: bool,
) -> None:
    _check_custom_all_reduce(size, dtype, algo, use_graph, _init_comm_once())


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", [32, 288 * 1024])
@torch.inference_mode()
def test_two_shot_push_single_block(
    nbytes: int, dtype: torch.dtype, use_graph: bool
) -> None:
    # At TP8 a 128-thread block has only four warps for seven peers. Both
    # sizes used to hang; the larger one also falls in SM100's tuned range.
    size = nbytes // torch.tensor([], dtype=dtype).element_size()
    _check_custom_all_reduce(
        size, dtype, AllReduceAlgo.TWO_SHOT_PUSH, use_graph, _init_comm_once(1)
    )


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize(
    "nbytes",
    [
        768 * 1024,
        1536 * 1024,
        2304 * 1024,
        3 * 1024 * 1024,
        8 * 1024 * 1024,
        12 * 1024 * 1024,
    ],
)
@torch.inference_mode()
def test_two_shot_push_pairs(nbytes: int, dtype: torch.dtype, use_graph: bool) -> None:
    # gfx1250 partition pairs take 2shot_push_pairs through the default dispatch,
    # over its per-vector, flat unrolled and pair-gathering unrolled kernels
    comm = _init_comm_once()
    comm.forced_algo = None
    plan = comm._eager_plan(nbytes, dtype)
    if plan is None or plan[1] != "2shot_push_pairs":
        pytest.skip("2shot_push_pairs does not serve this size on this group")
    size = nbytes // torch.tensor([], dtype=dtype).element_size()
    _check_custom_all_reduce(
        size, dtype, None, use_graph, comm, reduce=comm.custom_all_reduce
    )


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_ring_simple(size: int, dtype: torch.dtype, use_graph: bool) -> None:
    _check_ring(size, dtype, use_graph, _init_ring_once(RING_SIMPLE_BUFFER_SIZE))


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_ring_small_fifo(size: int, dtype: torch.dtype, use_graph: bool) -> None:
    _check_ring(size, dtype, use_graph, _init_ring_once(RING_SMALL_FIFO_BYTES))


def _check_ring(size: int, dtype: torch.dtype, use_graph: bool, ring) -> None:
    if ring is None:
        pytest.skip("the ring all-reduce is only enabled on ROCm gfx1250")
    _check_custom_all_reduce(
        size, dtype, None, use_graph, _init_comm_once(), reduce=ring.all_reduce
    )


@pytest.mark.parametrize(
    "buffer_size", [HIER_RING_SIMPLE_BUFFER_SIZE, RING_SMALL_FIFO_BYTES]
)
@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_hier_ring_simple(
    size: int, dtype: torch.dtype, use_graph: bool, buffer_size: int
) -> None:
    hier_ring = _init_hier_ring_once(buffer_size)
    if hier_ring is None:
        pytest.skip(
            "hier_ring_simple needs ROCm gfx1250 partition pairs on at least two accelerators"
        )
    _check_custom_all_reduce(
        size, dtype, None, use_graph, _init_comm_once(), reduce=hier_ring.all_reduce
    )


@cache_once
def _init_hier_comm_once() -> CustomAllReduceV2 | None:
    """A communicator whose table takes hier_2shot_push from 256 KB to 32 MB."""
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as v2
    from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
        Range,
    )

    cpu_group = _init_cpu_group_once()
    world_size = dist.get_world_size(cpu_group)
    if world_size < 4:  # the cross plane needs at least two accelerators
        return None
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    base = v2.get_all_reduce_config(world_size)
    hier = Range(256 * 1024, HIER_MAX_BYTES)
    config = base.replace_ranges({Route.HIER_2SHOT_PUSH: hier})
    get_config = v2.get_all_reduce_config
    v2.get_all_reduce_config = lambda ws, **kwargs: (
        config if ws == world_size else get_config(ws, **kwargs)
    )
    try:
        comm = CustomAllReduceV2(cpu_group, device, max_size=HIER_MAX_BYTES // 2)
    finally:
        v2.get_all_reduce_config = get_config
    if comm.disabled:
        return None
    register_comm_cleanup(comm)
    return comm


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", HIER_TEST_BYTES)
@torch.inference_mode()
def test_hier_2shot_push(nbytes: int, dtype: torch.dtype, use_graph: bool) -> None:
    comm = _init_hier_comm_once()
    if comm is None or comm._hier is None:
        pytest.skip(
            "hier_2shot_push needs both DPX partitions of every gfx1250 "
            "accelerator in the group"
        )
    size = nbytes // torch.tensor([], dtype=dtype).element_size()
    _check_custom_all_reduce(
        size, dtype, None, use_graph, comm, reduce=comm._hier.all_reduce
    )


def _check_custom_all_reduce(
    size: int,
    dtype: torch.dtype,
    algo: AllReduceAlgo | None,
    use_graph: bool,
    comm: CustomAllReduceV2,
    reduce=None,
) -> None:
    """With ``reduce`` (a ring or hier all-reduce, not a forced-algo choice), ``algo`` is None."""
    if reduce is not None:
        comm.forced_algo = None
    else:
        comm.forced_algo = algo
        reduce = comm.custom_all_reduce
    nccl_group = _init_nccl_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")

    if use_graph:
        graph = torch.cuda.CUDAGraph()
        graph_inp = torch.zeros((TEST_LAYERS, size), dtype=dtype, device=device)
        outs: list[torch.Tensor] = []
        with comm.capture():
            # the reference NCCL group's watchdog thread queries events meanwhile
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                for i in range(TEST_LAYERS):
                    outs.append(reduce(graph_inp[i]))
                out_jit_stack = torch.stack(outs)
        torch.cuda.synchronize()

        def run(x: torch.Tensor) -> torch.Tensor:
            graph_inp.copy_(x)
            graph.replay()
            return out_jit_stack.clone()

    else:

        def run(x: torch.Tensor) -> torch.Tensor:
            eager_inp = x.clone()
            outs = []
            for i in range(TEST_LAYERS):
                outs.append(reduce(eager_inp[i]))
                torch.cuda.synchronize()
            return torch.stack(outs)

    for _ in range(TEST_LOOP):
        # NOTE: 15 * 8 < 128, which is the precision limit for bf16
        inp = torch.randint(0, 16, (TEST_LAYERS, size), dtype=dtype, device=device)
        assert algo is None or comm.should_custom_ar(inp[0])
        out_ref = inp.clone()
        dist.all_reduce(out_ref, group=nccl_group)
        out_jit = run(inp)
        # Exact equality, since values are small integers within bf16 precision.
        # NOTE: use torch's assert_close: it compares on device (~2 ms here),
        # while triton's converts to numpy on the host (~0.6 s per 32 MB
        # tensor) and would dominate the test wall time.
        torch.testing.assert_close(out_ref, out_jit, atol=0, rtol=0)


def _eager_all_reduce(comm: CustomAllReduceV2, x: torch.Tensor) -> torch.Tensor:
    outs = []
    for row in x.clone():
        outs.append(comm.custom_all_reduce(row))
        torch.cuda.synchronize()
    return torch.stack(outs)


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_custom_all_reduce_tuned_eager(size: int, dtype: torch.dtype) -> None:
    """Without an override, eager calls launch the tuned algorithm (cached per size)."""
    nccl_group = _init_nccl_group_once()
    comm = _init_comm_once()
    comm.forced_algo = None
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    inp = torch.randint(0, 16, (TEST_LAYERS, size), dtype=dtype, device=device)
    nbytes = inp[0].numel() * inp.element_size()
    tuned = choose_route(comm.config, nbytes, can_use_graph=False) is not None
    assert comm.should_custom_ar(inp[0]) == tuned
    if not tuned:
        return
    out_ref = inp.clone()
    dist.all_reduce(out_ref, group=nccl_group)
    for _ in range(2):  # the second pass runs from the cached launch
        torch.testing.assert_close(
            out_ref, _eager_all_reduce(comm, inp), atol=0, rtol=0
        )


@torch.inference_mode()
def test_custom_all_reduce_tuned_ring() -> None:
    """Where the tuned table picks ring_simple (or hier_ring_simple), eager calls launch it."""
    comm = _init_comm_once()
    comm.forced_algo = None
    nbytes = 64 * 1024 * 1024
    choice = choose_route(comm.config, nbytes, can_use_graph=False)
    if choice is None or choice.route not in (
        Route.RING_SIMPLE,
        Route.HIER_RING_SIMPLE,
    ):
        pytest.skip("the tuned table does not pick ring_simple on this system")
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")

    def rank_input(rank: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(rank)
        shape = (2, nbytes // 2)
        return torch.randint(0, 16, shape, generator=gen, device=device).bfloat16()

    inp = rank_input(comm.rank)
    assert comm.should_custom_ar(inp[0])
    expected = sum(rank_input(r).float() for r in range(comm.world_size)).bfloat16()
    torch.testing.assert_close(expected, _eager_all_reduce(comm, inp), atol=0, rtol=0)


@cache_once
def _init_lamport_once() -> LamportTwoShotAllReduce:
    """A lamport_two_shot plane whatever the tuned table picks."""
    cpu_group = _init_cpu_group_once()
    world_size = dist.get_world_size(cpu_group)
    if torch.version.hip or world_size not in LAMPORT_WORLD_SIZES:
        pytest.skip(f"lamport_two_shot runs on CUDA with {LAMPORT_WORLD_SIZES} ranks")
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    builds = [None] * world_size
    dist.all_gather_object(
        builds,
        build_lamport_two_shot(world_size=world_size, device=device),
        group=cpu_group,
    )
    max_blocks, error = agree_on_build(builds)
    assert error is None, error
    lamport = LamportTwoShotAllReduce(
        group=cpu_group,
        device=device,
        rank=dist.get_rank(cpu_group),
        world_size=world_size,
        served=LAMPORT_SERVED,
        max_blocks=max_blocks,
    )
    register_comm_cleanup(lamport)
    return lamport


def _lamport_input(rank: int, nbytes: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed * 1000 + rank)
    x = torch.randn(nbytes // 2, generator=gen, device="cuda", dtype=torch.float32)
    return x.bfloat16()


def _lamport_expected(world_size: int, nbytes: int, seed: int) -> torch.Tensor:
    acc = torch.zeros(nbytes // 2, device="cuda", dtype=torch.float32)
    for rank in range(world_size):
        acc += _lamport_input(rank=rank, nbytes=nbytes, seed=seed).float()
    return acc.bfloat16()


@torch.inference_mode()
def test_lamport_two_shot_back_to_back_and_graph() -> None:
    """lamport_two_shot rounds the fp32 rank-order sum once, so every rank matches it
    bit for bit; mixed sizes back to back, then replayed twice from one CUDA graph."""
    lamport = _init_lamport_once()
    world_size = dist.get_world_size(_init_cpu_group_once())
    calls = list(itertools.product(LAMPORT_TEST_BYTES, range(2)))
    # [tokens, hidden] activations; every test size is whole 128-element rows
    inputs = [
        _lamport_input(rank=lamport.rank, nbytes=n, seed=s).view(-1, 128)
        for n, s in calls
    ]
    refs = [
        _lamport_expected(world_size=world_size, nbytes=n, seed=s).view(-1, 128)
        for n, s in calls
    ]
    # each launch adds 1 << 32 to epoch[0]
    epoch = lamport.epoch
    start = int(epoch[0].item())
    outs = [lamport.all_reduce(x) for x in inputs]
    torch.cuda.synchronize()
    assert int(epoch[0].item()) == start + (len(calls) << 32)
    for out, ref in zip(outs, refs):
        assert out.shape == ref.shape
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outs = [lamport.all_reduce(x) for x in inputs]
    for _ in range(2):
        for out in graph_outs:
            out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for out, ref in zip(graph_outs, refs):
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert int(epoch[0].item()) == start + (3 * len(calls) << 32)


@torch.inference_mode()
def test_lamport_two_shot_negative_zero_input() -> None:
    """-0 marks an empty lamport_two_shot slot, so an input -0 must arrive (as +0), not hang."""
    lamport = _init_lamport_once()
    x = torch.full(
        (LAMPORT_SERVED.min_bytes // 2,), -0.0, dtype=torch.bfloat16, device="cuda"
    )
    out = lamport.all_reduce(x)
    assert torch.equal(out.view(torch.int16), torch.zeros_like(out).view(torch.int16))


@cache_once
def _init_lamport_comm_once() -> CustomAllReduceV2:
    """A communicator whose table takes lamport_two_shot over LAMPORT_SERVED."""
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as v2

    cpu_group = _init_cpu_group_once()
    world_size = dist.get_world_size(cpu_group)
    if torch.version.hip or world_size not in LAMPORT_WORLD_SIZES:
        pytest.skip(f"lamport_two_shot runs on CUDA with {LAMPORT_WORLD_SIZES} ranks")
    base = v2.get_all_reduce_config(world_size)
    config = base.replace_ranges({Route.LAMPORT_TWO_SHOT: LAMPORT_SERVED})
    get_config = v2.get_all_reduce_config
    v2.get_all_reduce_config = lambda ws, **kwargs: (
        config if ws == world_size else get_config(ws, **kwargs)
    )
    try:
        comm = CustomAllReduceV2(
            cpu_group, torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
        )
    finally:
        v2.get_all_reduce_config = get_config
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


@torch.inference_mode()
def test_lamport_two_shot_communicator() -> None:
    """Where the table picks lamport_two_shot, CustomAllReduceV2 runs it eager and
    captured next to the other kernels, matching NCCL; the megakernel binding's
    view and routing follow it."""
    comm = _init_lamport_comm_once()
    group = SimpleNamespace(ca_comm=comm, pymscclpp_comm=None, _fi_workspace_hint=None)
    view = collective_binding.lamport_two_shot_view(group=group)
    assert view.rank == comm.rank and len(view.peer_ptrs) == comm.world_size
    assert (view.min_bytes, view.max_bytes) == tuple(LAMPORT_SERVED)
    xs = [
        torch.zeros(nbytes // dtype.itemsize, dtype=dtype, device=comm.device)
        for dtype, nbytes in LAMPORT_COMM_CASES
    ]
    assert all(comm.should_custom_ar(x) for x in xs)
    lamport_calls = sum(
        x.dtype == torch.bfloat16
        and collective_binding.uses_lamport_two_shot(
            x.numel() * x.element_size(), group=group
        )
        for x in xs
    )
    assert lamport_calls == 5
    nccl_group = _init_nccl_group_once()

    def check(seed: int, run) -> None:
        gen = torch.Generator(device=comm.device).manual_seed(100 * seed + comm.rank)
        for x in xs:
            # small integers: every summation order gives the same result
            x.copy_(torch.randint(-8, 8, x.shape, generator=gen, device=comm.device))
        outs = run()
        torch.cuda.synchronize()
        for x, out in zip(xs, outs):
            ref = x.clone()
            dist.all_reduce(ref, group=nccl_group)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)

    epoch = view.epoch_counter
    start = int(epoch[0].item())
    check(seed=0, run=lambda: [comm.custom_all_reduce(x) for x in xs])
    assert int(epoch[0].item()) == start + (lamport_calls << 32)
    graph = torch.cuda.CUDAGraph()
    with comm.capture(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
        graph_outs = [comm.custom_all_reduce(x) for x in xs]

    def replay() -> list[torch.Tensor]:
        graph.replay()
        return graph_outs

    for seed in (1, 2):
        check(seed=seed, run=replay)
    assert int(epoch[0].item()) == start + (3 * lamport_calls << 32)


_GFX1250_ONLY = pytest.mark.skipif(
    not (
        torch.version.hip
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1250")
    ),
    reason="the inbox and the carv2 all-gather are gfx1250 only",
)


@cache_once
def _init_default_comm_once() -> CustomAllReduceV2:
    """carv2 with its default workspace sizes, as serving builds it."""
    comm = CustomAllReduceV2(
        _init_cpu_group_once(), torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    )
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


@_GFX1250_ONLY
@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@torch.inference_mode()
def test_inbox_mixed_sizes(dtype: torch.dtype, use_graph: bool) -> None:
    """gfx1250 inbox (SPX, partition pairs): sizes that take the inbox one-shot,
    two-shot and the push plane, back to back with no sync, so waves sit out calls
    and rejoin later; the graph is replayed twice, since the inbox rounds live on
    the device."""
    comm = _init_default_comm_once()
    inbox = comm._inbox
    if inbox is None:
        pytest.skip("the inbox is on only for gfx1250 SPX / pair groups")
    nccl_group = _init_nccl_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    top = max(inbox.one_shot_max, inbox.two_shot_max)
    sizes = [16, 4096, inbox.one_shot_max, 4112, top + 16, 528, 64 * 1024, 2 * top]
    if inbox.two_shot_max:
        low = max(inbox.one_shot_max, inbox.two_shot_min)
        sizes += [inbox.two_shot_max, low + 16, 48, inbox.two_shot_min]
    # no one-shot or two-shot floor: the zero sizes are not calls
    sizes = [n for n in sizes if n]
    xs = [
        torch.randint(-8, 8, (n // dtype.itemsize,), device=device).to(dtype)
        for n in sizes * 2
    ]
    xs = [x for x in xs if comm.should_custom_ar(x)]
    assert any(x.numel() * dtype.itemsize > top for x in xs), "no push-plane size"
    replays = 1
    if use_graph:
        for x in xs:
            comm.custom_all_reduce(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with comm.capture(), torch.cuda.graph(graph):
            outs = [comm.custom_all_reduce(x) for x in xs]
        replays = 2
    for _ in range(replays):
        for x in xs:
            x.copy_(torch.randint(-8, 8, x.shape, device=device).to(dtype))
        if use_graph:
            graph.replay()
        else:
            outs = [comm.custom_all_reduce(x) for x in xs]
        torch.cuda.synchronize()
        for x, out in zip(xs, outs):
            ref = x.clone()
            dist.all_reduce(ref, group=nccl_group)
            torch.testing.assert_close(ref, out, atol=0, rtol=0)


_GATHER_MARKER = 0x80000001 - (1 << 32)


def _gather_words(n: int, device: torch.device) -> torch.Tensor:
    """int32 words for the all-gather tests: small integers with zeros, plus the
    gather inbox's empty marker (0x80000001) every 7th word and in one whole pack,
    which take the escape masks."""
    words = torch.randint(0, 4, (n,), dtype=torch.int32, device=device)
    words[::7] = _GATHER_MARKER
    words[:4] = _GATHER_MARKER
    return words


@_GFX1250_ONLY
@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", [16, 4096, 768 * 1024, 3 << 19, 3 << 20])
@torch.inference_mode()
def test_all_gather(nbytes: int, dtype: torch.dtype, use_graph: bool) -> None:
    """gfx1250 all-gather (SPX, partition pairs), byte for byte: callers send
    integer data (ids, scales, positions) bit-cast to a float dtype; words equal
    to the inbox marker take the escape masks (polled with the packs up to 2 MB,
    on demand above); interleaved with an all-reduce."""
    comm = _init_default_comm_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    words = _gather_words(nbytes // 4, device)
    inp = words.view(dtype)
    if not comm.should_custom_ag(inp):
        pytest.skip("the carv2 all-gather is on only with a gfx1250 gather inbox")
    nccl_group = _init_nccl_group_once()
    other = torch.randint(-8, 8, (1024,), device=device).to(dtype)
    out = torch.empty(comm.world_size * inp.numel(), dtype=dtype, device=device)
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with comm.capture(), torch.cuda.graph(graph):
            comm.all_gather_unreg(inp, out=out)
            reduced = comm.custom_all_reduce(other)
            comm.all_gather_unreg(inp, out=out)
        for _ in range(2):
            words.copy_(_gather_words(words.numel(), device).roll(1))
            graph.replay()
    else:
        comm.all_gather_unreg(inp, out=out)
        reduced = comm.custom_all_reduce(other)
        comm.all_gather_unreg(inp, out=out)
    ref = torch.empty_like(out)
    dist.all_gather_into_tensor(ref, inp, group=nccl_group)
    ref_reduced = other.clone()
    dist.all_reduce(ref_reduced, group=nccl_group)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
    torch.testing.assert_close(ref_reduced, reduced, atol=0, rtol=0)


@_GFX1250_ONLY
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@torch.inference_mode()
def test_all_gather_replay_and_eager(dtype: torch.dtype) -> None:
    """gfx1250 all-gather (SPX, partition pairs): graph replays and eager calls
    back to back with no sync (small and large), plus inputs and outputs that are
    not 16-byte aligned, which every rank must still send through the same path."""
    comm = _init_default_comm_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    world = comm.world_size

    def words(nbytes: int) -> torch.Tensor:
        return _gather_words(nbytes // 4, device)

    graph_in = [words(n).view(dtype) for n in (4096, 768 * 1024)]
    eager_in = [words(n).view(dtype) for n in (64 * 1024, 768 * 1024)]
    if not all(comm.should_custom_ag(x) for x in graph_in + eager_in):
        pytest.skip("the carv2 all-gather is on only with a gfx1250 gather inbox")
    nccl_group = _init_nccl_group_once()
    graph_out = [
        torch.empty(world * x.numel(), dtype=dtype, device=device) for x in graph_in
    ]
    graph = torch.cuda.CUDAGraph()
    with comm.capture(), torch.cuda.graph(graph):
        for x, out in zip(graph_in, graph_out):
            comm.all_gather_unreg(x, out=out)
    pairs = []
    for _ in range(3):
        for x in graph_in:
            x.view(torch.int32).copy_(words(x.numel() * dtype.itemsize))
        graph.replay()
        pairs += [(x.clone(), out.clone()) for x, out in zip(graph_in, graph_out)]
        for x in eager_in:
            x.view(torch.int32).copy_(words(x.numel() * dtype.itemsize))
            out = torch.empty(world * x.numel(), dtype=dtype, device=device)
            comm.all_gather_unreg(x, out=out)
            pairs.append((x.clone(), out))
    n = 4096 // dtype.itemsize
    buf_in = words(4096 + 16).view(dtype)
    buf_out = torch.empty(world * n + 1, dtype=dtype, device=device)
    x, out = buf_in[1 : 1 + n], buf_out[1:]
    assert comm.should_custom_ag(x) and x.data_ptr() % 16 and out.data_ptr() % 16
    comm.all_gather_unreg(x, out=out)
    pairs.append((x, out))
    torch.cuda.synchronize()
    for x, out in pairs:
        ref = torch.empty_like(out)
        dist.all_gather_into_tensor(ref, x.contiguous(), group=nccl_group)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@torch.inference_mode()
def test_custom_all_reduce_eager_plan_follows_config() -> None:
    """The cached eager launch is rebuilt when the config object is replaced."""
    nccl_group = _init_nccl_group_once()
    comm = _init_comm_once()
    comm.forced_algo = None
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    inp = torch.randint(0, 16, (TEST_LAYERS, 1024), dtype=torch.bfloat16, device=device)
    assert comm.should_custom_ar(inp[0])  # cached under the tuned config
    tuned = comm.config
    try:
        comm.config = tuned._replace(eager=RouteTable.of({}))
        assert not comm.should_custom_ar(inp[0])
    finally:
        comm.config = tuned
    assert comm.should_custom_ar(inp[0])
    out_ref = inp.clone()
    dist.all_reduce(out_ref, group=nccl_group)
    torch.testing.assert_close(out_ref, _eager_all_reduce(comm, inp), atol=0, rtol=0)


if __name__ == "__main__":
    # Only sweep the common world sizes (2, 4, 8, 16) by default: testing every
    # count in 2..16 serially overruns the per-file CI time budget, and numbers
    # in the middle are rare in practice. Use --num-gpu to exercise them
    # explicitly.
    multigpu_pytest_main(
        __name__,
        __file__,
        num_gpus=(2, 4, 8, 16),
        pre_launch_fn=_precompile_kernels,
    )
