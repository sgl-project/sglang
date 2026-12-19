"""The TLX all-reduce (SGLANG_USE_TLX_ALLREDUCE) is set up on every rank of the group or on none: a setup failure
or an unsupported device on one rank must make every rank fall back, in bounded time, with nothing left mapped,
because a rank that kept TLX would spin forever waiting for a peer that fell back. Its buffers, and those of the
sequence-parallel TLX workspace (SGLANG_USE_TLX_SP_COLLECTIVES), are raw HIP allocations outside PyTorch's
allocator, so destroying the TP group must unmap and free them.
"""

import multiprocessing as mp
import os
import socket
import sys
import traceback
import types
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD = 2
FAILING_RANK = 1
# Setup is a few seconds; a hang is what this bounds.
TIMEOUT_S = 300


def _open_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _inputs(rank):
    # Small integers: every summation order gives the same bf16 sum, so the fallback can be compared exactly.
    x = (torch.arange(4096, device="cuda") % 7 + rank).to(torch.bfloat16)
    ref = sum((torch.arange(4096) % 7 + r) for r in range(WORLD)).to(torch.bfloat16)
    return x, ref.cuda()


def _scenario_patches(name, rank, workspaces):
    from sglang.kernels.ops.communication import tlx as tlx_comm
    from sglang.kernels.ops.communication.tlx_collectives_hip_ipc import (
        HipIpcWorkspace,
    )

    init = HipIpcWorkspace.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        workspaces.append(self)

    patches = [mock.patch.object(HipIpcWorkspace, "__init__", recording_init)]
    if rank != FAILING_RANK:
        return patches
    if name == "unsupported":
        patches.append(
            mock.patch.object(tlx_comm, "collectives_supported", return_value=False)
        )
    elif name == "alloc":
        # The second allocation fails, so a partial setup is left to free, before the handle exchange.
        alloc = HipIpcWorkspace._uncached_alloc
        calls = []

        def failing_alloc(self, nbytes):
            calls.append(nbytes)
            if len(calls) == 2:
                raise RuntimeError("injected allocation failure")
            return alloc(self, nbytes)

        patches.append(
            mock.patch.object(HipIpcWorkspace, "_uncached_alloc", failing_alloc)
        )
    elif name == "map":
        # After the handle exchange, with the peer's mapping of this rank's buffers already made.
        patches.append(
            mock.patch.object(
                HipIpcWorkspace,
                "_open_peers",
                side_effect=RuntimeError("injected mapping failure"),
                autospec=True,
            )
        )
    return patches


def _run_scenario(name, rank, cpu_group, failures):
    from sglang.srt.distributed.device_communicators.tlx_all_reduce import (
        maybe_create_tlx_all_reduce,
    )

    workspaces = []
    patches = _scenario_patches(name, rank, workspaces)
    for p in patches:
        p.start()
    try:
        comm = maybe_create_tlx_all_reduce(
            group=cpu_group, device=torch.device("cuda", rank), world_size=WORLD
        )
    finally:
        for p in reversed(patches):
            p.stop()
    x, ref = _inputs(rank)
    if name == "ok":
        if comm is None:
            failures.put(f"{name}, rank {rank}: no TLX all-reduce on a healthy group")
            return
        if not torch.equal(comm.all_reduce(x), ref):
            failures.put(f"{name}, rank {rank}: wrong TLX sum")
        comm.close()
        return
    if comm is not None:
        failures.put(
            f"{name}, rank {rank}: kept TLX after a failure on rank {FAILING_RANK}"
        )
    leaked = [w for w in workspaces if not w._closed or w._owned or w._opened]
    if leaked:
        failures.put(f"{name}, rank {rank}: partial setup not freed")
    fallback = x.clone()
    dist.all_reduce(fallback)
    if not torch.equal(fallback, ref):
        failures.put(f"{name}, rank {rank}: wrong fallback sum")


def _worker(rank, port, failures):
    try:
        os.environ["SGLANG_USE_TLX_ALLREDUCE"] = "1"
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
        )
        cpu_group = dist.new_group(backend="gloo")
        for name in ("ok", "unsupported", "alloc", "map", "ok"):
            _run_scenario(name, rank, cpu_group, failures)
        dist.destroy_process_group()
    except Exception:
        failures.put(f"rank {rank}: {traceback.format_exc()}")


_HIP_COUNTED = (
    "hipExtMallocWithFlags",
    "hipFree",
    "hipIpcOpenMemHandle",
    "hipIpcCloseMemHandle",
)


class _CountingHip:
    """The workspace's HIP library, counting the successful calls that allocate, free, map and unmap."""

    def __init__(self, lib, counts):
        self._lib, self._counts = lib, counts

    def __getattr__(self, name):
        fn = getattr(self._lib, name)
        if name not in _HIP_COUNTED:
            return fn

        def call(*args):
            status = fn(*args)
            if status == 0:
                self._counts[name] = self._counts.get(name, 0) + 1
            return status

        return call


def _counting_hip(counts):
    """Patch every HIP IPC workspace made inside it to count into ``counts``."""
    from sglang.kernels.ops.communication.tlx_collectives_hip_ipc import (
        HipIpcWorkspace,
    )

    init = HipIpcWorkspace.__init__

    def counting_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._hip = _CountingHip(self._hip, counts)

    return mock.patch.object(HipIpcWorkspace, "__init__", counting_init)


def _check_balanced(rank, counts, failures):
    allocs, frees = counts.get("hipExtMallocWithFlags", 0), counts.get("hipFree", 0)
    opens = counts.get("hipIpcOpenMemHandle", 0)
    closes = counts.get("hipIpcCloseMemHandle", 0)
    if not (allocs == frees > 0 and opens == closes > 0):
        failures.put(
            f"rank {rank}: {allocs} allocations, {frees} frees, {opens} mappings, {closes} unmappings"
        )


def _init_world(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )


def _teardown_worker(rank, port, rounds, failures):
    try:
        os.environ["SGLANG_USE_TLX_ALLREDUCE"] = "1"
        _init_world(rank, port)
        from sglang.srt.distributed import parallel_state as ps

        counts = {}
        x, ref = _inputs(rank)
        with _counting_hip(counts):
            for i in range(rounds):
                group = ps.init_model_parallel_group(
                    [list(range(WORLD))],
                    local_rank=rank,
                    backend="nccl",
                    use_custom_allreduce=True,
                    use_quick_allreduce=False,
                    group_name=f"tlx_teardown_{i}",
                )
                if group.tlx_ar_comm is None:
                    failures.put(f"rank {rank}, round {i}: no TLX all-reduce")
                    return
                if not torch.equal(group.tlx_ar_comm.all_reduce(x), ref):
                    failures.put(f"rank {rank}, round {i}: wrong TLX sum")
                group.destroy()
        _check_balanced(rank, counts, failures)
        dist.destroy_process_group()
    except Exception:
        failures.put(f"rank {rank}: {traceback.format_exc()}")


SP_WORLD = 4
# Successive TP layouts of the same 4 processes: one group of 4, then two groups of 2, then two groups of 2 with
# other members, so a workspace kept from a destroyed group would pull from the wrong peers or rank count.
SP_LAYOUTS = ([[0, 1, 2, 3]], [[0, 1], [2, 3]], [[0, 2], [1, 3]])


def _sp_teardown_worker(rank, port, failures):
    try:
        os.environ["SGLANG_USE_TLX_SP_COLLECTIVES"] = "1"
        os.environ["SGLANG_TLX_SP_WORKSPACE_MB"] = "8"
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=SP_WORLD,
        )
        from sglang.srt.distributed import parallel_state as ps
        from sglang.srt.rocm_muse_spark import sequence_parallel as sp

        counts = {}
        # Tagged with the global rank, so the gather shows which processes it read.
        shard = torch.full((64, 1024), rank + 1, device="cuda", dtype=torch.bfloat16)
        with _counting_hip(counts):
            for i, layout in enumerate(SP_LAYOUTS):
                group = ps.init_model_parallel_group(
                    layout,
                    local_rank=rank,
                    backend="nccl",
                    use_custom_allreduce=False,
                    group_name=f"tlx_sp_teardown_{i}",
                )
                parts = [torch.empty_like(shard) for _ in range(group.world_size)]
                dist.all_gather(parts, shard, group=group.device_group)
                ref = torch.cat(parts)
                tp = types.SimpleNamespace(tp_group=group)
                no_rccl = AssertionError("the gather fell back to RCCL")
                with (
                    mock.patch.object(sp, "get_parallel", return_value=tp),
                    mock.patch.object(
                        group, "all_gather_into_tensor", side_effect=no_rccl
                    ),
                ):
                    sp._make_tlx_workspace()
                    if sp._tlx_ws is None:
                        failures.put(f"rank {rank}, layout {layout}: no SP workspace")
                        return
                    got = sp.sp_gather(shard, ref.shape[0])
                if not torch.equal(got, ref):
                    failures.put(f"rank {rank}, layout {layout}: TLX gather != RCCL")
                group.destroy()
                if sp._tlx_ws is not None:
                    failures.put(f"rank {rank}, layout {layout}: SP workspace kept")
        _check_balanced(rank, counts, failures)
        dist.destroy_process_group()
    except Exception:
        failures.put(f"rank {rank}: {traceback.format_exc()}")


def _run_ranks(target, *args, world=WORLD):
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    port = _open_port()
    procs = [
        ctx.Process(target=target, args=(rank, port, *args, failures))
        for rank in range(world)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=TIMEOUT_S)
    hung = [rank for rank, p in enumerate(procs) if p.is_alive()]
    for p in procs:
        if p.is_alive():
            p.kill()
    found = []
    while not failures.empty():
        found.append(failures.get())
    assert not hung, f"rank(s) {hung} did not finish in {TIMEOUT_S} s: {found}"
    assert all(p.exitcode == 0 for p in procs), found
    assert not found, "\n".join(found)


def _tlx_collectives_supported():
    from sglang.kernels.ops.communication import tlx as tlx_comm

    return tlx_comm.collectives_supported(torch.device("cuda", 0))


def _skip_unless_supported(world=WORLD):
    if not is_hip():
        pytest.skip("ROCm TLX collectives")
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    if not _tlx_collectives_supported():
        pytest.skip("needs gfx950 and a TLX that keeps volatile spin loops")


def test_setup_is_all_or_nothing():
    _skip_unless_supported()
    _run_ranks(_worker)


def test_group_destroy_frees_the_buffers():
    """Repeated create / reduce / destroy of a group in one process: every HIP allocation and peer mapping the TLX
    all-reduce makes is freed and unmapped by GroupCoordinator.destroy."""
    _skip_unless_supported()
    _run_ranks(_teardown_worker, 3)


def test_group_destroy_frees_the_sp_workspace():
    """The same for the sequence-parallel TLX workspace that the TP group's model creates at load, and a TP group
    re-created with another size or membership gathers from its own ranks, as RCCL does."""
    _skip_unless_supported(SP_WORLD)
    _run_ranks(_sp_teardown_worker, world=SP_WORLD)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
