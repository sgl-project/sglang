"""The TLX all-reduce (SGLANG_USE_TLX_ALLREDUCE) is set up on every rank of the group or on none: a setup failure
or an unsupported device on one rank must make every rank fall back, in bounded time, with nothing left mapped,
because a rank that kept TLX would spin forever waiting for a peer that fell back.
"""

import multiprocessing as mp
import os
import socket
import sys
import traceback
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
        torch.cuda.synchronize()
        dist.barrier(cpu_group)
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


def _tlx_collectives_supported():
    from sglang.kernels.ops.communication import tlx as tlx_comm

    return tlx_comm.collectives_supported(torch.device("cuda", 0))


@pytest.mark.skipif(not is_hip(), reason="ROCm TLX all-reduce")
def test_setup_is_all_or_nothing():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    if not _tlx_collectives_supported():
        pytest.skip("needs gfx950 and a TLX that keeps volatile spin loops")
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    port = _open_port()
    procs = [
        ctx.Process(target=_worker, args=(rank, port, failures))
        for rank in range(WORLD)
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
