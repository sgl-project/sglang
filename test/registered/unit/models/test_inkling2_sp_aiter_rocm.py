"""Inkling2 prefill SP (inkling2_sp_hip) on AITER's FlyDSLQuickRsAg (ROCm/aiter#9522). Where AITER has it and it
serves the group, _Comms, built as the server builds it (the GPU as torch's default device), runs the layers'
collectives on it. Through SpStep: every gather (rows, stacked rows, the FP8 attention input, the MoE parts) is
bitwise the concatenation of the ranks' blocks; the INT4 reduce-scatter's block rows are no further from the exact
sum than QuickRsAg's (at most 1.1x), sums of ones and of padding rows are exact, and halo rows are bitwise their
owner's; one step's calls replayed from a CUDA graph are bitwise the eager calls. Skips where AITER lacks
FlyDSLQuickRsAg."""

import multiprocessing
import os
import socket
import time
import types
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

HIDDEN, SHARD, TOP_K = 4608, 256, 8


def _aiter_rs_ag():
    try:
        from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickRsAg
    except ImportError:
        return None
    return FlyDSLQuickRsAg


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _run(rank, world, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        _check(rank, world)
    finally:
        dist.destroy_process_group()


def _check(rank, world):
    from sglang.kernels.ops.quantization import inkling2_fp8_rows
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip

    dev, halo = torch.device("cuda", rank), sp_hip.HALO
    gloo = dist.new_group(backend="gloo")
    group = types.SimpleNamespace(
        world_size=world, rank_in_group=rank, cpu_group=gloo,
        require_pynccl_comm=lambda name: PyNcclCommunicator(group=gloo, device=rank),
    )  # fmt: skip
    # The server makes the GPU torch's default device before it builds the collectives.
    torch.set_default_device(dev)
    try:
        start = time.monotonic()
        parallel = types.SimpleNamespace(attn_tp_group=group)
        with (
            mock.patch.object(sp_hip, "get_parallel", return_value=parallel),
            mock.patch.dict(os.environ, {"ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"}),
        ):
            comms = sp_hip._Comms(world * SHARD, HIDDEN, TOP_K)
        print(f"rank {rank}: _Comms built in {time.monotonic() - start:.1f} s")
    finally:
        torch.set_default_device(None)
    assert isinstance(comms.layers, sp_hip._AiterRsAg), type(comms.layers)

    tokens = world * SHARD - 3  # the last block pads
    step = sp_hip.SpStep(
        comms=comms, tokens=tokens, shard=SHARD, offset=0 if rank == 0 else rank * SHARD - halo,
        block_start=0 if rank == 0 else halo, conv={},
        query_start_loc=torch.zeros(2, dtype=torch.int32, device=dev),
        slots=torch.zeros(1, dtype=torch.int64, device=dev), owned=torch.ones(1, dtype=torch.bool, device=dev),
        track_rows=None, staged=[],
    )  # fmt: skip
    failures = []

    def report(name, ok):
        bad = torch.tensor([int(not ok)], device=dev)
        dist.all_reduce(bad)
        if bad.item():
            failures.append(f"{name}: {bad.item()} of {world} ranks")

    def per_rank(seed, make):
        """Every rank's input, the same on every rank."""
        return [
            make(torch.Generator(device=dev).manual_seed(seed + r))
            for r in range(world)
        ]

    def randn(*shape):
        return lambda g: torch.randn(shape, generator=g, device=dev).bfloat16()

    def moe_parts(g):
        return (
            torch.randint(0, 256, (SHARD, HIDDEN // 2), generator=g, device=dev, dtype=torch.uint8),
            torch.randint(0, 256, (SHARD, HIDDEN // 32), generator=g, device=dev, dtype=torch.uint8),
            torch.rand((SHARD, TOP_K), generator=g, device=dev),
            torch.randint(0, 384, (SHARD, TOP_K), generator=g, device=dev, dtype=torch.int32),
        )  # fmt: skip

    blocks = per_rank(100, randn(SHARD, HIDDEN))
    stacked = per_rank(200, randn(3, SHARD, HIDDEN))
    parts = per_rank(300, moe_parts)
    partials = per_rank(400, randn(tokens, HIDDEN))

    report(
        "row gather", torch.equal(step.gather(blocks[rank]), torch.cat(blocks)[:tokens])
    )
    report(
        "stacked row gather",
        torch.equal(step.gather(stacked[rank]), torch.cat(stacked, dim=1)[:, :tokens]),
    )
    packed = torch.cat([inkling2_fp8_rows.quantize_rows(b) for b in blocks])
    report(
        "FP8 attention-input gather",
        torch.equal(
            step.gather_attention_input(blocks[rank]),
            inkling2_fp8_rows.dequantize_rows(packed, HIDDEN)[:tokens],
        ),
    )
    gathered = step.gather_rows(*parts[rank])
    for i, name in enumerate(("q", "scale", "weights", "ids")):
        want = torch.cat([p[i] for p in parts])[:tokens]
        report(f"MoE parts gather, {name}", torch.equal(gathered[i], want))

    def own_block(window, r):
        return window[:SHARD] if r == 0 else window[halo:]

    window = step.reduce_scatter(partials[rank])
    exact = sum(p.float() for p in partials)
    exact = torch.nn.functional.pad(exact, (0, 0, 0, world * SHARD - tokens))
    ref = exact[rank * SHARD : (rank + 1) * SHARD]
    err = (own_block(window, rank).float() - ref).norm() / ref.norm()
    qr = quick_rs_ag_hip.QuickRsAg(gloo, comms.max_tokens * HIDDEN * 2)
    padded = torch.nn.functional.pad(partials[rank], (0, 0, 0, world * SHARD - tokens))
    qr_window = qr.reduce_scatter(padded, halo_rows=halo)
    qr_err = (own_block(qr_window, rank).float() - ref).norm() / ref.norm()
    print(
        f"rank {rank}: INT4 RS, rel L2 to the exact sum: {err:.4f}, QuickRsAg {qr_err:.4f}"
    )
    report("INT4 RS error at most 1.1x QuickRsAg's", err <= 1.1 * qr_err)
    windows = [torch.empty_like(window) for _ in range(world)]
    dist.all_gather(windows, window)
    if rank == 0:
        owner_rows = own_block(windows[1], 1)[:halo]
        halo_rows = window[SHARD:]
    else:
        owner_rows = own_block(windows[rank - 1], rank - 1)[-halo:]
        halo_rows = window[:halo]
    report("RS halo rows bitwise their owner's", torch.equal(halo_rows, owner_rows))
    ones = step.reduce_scatter(
        torch.ones(tokens, HIDDEN, dtype=torch.bfloat16, device=dev)
    )
    rows = step.offset + torch.arange(ones.shape[0], device=dev)
    want = torch.where(rows[:, None] < tokens, float(world), 0.0).expand_as(ones)
    report("RS of ones and padding rows exact", torch.equal(ones, want.bfloat16()))

    def one_step():
        """Two layers' calls (AG RS AG RS each), then the final hidden gather."""
        outs = []
        for _ in range(2):
            outs.append(step.gather(stacked[rank]))
            outs.append(step.reduce_scatter(partials[rank]))
            outs.extend(step.gather_rows(*parts[rank]))
            outs.append(step.reduce_scatter(partials[rank]))
        outs.append(step.gather_hidden(blocks[rank]))
        return outs

    eager = [t.clone() for t in one_step()]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = one_step()
    torch.cuda.current_stream().wait_stream(side)
    for i in range(2):
        for t in captured:
            t.zero_()
        graph.replay()
        torch.cuda.synchronize()
        same = all(torch.equal(a, b) for a, b in zip(captured, eager))
        report(f"graph replay {i} bitwise the eager step", same)

    torch.cuda.synchronize()
    dist.barrier()
    comms.layers.engine.close()
    qr.close()
    assert not failures, failures


def _spawn(test_case, world):
    port = _get_open_port()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_run, args=(rank, world, port)) for rank in range(world)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + 600
    for process in processes:
        process.join(max(0, deadline - time.monotonic()))
    if any(process.is_alive() for process in processes):
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        test_case.fail(f"world size {world} timed out")
    for rank, process in enumerate(processes):
        test_case.assertEqual(
            process.exitcode, 0, f"world size {world}: rank {rank} failed"
        )


class TestInkling2SpAiterRsAg(CustomTestCase):
    def _world(self, world):
        rs_ag = _aiter_rs_ag()
        if rs_ag is None:
            self.skipTest("AITER has no FlyDSLQuickRsAg (ROCm/aiter#9522)")
        if not rs_ag.supported(world) or torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} gfx950 GPUs over xGMI")
        _spawn(self, world)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


if __name__ == "__main__":
    unittest.main()
