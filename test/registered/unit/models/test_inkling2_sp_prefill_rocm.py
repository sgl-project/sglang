"""Inkling2 ROCm prefill sequence parallelism (inkling2_sp_hip): a short convolution run on each rank's window
must give, on the rank's block rows, the full-row path's output bitwise, and after the end-of-step sync every
rank's conv cache must equal the full-row cache bitwise; a following full-row chunk from the synced cache must
match too. Covered: a sequence whose last rows straddle a rank boundary, sequences shorter than the halo (fresh and
continuation chunks), a prefix-cache track snapshot straddling a boundary, padding rows (T % W != 0), the residual
epilogue, and the step captured in a CUDA graph with the PyNccl sync."""

import contextlib
import multiprocessing
import socket
import time
import types
import unittest

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

HIDDEN, WIDTH, SHARD = 4608, 4, 256


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _layout(world):
    """(lens, prefix lens, track rows per sequence or None): T = W * SHARD - 3 rows, so the last block pads."""
    tokens = world * SHARD - 3
    # seq 0 ends at row SHARD + 1: its last 3 rows straddle the first rank boundary
    lens = [SHARD + 2, 2, 1, 2, 100, 1, 2]
    lens.append(tokens - sum(lens))
    prefix = [50, 7, 0, 0, 30, 0, 4, 900]
    track = [None] * len(lens)
    track[0] = [SHARD - 2, SHARD - 1, SHARD]  # straddles the boundary
    start7 = sum(lens[:7])
    track[7] = [start7 + 10, start7 + 11, start7 + 12]
    return lens, prefix, track


class _Nccl:
    """Stands in for the group's PyNccl communicator in eager steps (exact sum)."""

    def change_state(self, enable):
        return contextlib.nullcontext()

    def all_reduce(self, t):
        dist.all_reduce(t)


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
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip
    from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
    from sglang.srt.models.inkling_common.kernels.sconv import (
        HIS_PREFIX,
        fused_extend_sconv_metadata,
    )
    from sglang.srt.models.inkling_common.sconv import SconvType

    dev = torch.device("cuda", rank)
    gloo = dist.new_group(backend="gloo")
    # The server makes the GPU torch's default device; QuickRsAg must still build its IPC handles on the host.
    torch.set_default_device(dev)
    try:
        qr = quick_rs_ag_hip.QuickRsAg(gloo, world * 64 * HIDDEN * 2)
        halo = qr.reduce_scatter(
            torch.ones(world * 64, HIDDEN, dtype=torch.bfloat16), halo_rows=sp_hip.HALO
        )
        block = halo[:64] if rank == 0 else halo[sp_hip.HALO :]
        full = qr.all_gather(block.contiguous(), level=quick_rs_ag_hip.RAW)
        torch.cuda.synchronize()
        assert torch.all(full == world), "RS / AG with the GPU as default device"
        qr.close()
    finally:
        torch.set_default_device(None)

    lens, prefix, track = _layout(world)
    tokens, batch = sum(lens), len(lens)
    slots = torch.arange(3, 3 + 2 * batch, 2, device=dev, dtype=torch.int32)
    track_dst = torch.arange(20, 20 + batch, device=dev, dtype=torch.int64)
    track_mask = torch.tensor([t is not None for t in track], device=dev)
    track_rows = torch.tensor(
        [t if t is not None else [0] * (WIDTH - 1) for t in track],
        device=dev,
        dtype=torch.int64,
    )

    def meta_for(lens_, prefix_):
        qsl, his, pre = fused_extend_sconv_metadata(
            B=batch, T=sum(lens_), cache_indices=slots, his_mode=HIS_PREFIX,
            extend_seq_lens=torch.tensor(lens_, device=dev, dtype=torch.int32),
            his_src=torch.tensor(prefix_, device=dev, dtype=torch.int32),
        )  # fmt: skip
        return types.SimpleNamespace(
            precomputed=pre, query_start_loc=qsl, has_initial_state=his, cache_indices=slots,
            track_conv_indices=track_rows, track_cache_indices=track_dst,
        )  # fmt: skip

    def module(meta, cache):
        m = ShortConvolution(
            HIDDEN, WIDTH, SconvType.MLP, layer_id=0, tp_rank=0, tp_size=1
        ).to(dev)
        g = torch.Generator(device=dev).manual_seed(5)
        m.weight.data.copy_(torch.randn(m.weight.shape, generator=g, device=dev) * 0.3)
        m._conv_state = lambda fb: meta
        m._sconv_cache = lambda: cache
        return m

    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, mamba_track_mask=track_mask
    )
    # the same on every rank: the inputs and caches are replicated
    g = torch.Generator(device=dev).manual_seed(11)
    x = torch.randn(tokens, HIDDEN, device=dev, generator=g).bfloat16()
    attn = torch.randn(tokens, HIDDEN, device=dev, generator=g).bfloat16()
    part = torch.randn(tokens, HIDDEN, device=dev, generator=g)
    cache0 = torch.randn(32, WIDTH - 1, HIDDEN, device=dev, generator=g).bfloat16()
    comms = types.SimpleNamespace(
        world=world, rank=rank, pynccl=_Nccl(), max_tokens=world * SHARD
    )
    failures = []

    def report(name, ok):
        bad = torch.tensor([int(not ok)], device=dev)
        dist.all_reduce(bad)
        if bad.item():
            failures.append(f"{name}: {bad.item()} of {world} ranks")

    for residual in (False, True):
        meta = meta_for(lens, prefix)
        c_ref, c_sp = cache0.clone(), cache0.clone()
        ref = module(meta, c_ref)(
            x, None, fb, residual=(attn, part) if residual else None
        )
        step = sp_hip._build_step(comms, tokens, meta, track_dst, track_mask)
        res = (step.window(attn), step.window(part)) if residual else None
        out = module(meta, c_sp)(step.window(x), None, fb, residual=res, sp=step)
        step.sync_conv_states()
        lo, hi = rank * step.shard, min((rank + 1) * step.shard, tokens)
        report(
            f"{residual=} block output",
            torch.equal(step.block(out)[: hi - lo], ref[lo:hi]),
        )
        report(f"{residual=} synced cache", torch.equal(c_sp, c_ref))
        # the next chunk on the full-row path, from each cache
        lens2 = [4] * batch
        meta2 = meta_for(lens2, [p + n for p, n in zip(prefix, lens)])
        x2 = torch.randn(sum(lens2), HIDDEN, device=dev, generator=g).bfloat16()
        fb2 = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mamba_track_mask=torch.zeros_like(track_mask),
        )
        meta2.track_conv_indices = None
        report(
            f"{residual=} next chunk",
            torch.equal(
                module(meta2, c_sp)(x2, None, fb2), module(meta2, c_ref)(x2, None, fb2)
            ),
        )

    # one SP conv step and the PyNccl sync captured in a CUDA graph, as the prefill graph captures them
    comms.pynccl = PyNcclCommunicator(group=gloo, device=rank)
    meta = meta_for(lens, prefix)
    c_ref, c_sp = cache0.clone(), cache0.clone()
    ref = module(meta, c_ref)(x, None, fb)
    m_sp = module(meta, c_sp)
    xw = x.clone()

    def sp_step():
        step = sp_hip._build_step(comms, tokens, meta, track_dst, track_mask)
        out = m_sp(step.window(xw), None, fb, sp=step)
        step.sync_conv_states()
        return step, out

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        sp_step()  # JIT and autotune outside the capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step, out = sp_step()
    c_sp.copy_(cache0)
    graph.replay()
    torch.cuda.synchronize()
    lo, hi = rank * step.shard, min((rank + 1) * step.shard, tokens)
    report("graph block output", torch.equal(step.block(out)[: hi - lo], ref[lo:hi]))
    report("graph synced cache", torch.equal(c_sp, c_ref))
    _check_step_collectives(rank, world, comms.pynccl, gloo, report)
    assert not failures, failures


def _check_step_collectives(rank, world, pynccl, gloo, report):
    """One step's collective sequence (per layer AG RS AG RS on the layers' QuickRsAg, then the final hidden
    gather) repeated across steps, eager and from one captured graph replayed: every step's calls stay legal and
    the final hidden rows come back exact."""
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip

    dev = torch.device("cuda", rank)
    shard, tokens = 64, world * 64 - 1
    comms = types.SimpleNamespace(
        world=world, rank=rank, pynccl=pynccl,
        layers=quick_rs_ag_hip.QuickRsAg(gloo, world * shard * 3 * HIDDEN * 2),
    )  # fmt: skip
    step = sp_hip.SpStep(
        comms=comms, tokens=tokens, shard=shard, offset=0, block_start=0 if rank == 0 else sp_hip.HALO,
        conv={}, query_start_loc=torch.zeros(2, dtype=torch.int32, device=dev),
        slots=torch.zeros(1, dtype=torch.int64, device=dev), owned=torch.ones(1, dtype=torch.bool, device=dev),
        track_rows=None, staged=[],
    )  # fmt: skip
    rows = torch.arange(world * shard, device=dev, dtype=torch.float32)
    hidden = (rows[:, None] + torch.arange(HIDDEN, device=dev)[None] % 7).bfloat16()
    block = hidden[rank * shard : (rank + 1) * shard].contiguous()
    partial = torch.ones(tokens, HIDDEN, device=dev, dtype=torch.bfloat16)

    def one_step():
        for _ in range(2):  # two layers
            step.gather(block[None])
            step.reduce_scatter(partial)
            step.gather_rows(block, block[:, :256].contiguous())
            step.reduce_scatter(partial)
        return step.gather_hidden(block)

    for i in range(2):
        report(f"eager step {i} final hidden", torch.equal(one_step(), hidden[:tokens]))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        out = one_step()
    torch.cuda.current_stream().wait_stream(side)
    for i in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        report(f"replay {i} final hidden", torch.equal(out, hidden[:tokens]))
    report("eager step after replays", torch.equal(one_step(), hidden[:tokens]))
    comms.layers.close()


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


class TestInkling2SpPrefillConv(CustomTestCase):
    def _world(self, world):
        if not quick_rs_ag_hip.supported(world) or torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} gfx94x / gfx95x GPUs")
        _spawn(self, world)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


if __name__ == "__main__":
    unittest.main()
