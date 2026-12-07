"""The peer transport across four gfx950 GPUs: a ``PeerBuffer`` a rank, tagged
pairs (``Mailbox``) and sentinel words pushed to every peer and polled locally,
with launch tags from a host-bumped step epoch (``tag``) and the regions'
parity following the epoch, over several steps."""

import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-c-test-4-gpu-amd")

WORLD = 4
STEPS = 5
SLOT = 3
REGION = 4096  # bytes a parity: 4 pairs, then 4 sentinel words at 2048

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and torch.cuda.device_count() >= WORLD
        and "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs 4 gfx950 GPUs",
)


def _build(rank: int):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import Int64

    from sglang.kernels.mono.common.ops import CM_DEV, peer_bases, rsrc
    from sglang.kernels.mono.common.plan import THREADS
    from sglang.kernels.mono.common.sync import (
        Mailbox,
        poll_sent,
        preg,
        put_sent,
        sent_word,
    )
    from sglang.kernels.mono.common.tag import step_tag

    @flyc.kernel(name=f"mono_transport_test_r{rank}", known_block_size=[THREADS, 1, 1])
    def k(peers: Int64, epoch: Int64, half: Int64, out: Int64):
        bases = peer_bases(peers, WORLD)
        tag = step_tag(epoch, SLOT)
        c = {"mb": Mailbox(tag)}
        value = tag * 8 + rank
        if fx.thread_idx.x == 0:
            for q in range_constexpr(WORLD):
                c["mb"].put(preg(bases[q] + half, 0, "pairs"), rank, value)
                put_sent(preg(bases[q] + half, 2048, "cells"), rank, sent_word(value))
        got = c["mb"].poll(
            [(preg(bases[rank] + half, 0, "pairs"), src, 1) for src in range(WORLD)]
        )
        if fx.thread_idx.x == 0:
            cells = poll_sent(
                preg(bases[rank] + half, 2048, "cells"), list(range(WORLD))
            )
            for src in range_constexpr(WORLD):
                bo.buffer_store(got[src][0], rsrc(out), src, cache_modifier=CM_DEV)
                bo.buffer_store(
                    cells[src], rsrc(out), WORLD + src, cache_modifier=CM_DEV
                )

    @flyc.jit
    def launch(
        peers: Int64, epoch: Int64, half: Int64, out: Int64, stream=fx.Stream(None)
    ):
        k(peers, epoch, half, out).launch(grid=(1,), block=(THREADS,), stream=stream)

    return launch


def _worker(rank, port, out_dir):
    from sglang.kernels.mono.common.peer import PeerBuffer
    from sglang.kernels.mono.common.tag import tag_of

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    device = torch.device("cuda", rank)
    buf = PeerBuffer(2 * REGION, dist.group.WORLD, rank, WORLD, device)
    for parity in range(2):  # sentinel words start unwritten
        buf.bytes[parity * REGION + 2048 : (parity + 1) * REGION].fill_(0xFF)
    torch.cuda.synchronize()
    dist.barrier()
    launch = _build(rank)
    epoch = torch.zeros(1, dtype=torch.int32, device=device)
    out = torch.zeros(2 * WORLD, dtype=torch.int32, device=device)
    errors = []
    for step in range(1, STEPS + 1):
        epoch.add_(1)
        launch(
            buf.addresses.data_ptr(),
            epoch.data_ptr(),
            (step & 1) * REGION,
            out.data_ptr(),
            stream=torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        want = [tag_of(step, SLOT) * 8 + src for src in range(WORLD)]
        if out.tolist() != want + want:
            errors.append(f"step {step}: {out.tolist()} != {want + want}")
    dist.barrier()
    with open(os.path.join(out_dir, f"rank{rank}"), "w") as f:
        f.write("\n".join(errors))


def test_pairs_and_sentinel_words_reach_every_rank():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_worker, args=(port, out_dir), nprocs=WORLD, join=True)
        errors = [
            line
            for r in range(WORLD)
            for line in open(os.path.join(out_dir, f"rank{r}")).read().splitlines()
        ]
    assert errors == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
