# SPDX-License-Identifier: Apache-2.0
"""Run on one ROCm host with four peer-accessible GPUs.

torchrun --standalone --nproc-per-node=4 test/manual/distributed/test_m31_pp_sdma.py
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def _payload(ticket):
    # Exercise 256-byte alignment between large tensors of different dtypes.
    gen = torch.Generator().manual_seed(9390 + ticket)
    return [
        torch.randint(256, (size,), generator=gen, dtype=torch.uint8).view(dtype)
        for size, dtype in (
            ((17 << 20) + 6, torch.bfloat16),
            ((18 << 20) + 5, torch.uint8),
        )
    ]


def run(rank, device):
    from sglang.srt.distributed.device_communicators.pp_sdma import PipelineSDMA

    channel = PipelineSDMA.create(dist.group.WORLD, device)
    if channel is None:
        raise RuntimeError("PP SDMA unavailable, refusing to pass via fallback")

    rounds = 3
    expected = [_payload(ticket) for ticket in range(1, rounds + 1)]
    actual = [
        [v.to(device) if rank == 0 else torch.empty_like(v, device=device) for v in msg]
        for msg in expected
    ]
    offsets = {0: 0, 2: (expected[0][0].nbytes + 255) & ~255}
    pending = []
    # No synchronization between tickets. Each middle stage forwards the
    # received buffers directly, testing the consumer -> producer stream edge.
    for ticket, (states, residual) in enumerate(actual, 1):
        host = torch.tensor([ticket, offsets[0], offsets[2], 17 * ticket])
        if rank:
            wire = torch.empty_like(host)
            dist.recv(wire, src=rank - 1)
            if not torch.equal(wire, host):
                raise AssertionError(f"rank {rank} unexpected Gloo metadata {wire}")
            seq, first, second, _ = wire.tolist()
            channel.receive(
                rank - 1, [(states, seq, first), (residual, seq, second)]
            )
        if rank < 3:
            result = channel.send(rank + 1, [states, host, residual, states[:4]])
            if result is None:
                raise AssertionError(f"rank {rank} SDMA send fell back")
            sent_offsets, seq, event = result
            if sent_offsets != offsets or seq != ticket:
                raise AssertionError(f"rank {rank} bad offsets/ticket {sent_offsets} {seq}")
            host[:3] = torch.tensor([seq, sent_offsets[0], sent_offsets[2]])
            pending.append((dist.isend(host, dst=rank + 1), host, event))

    for work, _, event in pending:
        work.wait()
        event.wait()
    torch.cuda.synchronize(device)
    errors = []
    for ticket, (want, got) in enumerate(zip(expected, actual), 1):
        for idx, (ref, val) in enumerate(zip(want, got)):
            if not torch.equal(ref.view(torch.uint8), val.view(torch.uint8).cpu()):
                errors.append((ticket, idx))
    counts = (channel.sent, channel.received)
    if counts != (rounds if rank < 3 else 0, rounds if rank else 0):
        errors.append(("tickets", counts))
    reports = [None] * 4
    dist.all_gather_object(reports, errors)
    channel.close()
    if any(reports):
        raise AssertionError(f"PP SDMA errors by stage {reports}")
    if rank == 0:
        print("PASS PP4 SDMA 0->1->2->3, 3 tickets, 18 byte-exact receives", flush=True)


if __name__ == "__main__":
    if not torch.version.hip or int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("Use torchrun with 4 ROCm workers")
    os.environ.setdefault("SGLANG_PP_SDMA_BUF_MB", "64")
    os.environ.setdefault("SGLANG_PP_SDMA_MIN_MB", "16")
    gpu = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(gpu)
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        run(dist.get_rank(), gpu)
    finally:
        dist.destroy_process_group()
