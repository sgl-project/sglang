# SPDX-License-Identifier: Apache-2.0
"""PP4 split-ready and slot correctness on four peer-accessible ROCm GPUs.

torchrun --standalone --nproc-per-node=4 test/manual/distributed/test_m31_pp_sdma.py

The runtime includes pattern generation and verification. It is not a benchmark.
"""

import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

MIB = 1 << 20
WIDTH = 6144
MASK = (1 << 32) - 1
START = (1 << 32) - 4
# Repeated shape and contents, changing contents at the same shapes and two
# full rotations of three slots. 1,491 rows reproduces the first C240 relay.
ROWS = (1491, 2048, 8192, 2048, 16384, 1491, 2048, 8192)
FEATURES = (1, 2, 4)


def _pattern(rows, message, plane, device):
    words = torch.arange(rows * (WIDTH // 2), device=device, dtype=torch.int32)
    words.add_(0x10000000 + message * 0x101010 + plane * 0x10001)
    return words.view(rows, -1).view(torch.bfloat16)


def _seed_wrap(channel, device):
    from sglang.srt.distributed.device_communicators.pp_sdma import (
        _AUX_READY,
        _CONSUMED,
        _HEADER,
        _READY,
    )

    # Simulate the last retired ticket in each slot, not 4 billion transfers.
    channel.sent = channel.received = START
    header = channel.buffer[: channel.slots * _HEADER].view(torch.int32)
    for slot in range(channel.slots):
        first = START + (slot - START) % channel.slots
        previous = first + 1 - channel.slots
        for flag in (_READY, _AUX_READY, _CONSUMED):
            header[(slot * _HEADER + flag) // 4] = previous - (1 << 32)
    torch.cuda.synchronize(device)
    dist.barrier()


def _exercise(channel, device, rank):
    # All CPU envelopes outlive their Gloo sends. Do not retain outgoing GPU
    # buffers. The sender must record their use on its private stream.
    pending = []
    checks = []
    ready_events = 0
    checked_bytes = 0
    oversized = 0

    for step, rows in enumerate(ROWS):
        message = 0 if step == 5 else step  # exact replay with a fresh ticket
        ticket = (START + step + 1) & MASK
        size = rows * WIDTH * 2
        if rank:
            wire = torch.empty(6, dtype=torch.int64)
            dist.recv(wire, src=rank - 1)
            if wire.tolist() != [step, rows, ticket, 0, size, 2 * size]:
                raise AssertionError(f"rank {rank} corrupt metadata {wire}")
            if step in (0, 4):
                # Let the producer queue the next ticket(s) before the ACK.
                time.sleep(0.001 * rank)
            incoming = [
                torch.empty((rows, planes * WIDTH), device=device, dtype=torch.bfloat16)
                for planes in (1, 1, FEATURES[rank - 1])
            ]
            entries = [(x, ticket, i * size) for i, x in enumerate(incoming)]
            ready = channel.receive(rank - 1, entries, aux_index=2)
            if (ready is not None) != channel.split_ready:
                raise AssertionError("unexpected auxiliary readiness protocol")
            if step == 3:
                # Replay the stale envelope at the uint32 wrap. No queue wait
                # or slot advancement is allowed on this rejected receive.
                try:
                    channel.receive(rank - 1, entries, aux_index=2)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("stale ticket accepted")
            states, residual, aux = incoming
            checked_bytes += sum(t.nbytes for t in incoming)
            for plane, tensor in enumerate((states, residual)):
                expected = _pattern(rows, message, plane, device)
                checks.append(
                    (tensor.view(torch.int32) == expected.view(torch.int32)).all()
                )
            # Main + residual are usable immediately. Only the first consumer
            # of DSpark features depends on the auxiliary completion event.
            if ready is not None:
                ready.wait()
                ready_events += 1
            for plane, tensor in enumerate(aux.split(WIDTH, dim=-1), 2):
                expected = _pattern(rows, message, plane, device)
                checks.append(
                    (tensor.view(torch.int32) == expected.view(torch.int32)).all()
                )
            del expected, tensor, entries, incoming
        else:
            states, residual, aux = (
                _pattern(rows, message, i, device) for i in range(3)
            )

        if rank < 3:
            if rank:
                extra = [
                    _pattern(rows, message, 2 + i, device)
                    for i in range(FEATURES[rank - 1], FEATURES[rank])
                ]
                aux = torch.cat([aux, *extra], dim=-1)
                del extra
            if rows == 16384:
                # A real 16K 6-plane relay fits 2048 MiB. Use aliases to
                # deliberately exceed one slot, even when three are reserved.
                too_large = [states] * (channel.capacity // size + 1)
                before = channel.sent
                if channel.send(rank + 1, too_large, aux_ordinal=1) is not None:
                    raise AssertionError("oversized 16K payload was queued")
                assert channel.sent == before
                oversized += 1
                del too_large
            host = torch.tensor([step, rows, ticket, 0, size, 2 * size])
            result = channel.send(
                rank + 1, [states, host, residual, states[:1], aux], aux_ordinal=4
            )
            if result is None:
                raise AssertionError(f"rank {rank} unexpected fallback at {rows} rows")
            offsets, seq, done = result
            if offsets != {0: 0, 2: size, 4: 2 * size} or seq != ticket:
                raise AssertionError(
                    f"rank {rank} wrong offsets/ticket {offsets} {seq}"
                )
            pending.append((dist.isend(host, dst=rank + 1), host, done))

        del states, residual, aux
        # Pressure the caching allocator before waiting on any send events.
        torch.empty((rows, WIDTH), device=device, dtype=torch.bfloat16).fill_(-1)

    for work, _, done in pending:
        work.wait()
        done.wait()
    torch.cuda.synchronize(device)
    if checks and not torch.stack(checks).all().item():
        raise AssertionError(
            f"rank {rank} bitwise failures {torch.stack(checks).tolist()}"
        )
    assert channel.sent - START == (len(ROWS) if rank < 3 else 0)
    assert channel.received - START == (len(ROWS) if rank else 0)
    return checked_bytes, ready_events, oversized


def run(rank, device):
    from sglang.srt.distributed.device_communicators.pp_sdma import (
        _HEADER,
        PipelineSDMA,
    )
    from sglang.srt.environ import envs

    for slots in (1, 3):
        for split in (False, True):
            with (
                envs.SGLANG_PP_SDMA_BUF_MB.override(2048),
                envs.SGLANG_PP_SDMA_MIN_MB.override(16),
                envs.SGLANG_PP_SDMA_SPLIT_READY.override(split),
                envs.SGLANG_PP_SDMA_SLOTS.override(slots),
                envs.SGLANG_PP_SDMA_TIMING.override(False),
            ):
                channel = PipelineSDMA.create(dist.group.WORLD, device)
            if channel is None:
                raise RuntimeError("PP SDMA unavailable, refusing to pass via fallback")
            assert (channel.slots, channel.split_ready) == (slots, split)
            # Uncached HIP allocations are outside torch's caching allocator.
            billed = slots * (_HEADER + (2048 * MIB if rank else 0))
            assert channel.buffer.nbytes == billed
            _seed_wrap(channel, device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.monotonic()
            checked, events, oversized = _exercise(channel, device, rank)
            peak = torch.cuda.max_memory_allocated(device)
            reports = [None] * 4
            dist.all_gather_object(reports, (checked, events, oversized, billed, peak))
            channel.close()
            del channel
            if rank == 0:
                byte_counts, waits, fallbacks, sizes, peaks = zip(*reports)
                assert sum(waits) == (len(ROWS) * 3 if split else 0)
                assert sum(fallbacks) == 3
                assert sum(byte_counts) == sum(ROWS) * WIDTH * 2 * (3 + 4 + 6)
                print(
                    "PASS PP4 SDMA "
                    + json.dumps(
                        {
                            "split": split,
                            "slots": slots,
                            "transfers": 3 * len(ROWS),
                            "checked_bytes": sum(byte_counts),
                            "aux_waits": sum(waits),
                            "oversized_16k": sum(fallbacks),
                            "sdma_bytes_per_rank": sizes,
                            "torch_peak_mib": max(peaks) // MIB,
                            "test_ms": round((time.monotonic() - start) * 1000),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    if not torch.version.hip or int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("Use torchrun with 4 ROCm workers")
    gpu = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(gpu)
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        run(dist.get_rank(), gpu)
    finally:
        dist.destroy_process_group()
