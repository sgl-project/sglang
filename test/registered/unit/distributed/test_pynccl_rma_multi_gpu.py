"""Multi-GPU test for the one-sided NCCL RMA bindings on PyNcclCommunicator.

Two ranks run a bounded-credit ring over a symmetric window: rank 0 writes each
message into a peer slot with put_signal, rank 1 waits for the signal on its
stream, copies the slot out and returns the credit with signal. More messages
than slots means a slot is reused only after the credit comes back, so a wrong
binding (argument order, struct layout, window handle) shows up as a hang or as
corrupted payloads.

Run directly with:
    CUDA_VISIBLE_DEVICES=0,1 python3 \
        test/registered/unit/distributed/test_pynccl_rma_multi_gpu.py
"""

import os
import unittest
from multiprocessing.queues import SimpleQueue

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    allocate_symmetric_window,
)
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="2-gpu-large")

_WORLD = 2
_NUM_SLOTS = 2
_SLOT_BYTES = 1 << 20
_NUM_MESSAGES = 7
_SLOT_NUMEL = _SLOT_BYTES // 4


def _payload(index: int, device: torch.device) -> torch.Tensor:
    return torch.arange(_SLOT_NUMEL, dtype=torch.int32, device=device) + index * 7919


def _run_credit_ring(rank: int, port: int, unsupported: SimpleQueue) -> None:
    # Symmetric windows need cuMem-backed ncclMemAlloc.
    os.environ["NCCL_CUMEM_ENABLE"] = "1"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_WORLD,
    )
    try:
        comm = PyNcclCommunicator(group=dist.group.WORLD, device=device, num_rma_ctx=1)
        if not comm.supports_rma:
            unsupported.put(rank)
            return
        buf, window = allocate_symmetric_window(comm, _NUM_SLOTS * _SLOT_BYTES)
        slots = buf.view(torch.int32).view(_NUM_SLOTS, _SLOT_NUMEL)
        stream = torch.cuda.Stream(device=device)
        peer = 1 - rank
        received = []
        with torch.cuda.stream(stream):
            for index in range(_NUM_MESSAGES):
                slot = index % _NUM_SLOTS
                if rank == 0:
                    if index >= _NUM_SLOTS:
                        comm.wait_signal(peer=peer, stream=stream)
                    slots[slot].copy_(_payload(index, device))
                    comm.put_signal(
                        slots[slot],
                        peer=peer,
                        peer_window=window,
                        peer_offset=slot * _SLOT_BYTES,
                        stream=stream,
                    )
                else:
                    comm.wait_signal(peer=peer, stream=stream)
                    received.append(slots[slot].clone())
                    comm.signal(peer=peer, stream=stream)
            if rank == 0:
                # Drain the credits still in flight in one batched wait.
                comm.wait_signal(peer=peer, op_cnt=_NUM_SLOTS, stream=stream)
        stream.synchronize()
        for index, tensor in enumerate(received):
            torch.testing.assert_close(tensor, _payload(index, device), rtol=0, atol=0)
        dist.barrier()
        del slots, buf
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch.cuda.device_count() < _WORLD, "needs 2 CUDA devices")
class TestPyNcclRmaMultiGpu(CustomTestCase):
    def test_put_signal_credit_ring(self):
        # A runner whose NCCL lacks one-sided RMA has to report a skip: the
        # workers return before any transfer, so a pass would be empty.
        unsupported = mp.get_context("spawn").SimpleQueue()
        mp.spawn(
            _run_credit_ring,
            args=(get_open_port(), unsupported),
            nprocs=_WORLD,
            join=True,
        )
        if not unsupported.empty():
            raise unittest.SkipTest("NCCL without one-sided RMA")


if __name__ == "__main__":
    unittest.main()
