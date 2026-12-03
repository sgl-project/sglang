"""Four-GPU VPP activation fences and TP reconstruction; no model weights."""

import tempfile
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.managers.scheduler_vpp_mixin import _snapshot_tensors


def _cuda_roundtrip(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        # Different communicators for the two activation directions, matching VPP.
        directed = []
        for _ in range(2):
            directed.append(
                [
                    (
                        dist.new_group(ranks, backend="gloo"),
                        dist.new_group(ranks, backend="nccl"),
                    )
                    for ranks in ([0, 2], [1, 3])
                ]
            )
        tp_groups = [
            (
                dist.new_group(ranks, backend="gloo"),
                dist.new_group(ranks, backend="nccl"),
            )
            for ranks in ([0, 1], [2, 3])
        ]
        lane, stage = rank % 2, rank // 2
        device = torch.device("cuda", rank)
        gather = object.__new__(GroupCoordinator)
        gather.world_size = 2
        gather.rank_in_group = lane
        gather.cpu_group, gather.device_group = tp_groups[stage]
        gather.device = device
        producer = torch.cuda.Stream()
        communication = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        workspace = torch.empty((2, 4), device=device, dtype=torch.int64)
        for sender in (0, 1):
            coordinator = object.__new__(GroupCoordinator)
            coordinator.ranks = [lane, lane + 2]
            coordinator.world_size = 2
            coordinator.rank_in_group = stage
            coordinator.cpu_group, coordinator.device_group = directed[sender][lane]
            coordinator.device = device
            for seq in range(8):
                expected = torch.arange(8, device=device).reshape(2, 4) + seq * 100
                if stage == sender:
                    producer.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(producer):
                        torch.cuda._sleep(1_000_000)
                        workspace.copy_(expected)
                        tensors = _snapshot_tensors(
                            {
                                "hidden_states": workspace.clone(),
                                "vpp_index_positions": workspace,
                                "odd": torch.arange(3, device=device) + seq,
                                "empty": torch.empty(0, device=device),
                                "seq": seq,
                            }
                        )
                        ready = torch.cuda.Event()
                        ready.record(producer)
                        # Reusing backend metadata cannot mutate the pending payload.
                        workspace.fill_(-1)
                    with torch.cuda.stream(communication):
                        communication.wait_event(ready)
                        works = coordinator.send_tensor_dict(
                            tensors,
                            dst=1 - stage,
                            all_gather_group=gather,
                            async_send=True,
                            tag=1,
                            batch_p2p=True,
                        )
                        for work in works:
                            work.wait()
                    communication.synchronize()
                else:
                    consumer.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(communication):
                        handle = coordinator.recv_tensor_dict_async(
                            src=sender,
                            all_gather_group=gather,
                            tag=1,
                            batch_p2p=True,
                        )
                        result = handle.wait()
                        ready = torch.cuda.Event()
                        ready.record(communication)
                    with torch.cuda.stream(consumer):
                        consumer.wait_event(ready)
                        for value in result.values():
                            if isinstance(value, torch.Tensor) and value.is_cuda:
                                value.record_stream(consumer)
                        torch.testing.assert_close(result["hidden_states"], expected)
                        torch.testing.assert_close(
                            result["vpp_index_positions"], expected
                        )
                        torch.testing.assert_close(
                            result["odd"], torch.arange(3, device=device) + seq
                        )
                        assert result["empty"].numel() == 0 and result["seq"] == seq
                    consumer.synchronize()
                dist.barrier()
    finally:
        dist.destroy_process_group()


class TestVPPCUDATransport(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 4, "requires four CUDA GPUs")
    def test_bidirectional_fences_snapshot_and_tp_reconstruction(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _cuda_roundtrip, args=(f"{directory}/rendezvous",), nprocs=4, join=True
            )


if __name__ == "__main__":
    unittest.main()
