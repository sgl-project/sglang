"""Exercise the activation wire format with real Gloo peers and TP lanes."""

import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import (
    GroupCoordinator,
    TensorDictRecvHandle,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _roundtrip(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    try:
        lanes = []
        reverse_lanes = []
        tp_groups = []
        for ranks in ([0, 2], [1, 3]):
            lanes.append(dist.new_group(ranks, backend="gloo"))
        for ranks in ([0, 2], [1, 3]):
            reverse_lanes.append(dist.new_group(ranks, backend="gloo"))
        for ranks in ([0, 1], [2, 3]):
            tp_groups.append(dist.new_group(ranks, backend="gloo"))
        lane, stage = rank % 2, rank // 2
        gather = SimpleNamespace(
            world_size=2,
            rank_in_group=lane,
            cpu_group=tp_groups[stage],
            device_group=tp_groups[stage],
        )
        for batch_p2p in (False, True):
            # Exercise both physical directions and repeated FIFO messages.
            for sender in (0, 1):
                group = lanes[lane] if sender == 0 else reverse_lanes[lane]
                coordinator = object.__new__(GroupCoordinator)
                coordinator.ranks = [lane, lane + 2]
                coordinator.world_size = 2
                coordinator.rank_in_group = stage
                coordinator.cpu_group = group
                coordinator.device_group = group
                coordinator.device = torch.device("cpu")
                for seq in range(2):
                    tag = 11 + seq
                    expected = torch.arange(8).reshape(2, 4) + seq * 100
                    odd = torch.arange(3) + seq
                    if stage == sender:
                        works = coordinator.send_tensor_dict(
                            {
                                "hidden": expected,
                                "odd": odd,
                                "empty": torch.empty(0),
                                "seq": seq,
                                "nothing": None,
                            },
                            dst=1 - stage,
                            all_gather_group=gather,
                            async_send=True,
                            tag=tag,
                            batch_p2p=batch_p2p,
                        )
                        for work in works:
                            work.wait()
                    else:
                        handle = coordinator.recv_tensor_dict_async(
                            src=sender,
                            tag=tag,
                            all_gather_group=gather,
                            batch_p2p=batch_p2p,
                        )
                        result = handle.wait()
                        torch.testing.assert_close(result["hidden"], expected)
                        torch.testing.assert_close(result["odd"], odd)
                        assert result["empty"].numel() == 0
                        assert result["seq"] == seq and result["nothing"] is None
                        assert handle.wait() is result
                dist.barrier()
    finally:
        dist.destroy_process_group()


class TestTensorDictRecv(CustomTestCase):
    def test_real_bidirectional_tp_sliced_fifo(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_roundtrip, args=(f"{directory}/rendezvous",), nprocs=4, join=True)

    def test_invalid_metadata_size_does_not_post_payload(self):
        for size in (0, -1, TensorDictRecvHandle._MAX_METADATA_BYTES + 1):
            handle = object.__new__(TensorDictRecvHandle)
            handle._received_tensor_dict = None
            handle._serialized_metadata_tensor = None
            handle._metadata_size_tensor = torch.tensor([size])
            handle._metadata_recv_waiter = SimpleNamespace(wait=lambda block: True)
            with patch.object(handle, "_post_metadata_recv") as post:
                with self.assertRaisesRegex(RuntimeError, "Invalid.*metadata size"):
                    handle.poll_metadata_ready()
                post.assert_not_called()

    def test_requires_peer_and_valid_group_local_source(self):
        coordinator = object.__new__(GroupCoordinator)
        coordinator.world_size = 2
        coordinator.rank_in_group = 1
        with patch.object(dist, "is_initialized", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "distributed peer"):
                coordinator.recv_tensor_dict_async()
        with patch.object(dist, "is_initialized", return_value=True):
            for src in (-1, 1, 2):
                with self.assertRaisesRegex(ValueError, "Invalid source rank"):
                    coordinator.recv_tensor_dict_async(src=src)


if __name__ == "__main__":
    unittest.main()
