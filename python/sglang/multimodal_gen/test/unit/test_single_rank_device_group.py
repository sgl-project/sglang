"""Single-rank groups get gloo, so NCCL does not reserve device buffers for them."""

import os
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    new_device_group,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_parallel_group_coordinator,
)
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.test.test_utils import CustomTestCase

NEW_GROUP_PATH = "torch.distributed.new_group"


def _check_pipeline_group_lifecycle(_rank):
    with TemporaryDirectory() as directory:
        dist.init_process_group(
            "gloo",
            init_method=Path(directory, "rendezvous").as_uri(),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
        try:
            process_groups = dist.distributed_c10d._world.pg_map
            initial_groups = len(process_groups)
            with patch(
                "sglang.multimodal_gen.runtime.distributed."
                "group_coordinator.current_platform",
                CpuPlatform(),
            ):
                for _ in range(2):
                    group = init_parallel_group_coordinator(
                        [[0]],
                        local_rank=0,
                        backend="gloo",
                        parallel_mode="pipeline",
                    )
                    try:
                        assert (group.world_size, group.rank_in_group) == (1, 0)
                        tensor = torch.tensor([3.0])
                        torch.testing.assert_close(group.all_reduce(tensor), tensor)
                    finally:
                        group.destroy()
                    assert len(process_groups) == initial_groups
        finally:
            dist.destroy_process_group()


def _check_standalone_rendezvous(_rank):
    # a standalone worker must be able to start without a usable rendezvous port
    with (
        patch.dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT="invalid"),
        patch(
            "sglang.multimodal_gen.runtime.distributed.group_coordinator.current_platform",
            CpuPlatform(),
        ),
    ):
        init_distributed_environment(distributed_init_method=None, backend="gloo")
        try:
            assert (dist.get_rank(), dist.get_world_size()) == (0, 1)
            world = ps.get_world_group()
            assert world.cpu_group is world.device_group
            for _ in range(2):
                with patch(
                    NEW_GROUP_PATH, side_effect=AssertionError("redundant group")
                ):
                    ps.initialize_model_parallel(
                        sequence_parallel_degree=1, backend="gloo"
                    )
                try:
                    assert ps.get_tp_group() is world
                    assert ps.get_dit_group() is world.device_group
                    sp = ps.get_sp_group()
                    assert sp.ulysses_group is sp.ring_group is world.device_group
                    assert ps.get_decode_parallel_group_coordinator() is world
                    world.barrier()
                finally:
                    ps.destroy_model_parallel()
                assert not ps.model_parallel_is_initialized()
                dist.barrier(group=world.cpu_group)

            value = torch.tensor([3.0])
            dist.all_reduce(value)
            torch.testing.assert_close(value, torch.tensor([3.0]))
        finally:
            destroy_distributed_environment()


class TestSingleRankDeviceGroup(CustomTestCase):
    def test_standalone_rendezvous(self):
        mp.spawn(_check_standalone_rendezvous, nprocs=1)

    def test_single_rank_group_avoids_the_device_backend(self):
        for ranks, requested in [([0], "nccl"), ([3], "hccl"), ([0], None)]:
            with self.subTest(ranks=ranks, requested=requested):
                with patch(NEW_GROUP_PATH) as new_group:
                    new_device_group(ranks, requested)
                new_group.assert_called_once_with(ranks, backend="gloo")

    def test_multi_rank_group_keeps_the_requested_backend(self):
        for ranks, requested in [([0, 1], "nccl"), ([0, 1, 2, 3], None)]:
            with self.subTest(ranks=ranks, requested=requested):
                with patch(NEW_GROUP_PATH) as new_group:
                    new_device_group(ranks, requested)
                new_group.assert_called_once_with(ranks, backend=requested)

    def test_pipeline_group_releases_process_groups(self):
        # Other unit tests can leave a default distributed group initialized.
        mp.spawn(_check_pipeline_group_lifecycle, nprocs=1)


if __name__ == "__main__":
    unittest.main()
