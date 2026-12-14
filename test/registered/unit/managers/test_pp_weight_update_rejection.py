"""A pipeline stage that holds no expert block must refuse with the others."""

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed import parallel_state
from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    gather_pp_weight_update_rejection,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

REASON = "Online weight updates are not supported for this MXFP4 expert block"


def _request():
    return UpdateWeightFromDiskReqInput(model_path="unused", load_format="auto")


class _Runner:
    """A model runner with no model-owned derived-weight constraint of its own."""

    def __init__(self):
        self.writes = []
        self.weight_updater = SimpleNamespace(
            load_rejection=lambda op: None,
            update_weights_from_disk=self._update_weights_from_disk,
        )

    def _update_weights_from_disk(self, model_path, load_format, **kwargs):
        self.writes.append("w")
        return True, "Succeeded to update model weights."


class TestSharedPpRejection(CustomTestCase):
    def _manager(self, *, pp_rejection, runner):
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            return SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(
                    model_runner=runner,
                    weight_update_runners=lambda: [("target", runner)],
                ),
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                scheduler=SimpleNamespace(
                    wait_for_launched_forward=lambda: None,
                    record_weight_version_change=lambda new_version: None,
                ),
                pp_weight_update_rejection=pp_rejection,
            )

    def test_a_dense_stage_refuses_with_the_reason_another_stage_reported(self):
        runner = _Runner()
        output = self._manager(
            pp_rejection=REASON, runner=runner
        ).update_weights_from_disk(_request())
        self.assertFalse(output.success)
        self.assertEqual(output.message, REASON)
        self.assertEqual(runner.writes, [])

    def test_without_a_shared_reason_the_same_stage_writes(self):
        runner = _Runner()
        output = self._manager(
            pp_rejection=None, runner=runner
        ).update_weights_from_disk(_request())
        self.assertTrue(output.success)
        self.assertEqual(runner.writes, ["w"])

    def test_a_single_stage_needs_no_collective(self):
        self.assertIsNone(gather_pp_weight_update_rejection(None, None))
        self.assertEqual(
            gather_pp_weight_update_rejection(SimpleNamespace(world_size=1), REASON),
            REASON,
        )


def _run_gather(rank, init_method, reasons):
    world_size = 2
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    group = None
    try:
        group = parallel_state.init_model_parallel_group(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        with (
            patch.object(parallel_state, "_is_cpu", True),
            parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        ):
            shared = gather_pp_weight_update_rejection(group, reasons[rank])
        assert shared == REASON, (rank, shared)
    finally:
        if group is not None:
            group.destroy()
        dist.destroy_process_group()


def test_a_dense_stage_learns_another_stage_reason_on_gloo(tmp_path):
    """Two real processes over a gloo PP group; only rank 1 has the reason."""
    mp.spawn(
        _run_gather,
        args=((tmp_path / "rendezvous").as_uri(), (None, REASON)),
        nprocs=2,
        join=True,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
