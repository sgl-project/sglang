"""Compare real TP workers' computation identities, without a production hook."""

import unittest
import uuid
from pathlib import Path

import test_sidecar as _sidecar
import torch

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="extra-a", runner_config="2-gpu-large")


def _snapshot_origins(self, params):
    directory, poison = params["directory"], params.get("poison", False)
    binding = self.tp_worker.model_runner.activation_monitors.sidecar
    rank = get_parallel().tp_rank
    torch.cuda.synchronize()
    origins = binding.token_origins
    slot = None
    if poison and rank == 1:
        slot = origins.any(dim=1).nonzero()[0, 0].item()
        origins[slot, 1].bitwise_xor_(1)
    try:
        torch.save(
            {"origins": origins.cpu(), "counter": binding.next_origin},
            Path(directory) / f"rank-{rank}.pt",
        )
    finally:
        if slot is not None:
            origins[slot, 1].bitwise_xor_(1)
            torch.cuda.synchronize()


def _run_scheduler(*args, **kwargs):
    # The existing Engine child-launch hook keeps instrumentation in tests.
    # collective_rpc only dispatches allowlisted weight-updater methods, so the
    # child process extends that allowlist rather than production code.
    SchedulerWeightUpdaterManager.snapshot_sidecar_test_origins = _snapshot_origins
    scheduler_module.RPC_METHODS = (
        *scheduler_module.RPC_METHODS,
        "snapshot_sidecar_test_origins",
    )
    return run_scheduler_process(*args, **kwargs)


class _OriginEngine(Engine):
    run_scheduler_process_func = staticmethod(_run_scheduler)


class TestSidecarTP(_sidecar.TestActivationMonitorSidecar):
    engine_class = _OriginEngine
    extra_engine_options = {"tp_size": 2}

    def assert_origin_sync(self, poison=False):
        directory = self.root / uuid.uuid4().hex
        directory.mkdir()
        self.engine.collective_rpc(
            "snapshot_sidecar_test_origins", directory=str(directory), poison=poison
        )
        ranks = [
            torch.load(directory / f"rank-{rank}.pt", weights_only=True)
            for rank in range(2)
        ]
        self.assertTrue(ranks[0]["origins"].any())
        self.assertEqual(ranks[0]["counter"], ranks[1]["counter"])
        self.assertTrue(
            torch.equal(ranks[0]["origins"], ranks[1]["origins"]),
            "TP origin mismatch",
        )

    def check_scores(self, value, length):
        super().check_scores(value, length)
        # Both inherited tests check after generation drains, including cached
        # branching, cold recomputation and decode-graph replay while streaming.
        self.assert_origin_sync()

    def test_rank_mismatch_is_detected(self):
        self.engine.generate(
            input_ids=[10, 11, 12],
            sampling_params={"max_new_tokens": 2, "ignore_eos": True},
        )
        with self.assertRaisesRegex(AssertionError, "TP origin mismatch"):
            self.assert_origin_sync(poison=True)
        self.assert_origin_sync()


if __name__ == "__main__":
    unittest.main()
