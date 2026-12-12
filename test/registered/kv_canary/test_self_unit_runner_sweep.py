from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    make_band,
    make_forward_batch,
    make_req_to_token_pool,
    make_unified_radix_chain,
)
from sglang.test.kv_canary.runner_test_base import (
    CanaryManagerTestCase,
    make_config,
    make_manager,
)

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


def _run_one_cycle(manager, forward_batch) -> None:
    with manager.with_ops_outside_graph(
        single_forward_indices=[0],
        maybe_inaccurate_forward_batch=forward_batch,
    ):
        with manager.with_active_single_forward_manager(0):
            pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
            manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)


class TestSelfUnitManagerSweep(CanaryManagerTestCase):
    def test_sweep_every_n_cadence(self) -> None:
        """Verify sweep execution follows the configured step cadence."""
        config = make_config(sweep_interval=4)
        manager = make_manager(device=self.device, config=config)
        forward_batch = make_forward_batch(self.device)

        sweep_calls: list[int] = []
        real_maybe = manager._sweep_orchestrator.maybe_run_sweep

        def _spy() -> None:
            before = manager._sweep_orchestrator._last_sweep_step
            real_maybe()
            if manager._sweep_orchestrator._last_sweep_step != before:
                sweep_calls.append(manager._outer_step_counter)

        with patch.object(manager._sweep_orchestrator, "maybe_run_sweep", _spy):
            for _ in range(12):
                _run_one_cycle(manager, forward_batch)
        self.assertEqual(sweep_calls, [0, 4, 8])

    def test_sweep_path_launches_sweep_kernels(self) -> None:
        """Verify sweep paths launch sweep verify kernels."""
        config = make_config(sweep_interval=1)
        manager = make_manager(device=self.device, config=config)
        forward_batch = make_forward_batch(self.device)
        manager._single_forward_managers[0].pre_ops_outside_graph(
            maybe_inaccurate_forward_batch=forward_batch
        )
        with manager.with_active_single_forward_manager(0):
            manager.pre_ops_maybe_inside_graph(forward_batch)

        cache = make_unified_radix_chain([[10, 11, 12]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        manager.attach_radix_cache(cache)

        sweep_kernel_kinds: list[str] = []
        with patch.object(
            endpoint_module,
            "launch_canary_verify_kernel",
            lambda **kwargs: sweep_kernel_kinds.append(
                kwargs["context"].kernel_kind.name
            ),
        ):
            manager._sweep_orchestrator.maybe_run_sweep()
        self.assertTrue(any("SWEEP" in kind for kind in sweep_kernel_kinds))

    def test_a_tree_larger_than_one_chunk_is_swept_a_chunk_per_step(self) -> None:
        """The sweep's own workspace holds one chunk: a larger tree is checked a
        chunk per sweep step, each cached row once per pass, chain links across
        chunk boundaries included. Each chunk is checked before the step's
        forward, ahead of any read-done event its runner publishes."""
        manager = make_manager(
            device=self.device,
            config=make_config(sweep_interval=1),
            group=make_band(device=self.device, num_slots=16),
            sweep_chunk_rows=4,
        )
        cache = make_unified_radix_chain(
            [[1, 2, 3], [4, 5, 6, 7], [8, 9, 10]], device=self.device
        )
        manager.attach_radix_cache(cache)

        kinds: list[str] = []
        sweeps: list[tuple] = []

        def record(**kwargs) -> None:
            kinds.append(kwargs["context"].kernel_kind.name)
            if kinds[-1] != "SWEEP_FULL":
                return
            plan = kwargs["plan"]
            num_valid = int(plan.verify_num_valid.item())
            sweeps.append(
                (
                    int(plan.verify_slot_indices.shape[0]),
                    plan.verify_slot_indices[:num_valid].tolist(),
                    plan.verify_expected_positions[:num_valid].tolist(),
                    plan.verify_prev_slot_indices[:num_valid].tolist(),
                )
            )

        forward_batch = make_forward_batch(self.device)
        with patch.object(endpoint_module, "launch_canary_verify_kernel", record):
            for _ in range(4):
                _run_one_cycle(manager, forward_batch)

        self.assertEqual(kinds, ["SWEEP_FULL", "HEAD_FULL", "TAIL_FULL"] * 4)
        self.assertEqual([capacity for capacity, *_ in sweeps], [4] * 4)
        self.assertEqual(
            [rows for _, rows, _, _ in sweeps],
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10], [1, 2, 3, 4]],
        )
        first_pass = sweeps[:3]
        self.assertEqual(sum((p for _, _, p, _ in first_pass), []), list(range(10)))
        self.assertEqual(
            sum((prev for *_, prev in first_pass), []), [-1, *range(1, 10)]
        )
        self.assertEqual(manager._sweep_orchestrator.sweep_passes, 1)

    def test_a_window_band_sweeps_the_rows_its_table_still_holds(self) -> None:
        """The tree keeps listing rows a window band evicted. The sweep leaves
        them out of the window band's plan: reported as unbound they would be
        false alarms, and the verify kernel checks a row 0 like any other."""
        table = torch.zeros(16, dtype=torch.int64, device=self.device)
        table[3], table[5] = 7, 9  # id 4 evicted
        manager = make_manager(
            device=self.device,
            config=make_config(sweep_interval=1),
            group=make_band(
                device=self.device, kind=PoolKind.SWA, id_table=table, num_slots=16
            ),
        )
        manager.attach_radix_cache(
            make_unified_radix_chain([[3, 4, 5]], device=self.device)
        )
        plans: list[tuple] = []

        def record(**kwargs) -> None:
            plan = kwargs["plan"]
            num_valid = int(plan.verify_num_valid.item())
            plans.append(
                (
                    plan.verify_slot_indices[:num_valid].tolist(),
                    plan.verify_prev_slot_indices[:num_valid].tolist(),
                )
            )

        with patch.object(endpoint_module, "launch_canary_verify_kernel", record):
            manager._sweep_orchestrator.maybe_run_sweep()
        self.assertEqual(plans, [([7, 9], [-1, 0])])


if __name__ == "__main__":
    unittest.main()
