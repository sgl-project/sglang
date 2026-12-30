from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.runner import canary_manager as runner_module
from sglang.srt.kv_canary.runner import kernel_launcher as kernel_launcher_module
from sglang.srt.kv_canary.single_forward_manager import manager as manager_module
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import make_band, make_forward_batch
from sglang.test.kv_canary.runner_test_base import (
    CanaryManagerTestCase,
    RecordingEndpoint,
    make_config,
    make_manager,
)

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


class TestManagerPerForward(CanaryManagerTestCase):
    def test_per_forward_orchestrates_plan_head_tail(self) -> None:
        """Verify per-forward execution launches plan, head/tail verify kernels, and write kernels in order."""
        calls: list[object] = []
        with (
            patch.object(
                manager_module,
                "invoke_plan",
                lambda **kwargs: calls.append("plan"),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_verify_kernel",
                lambda **kwargs: calls.append(
                    ("verify", kwargs["context"].kernel_kind.name)
                ),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: calls.append(
                    ("write", kwargs["context"].kernel_kind.name)
                ),
            ),
        ):
            manager = make_manager(device=self.device)
            forward_batch = make_forward_batch(self.device)
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        self.assertEqual(calls[0], "plan")
        self.assertTrue(
            any(
                call[0] == "verify" and "HEAD" in call[1]
                for call in calls[1:]
                if isinstance(call, tuple)
            )
        )
        self.assertTrue(
            any(
                call[0] == "verify" and "TAIL" in call[1]
                for call in calls[1:]
                if isinstance(call, tuple)
            )
        )


class TestTailReadsTheResolvedRows(CanaryManagerTestCase):
    def test_a_window_table_rewritten_mid_forward_does_not_move_the_tail(self) -> None:
        """The tail seals the same window rows even after the scheduler reuses its map."""
        table = torch.arange(16, dtype=torch.int64, device=self.device) + 100
        band = make_band(device=self.device, kind=PoolKind.SWA, id_table=table)
        written_rows: list[torch.Tensor] = []

        def resolve(**kwargs):
            kwargs["write_rows"].copy_(kwargs["verify_plan"].rows.stores)

        with (
            patch.object(manager_module, "invoke_plan", resolve),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: written_rows.append(kwargs["out_cache_loc"].clone()),
            ),
        ):
            manager = make_manager(device=self.device, group=band)
            forward_batch = make_forward_batch(
                self.device,
                out_cache_loc=torch.tensor(
                    [3, 5], dtype=torch.int64, device=self.device
                ),
            )
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    table.zero_()
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        head_rows, tail_rows = written_rows
        self.assertEqual(head_rows.tolist(), [103, 105])
        self.assertEqual(tail_rows.tolist(), [103, 105])

    def test_input_ids_rewritten_by_the_forward_do_not_reach_the_tail(self) -> None:
        """A multimodal forward replaces its placeholder ids in place; the tail
        must seal against the ids the head stamped, or every such row is
        reported as a token mismatch."""
        sealed_inputs: list[torch.Tensor] = []
        with patch.object(
            endpoint_module,
            "launch_canary_write_kernel",
            lambda **kwargs: sealed_inputs.append(kwargs["input_ids"].clone()),
        ):
            manager = make_manager(device=self.device)
            forward_batch = make_forward_batch(
                self.device,
                input_ids=torch.tensor([7, 9], dtype=torch.int64, device=self.device),
            )
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    forward_batch.input_ids.fill_(5)
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        head_inputs, tail_inputs = sealed_inputs
        self.assertEqual(head_inputs.tolist(), [7, 9])
        self.assertEqual(tail_inputs.tolist(), [7, 9])


class TestLaunchEndpointsPerForward(CanaryManagerTestCase):
    def _launch(self, forward_batch, *, check_tokens=False):
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=1,
            write_req_capacity=1,
            write_entry_capacity=3,
            device=self.device,
        )
        inputs = PlanInput.snapshot(forward_batch, work)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=work.checks(
                0, PhysicalRows.table(inputs.out_cache_loc.view(1, -1), 1), 1
            ),
            write_plan=work.write_plans[0],
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=None,
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_verify_token_assert=check_tokens,
        )

        self.assertEqual(len(endpoint.calls), 1)
        return endpoint.calls[0]

    def test_launch_endpoints_per_forward_keeps_padded_token_tensors(self) -> None:
        """Verify endpoint launch preserves contiguous int64 tensor shapes/values through the canonicalizer."""
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        call = self._launch(forward_batch)
        self.assertTrue(
            torch.equal(
                call["input_ids"],
                torch.tensor([101, 0, 0], dtype=torch.int64, device=self.device),
            )
        )
        self.assertTrue(
            torch.equal(
                call["positions"],
                torch.tensor([10, 0, 0], dtype=torch.int64, device=self.device),
            )
        )
        self.assertTrue(
            torch.equal(
                call["write_rows"],
                torch.tensor([7, 0, 0], dtype=torch.int64, device=self.device),
            )
        )

    def test_launch_endpoints_per_forward_promotes_int32_boundary_tensors_to_int64(
        self,
    ) -> None:
        """Verify int32 token/position tensors promote to int64 while out_cache_loc stays int32 without copy."""
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101], dtype=torch.int32, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10], dtype=torch.int32, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7], dtype=torch.int32, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=1,
            write_req_capacity=1,
            write_entry_capacity=3,
            device=self.device,
        )
        inputs = PlanInput.snapshot(forward_batch, work)
        self.assertEqual(inputs.input_ids.dtype, torch.int64)
        self.assertEqual(inputs.positions.dtype, torch.int64)
        self.assertEqual(inputs.out_cache_loc.dtype, torch.int32)
        self.assertEqual(
            inputs.out_cache_loc.data_ptr(), forward_batch.out_cache_loc.data_ptr()
        )
        # snapshot_stores promotes int32 out_cache_loc into int64 workspace.write_rows
        # and isolates TAIL from subsequent mutation of forward_batch.out_cache_loc.
        from sglang.kernels.ops.kv_canary.plan.offsets_kernel import snapshot_stores

        snapshot_stores(inputs.out_cache_loc, work.write_rows[0], 1, 16, 1)
        forward_batch.out_cache_loc.fill_(9)
        self.assertEqual(work.write_rows[0][0].item(), 7)

    def test_snapshot_last_written_rows_handles_empty_forward_after_nonempty(
        self,
    ) -> None:
        """An empty forward after a nonempty one clears last_written_rows instead of failing index_select."""
        import dataclasses

        manager = make_manager(
            device=self.device,
            config=dataclasses.replace(make_config(), enable_info=True),
        )
        sfm = manager._single_forward_managers[0]
        sfm._workspace.last_written_rows[:2].fill_(99)
        empty_rows = (torch.empty(0, dtype=torch.int64, device=self.device),)
        sfm._snapshot_last_written_rows(
            write_plans=sfm._workspace.write_plans,
            write_rows=empty_rows,
            batch_size=2,
        )
        self.assertEqual(sfm._workspace.last_written_rows[:2].tolist(), [0, 0])

    def test_unpadded_idle_forward_succeeds_without_backend_metadata(self) -> None:
        """Unpadded DP IDLE batches clear forward_metadata and run with 0 rows."""
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class _IdleTritonBackend:
            forward_metadata = None
            physical_rows = TritonAttnBackend.physical_rows

        backend = _IdleTritonBackend()
        manager = make_manager(device=self.device)
        manager._single_forward_managers[0]._backend_provider = lambda: backend
        empty = torch.empty(0, dtype=torch.int64, device=self.device)
        batch = make_forward_batch(self.device)
        batch.batch_size = 0
        batch.forward_mode = ForwardMode.IDLE
        batch.req_pool_indices = empty
        batch.input_ids = empty
        batch.positions = empty
        batch.out_cache_loc = empty
        batch.seq_lens = empty
        batch.spec_info = None
        batch.iteration_ids = None
        with manager.with_ops_outside_graph(
            single_forward_indices=[0],
            maybe_inaccurate_forward_batch=batch,
        ):
            with manager.with_active_single_forward_manager(0):
                pre = manager.pre_ops_maybe_inside_graph(batch)
                manager.post_ops_maybe_inside_graph(batch, pre)
        self.assertEqual(pre.verify_plans[0].verify_num_valid.item(), 0)

    def test_launch_endpoints_per_forward_propagates_enable_verify_token_assert_true(
        self,
    ) -> None:
        """Verify enable_verify_token_assert=True is plumbed through to the endpoint kwargs."""
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        call = self._launch(forward_batch, check_tokens=True)
        self.assertEqual(call["enable_verify_token_assert"], True)

    def test_launch_endpoints_per_forward_materializes_strided_boundary_tensors(
        self,
    ) -> None:
        """Verify non-contiguous boundary views are materialized contiguous at launch."""
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [[101, 102], [103, 104]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.positions = torch.tensor(
            [[10, 11], [12, 13]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.out_cache_loc = torch.tensor(
            [[7, 8], [9, 10]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.global_num_token_non_padded_cpu = 1

        call = self._launch(forward_batch)
        self.assertTrue(call["input_ids"].is_contiguous())
        self.assertTrue(call["positions"].is_contiguous())
        self.assertTrue(call["write_rows"].is_contiguous())


class TestManagerBeforeForward(CanaryManagerTestCase):
    def test_stage_exact_history_once_for_all_inner_forwards(self):
        manager = make_manager(
            device=self.device,
            speculative_num_steps=3,
            is_eagle_draft_decode=True,
            config=make_config(enable_verify_token_assert=True),
        )
        batch = make_forward_batch(self.device)
        batch.req_all_ids_flat = torch.tensor([11, 12, 21])
        batch.req_all_ids_lens = torch.tensor([2, 1])
        workspace = manager._workspace
        with patch.object(
            runner_module, "stage_history", wraps=runner_module.stage_history
        ) as stage:
            manager._pre_ops_outside_graph(
                single_forward_indices=[], maybe_inaccurate_forward_batch=batch
            )
            stage.assert_not_called()
            manager._pre_ops_outside_graph(
                single_forward_indices=[0, 1], maybe_inaccurate_forward_batch=batch
            )
            stage.assert_called_once()
        self.assertEqual(workspace.history[:3].tolist(), [11, 12, 21])
        self.assertEqual(workspace.history_offsets[:3].tolist(), [0, 2, 3])

    def test_bad_metadata_is_reported_separately_from_overflow(self):
        manager = make_manager(device=self.device)
        warner = manager._single_forward_managers[0]._enable_warner
        with self.assertLogs(
            "sglang.srt.kv_canary.runner.enable_warner", level="ERROR"
        ) as logs:
            warner._postprocess_on_host(torch.tensor([-1]))
        self.assertIn("malformed", logs.output[0])
        self.assertEqual(warner._overflow_count_total, 0)

    def test_disabled_exact_history_skips_staging(self) -> None:
        manager = make_manager(
            device=self.device, config=make_config(enable_verify_token_assert=False)
        )
        with patch.object(runner_module, "stage_history") as stage:
            _drive_one_cycle(manager, make_forward_batch(self.device))
        stage.assert_not_called()
        self.assertEqual(manager._workspace.history.numel(), 0)

    def test_before_forward_does_not_throw_on_oversized_prefix_sum(self) -> None:
        """Verify oversized prefix sums are handled without host-side errors."""
        manager = make_manager(device=self.device, per_forward_verify_capacity=4)
        forward_batch = make_forward_batch(self.device, bs=2, seq_lens_list=(5, 5))
        _drive_one_cycle(manager, forward_batch)

    def test_before_forward_passes_when_sum_prefix_lens_fits(self) -> None:
        """Verify prefix sums within capacity pass before-forward handling."""
        manager = make_manager(device=self.device, per_forward_verify_capacity=16)
        forward_batch = make_forward_batch(self.device, bs=2, seq_lens_list=(5, 5))
        _drive_one_cycle(manager, forward_batch)


def _drive_one_cycle(manager, forward_batch) -> None:
    with manager.with_ops_outside_graph(
        single_forward_indices=[0],
        maybe_inaccurate_forward_batch=forward_batch,
    ):
        with manager.with_active_single_forward_manager(0):
            pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
            manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)


class TestCanaryManagerActiveSingleForwardManagerDispatch(CanaryManagerTestCase):
    def test_pre_ops_maybe_inside_graph_dispatches_to_bracketed_sfm(
        self,
    ) -> None:
        """Verify the dispatcher routes phase 2 to the bracketed SingleForwardManager."""
        manager = make_manager(device=self.device, speculative_num_steps=3)
        forward_batch = make_forward_batch(self.device)
        target_sfm = manager._single_forward_managers[1]
        observed: list[object] = []
        original_phase_2 = target_sfm.pre_ops_maybe_inside_graph

        def _record(fb):
            observed.append(fb)
            return original_phase_2(fb)

        target_sfm.pre_ops_maybe_inside_graph = _record
        manager._single_forward_managers[0].pre_ops_outside_graph(
            maybe_inaccurate_forward_batch=forward_batch
        )
        manager._single_forward_managers[1].pre_ops_outside_graph(
            maybe_inaccurate_forward_batch=forward_batch
        )
        with manager.with_active_single_forward_manager(1):
            manager.pre_ops_maybe_inside_graph(forward_batch)
        self.assertEqual(observed, [forward_batch])

    def test_pre_ops_maybe_inside_graph_asserts_outside_bracket(
        self,
    ) -> None:
        manager = make_manager(device=self.device)
        forward_batch = make_forward_batch(self.device)
        with self.assertRaises(AssertionError):
            manager.pre_ops_maybe_inside_graph(forward_batch)


if __name__ == "__main__":
    unittest.main()
