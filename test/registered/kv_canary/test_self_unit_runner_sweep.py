from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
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

        cache = make_unified_radix_chain([[1, 2]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        self.assertFalse(manager.reads_shared_tables_after_forward)
        manager.attach_radix_cache(cache)
        # The barrier must cover the post-forward read only on scheduled steps.
        for step in range(12):
            before = manager._sweep_orchestrator.sweep_passes
            self.assertEqual(manager.reads_shared_tables_after_forward, step % 4 == 0)
            _run_one_cycle(manager, forward_batch)
            # The signal survives the sweep's update of its last step, exactly once.
            self.assertEqual(manager.consume_late_shared_table_read(), step % 4 == 0)
            self.assertFalse(manager.consume_late_shared_table_read())
            self.assertEqual(
                manager._sweep_orchestrator.sweep_passes - before, int(step % 4 == 0)
            )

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

    def test_sweep_allocates_verify_plan_from_walker_output(self) -> None:
        """Verify sweep planning sizes the verify plan from walker output."""
        manager = make_manager(device=self.device, config=make_config(sweep_interval=1))
        cache = make_unified_radix_chain([[10, 11], [12, 13, 14]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        manager.attach_radix_cache(cache)

        valid_counts: list[int] = []
        with patch.object(
            endpoint_module,
            "launch_canary_verify_kernel",
            lambda **kwargs: valid_counts.append(
                int(kwargs["plan"].verify_num_valid.item())
            ),
        ):
            manager._sweep_orchestrator.maybe_run_sweep()
        self.assertEqual(valid_counts, [5])

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA required for stream ordering proof"
    )
    def test_pd_decode_orders_eviction_after_sweep(self) -> None:
        """Run one overlapping decode iteration with a delayed SWA row lookup."""
        from types import SimpleNamespace

        from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW
        from sglang.srt.disaggregation import decode as decode_mod
        from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.test.kv_canary.fixtures import (
            add_unified_child,
            make_band,
            make_unified_radix_cache,
        )

        device = self.device
        forward_stream = torch.cuda.Stream(device=device)
        schedule_stream = torch.cuda.Stream(device=device)

        def run_one_iteration(
            *,
            sweep=True,
            preallocate=True,
            draft=False,
            coarse=False,
            ignore_signal=False,
            pp_depth=None,
        ):
            call_order = []
            plans = []
            swa_map = torch.full((16,), 99, dtype=torch.int32, device=device)
            target = make_manager(
                device=device,
                config=make_config(sweep_interval=int(sweep)),
                group=make_band(
                    device=device, kind=PoolKind.SWA, num_slots=100, id_table=swa_map
                ),
            )
            cache = make_unified_radix_cache((ComponentType.FULL, ComponentType.SWA))
            add_unified_child(cache, [4], swa_value=[99], device=device)
            cache.req_to_token_pool = make_req_to_token_pool(device)
            target.attach_radix_cache(cache)
            batch = make_forward_batch(device)
            managers = [target]
            if draft:
                managers.append(make_manager(device=device, is_eagle_draft_decode=True))
            last_runner = SimpleNamespace(
                canary_manager=managers[-1], shared_read_done_event=None
            )

            class Inflight(list):
                def push(self, item):
                    call_order.append("push")
                    self.append(item)

            batch_stub = SimpleNamespace(forward_iter=1)
            batch_stub.copy = lambda: batch_stub

            class DecodeStep:
                _nonblocking_admit_enabled = staticmethod(
                    Scheduler._nonblocking_admit_enabled
                )
                chunked_req = Scheduler.chunked_req
                active_worker = Scheduler.active_worker
                _consume_canary_late_shared_read = (
                    Scheduler._consume_canary_late_shared_read
                )
                _flush_staging_scatters = Scheduler._flush_staging_scatters
                process_prealloc_queue = Scheduler.process_prealloc_queue

            sched = DecodeStep()
            sched.gracefully_exit = False
            sched._war_barrier_enabled = True
            sched.forward_stream = forward_stream
            sched.schedule_stream = schedule_stream
            sched._fwd_to_sched_event = torch.cuda.Event()
            sched.forward_ct = 0
            sched.running_batch = None
            sched.chunked_reqs = []
            sched.pause_state = SimpleNamespace(paused=False)
            sched.inflight_steps = Inflight()
            sched.disagg_decode_prealloc_queue = SimpleNamespace(
                prefetch_prefill_dp_rank_queries=lambda: None,
                retracted_queue=[],
            )
            sched.disagg_decode_transfer_queue = SimpleNamespace(staging_handler=None)
            sched.ngram_embedding_manager = SimpleNamespace(
                prepare_for_forward=lambda b, chunked_req=None: b
            )
            sched._canary_managers = managers
            sched.spec_worker = None
            sched.tp_worker = SimpleNamespace(last_shared_read_runner=last_runner)
            sched.increment_scheduler_iterations = lambda: None
            sched.ingest_requests = lambda: None
            sched.process_decode_queue = lambda defer_prealloc: (
                defer_prealloc and preallocate
            )
            sched.should_process_last_batch_early = lambda b: False
            sched.get_next_disagg_decode_batch_to_run = lambda running_batch, overlap: (
                SimpleNamespace(
                    running_batch=batch_stub,
                    batch_to_run=batch_stub,
                )
            )

            resolve = CanaryBand.resolve_rows

            def delayed_lookup(band, ids):
                torch.cuda._sleep(35_000_000)
                return resolve(band, ids)

            def fake_run_batch(_batch):
                call_order.append("run")
                with (
                    torch.cuda.stream(forward_stream),
                    target.with_ops_outside_graph(
                        single_forward_indices=[], maybe_inaccurate_forward_batch=batch
                    ),
                ):
                    if draft or coarse:
                        last_runner.shared_read_done_event = (
                            forward_stream.record_event()
                        )
                return SimpleNamespace()

            def fake_preallocate():
                call_order.append("evict")
                with torch.cuda.stream(schedule_stream):
                    swa_map[4].zero_()

            def tracked_apply(**kwargs):
                call_order.append("wait")
                Scheduler._apply_war_barrier(sched, **kwargs)

            sched.run_batch = fake_run_batch
            sched._apply_war_barrier = tracked_apply
            sched._preallocate_new_requests = fake_preallocate
            if ignore_signal:
                sched._consume_canary_late_shared_read = lambda: False
            sched.invariant_checker = SimpleNamespace(
                run=lambda phase, b: setattr(sched, "gracefully_exit", True)
            )

            forward_stream.wait_stream(torch.cuda.current_stream(device))
            schedule_stream.wait_stream(torch.cuda.current_stream(device))
            with (
                patch.object(
                    target,
                    "consume_late_shared_table_read",
                    wraps=target.consume_late_shared_table_read,
                ) as consume,
                patch.object(CanaryBand, "resolve_rows", delayed_lookup),
                patch.object(
                    endpoint_module,
                    "launch_canary_verify_kernel",
                    lambda **kw: plans.append(kw["plan"]),
                ),
                decode_mod.envs.SGLANG_FORCE_COARSE_WAR_BARRIER.override(coarse),
                decode_mod.envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(
                    True
                ),
            ):
                if pp_depth is None:
                    Scheduler.event_loop_overlap_disagg_decode(sched)
                else:
                    run_pp(sched, pp_depth)

            torch.cuda.synchronize(device)
            self.assertEqual(consume.call_count, 0 if ignore_signal else 1)
            self.assertIsNone(last_runner.shared_read_done_event)
            self.assertEqual(len(plans), int(sweep))
            row = plans[0].verify_slot_indices[0].item() if sweep else None
            return call_order, row

        def run_pp(sched, depth):
            from unittest.mock import MagicMock

            from sglang.srt.runtime_context import get_context

            # Fill the pipeline, then launch once while an older microbatch
            # reaches preallocation consensus. Only peers and unrelated work
            # are mocked. Use the same delayed sweep and eviction as above.
            size = 2 + depth
            stage = MagicMock(pp_loop_size=size)
            stage.running_mbs = [MagicMock() for _ in range(size)]
            stage.last_mbs = [None] * size
            stage.mbs = [None] * size
            stage.pp_group.is_last_rank = True
            stage._pp_pd_get_retract_ids.return_value = None
            stage._pp_pd_get_decode_transferred_ids.return_value = None
            stage._pp_pd_send_consensus_bootstrapped_ids.return_value = ([], None)
            stage._pp_pd_send_consensus_release_ids.return_value = ([], None)
            stage._pp_commit_send_output_work_and_preprocess_output_tensors.return_value = (
                None,
                None,
                MagicMock(),
            )
            stage.get_next_disagg_decode_batch_to_run.side_effect = [
                SimpleNamespace(
                    running_batch=MagicMock(), batch_to_run=None if i else MagicMock()
                )
                for i in reversed(range(size))
            ]
            stage._pp_launch_batch.side_effect = lambda *_: (
                sched.run_batch(None),
                None,
            )
            stage._consume_canary_late_shared_read = (
                sched._consume_canary_late_shared_read
            )
            stage._apply_war_barrier = sched._apply_war_barrier
            stage._pp_spec_relay = False
            stage._pp_should_exchange_outputs_before_forward = (
                Scheduler._pp_should_exchange_outputs_before_forward.__get__(stage)
            )
            stage._pp_recv_pyobj_from_prev_stage.return_value = [["new"], []]
            stage.process_prealloc_queue = sched.process_prealloc_queue
            sched.disagg_decode_transfer_queue.queue = []

            class Evicted(Exception):
                pass

            def evict(*args, **kwargs):
                sched._preallocate_new_requests()
                raise Evicted

            sched.disagg_decode_prealloc_queue.move_preallocated = evict
            with (
                get_context().override_server_args(
                    pp_size=2, pp_async_batch_depth=depth
                ),
                self.assertRaises(Evicted),
            ):
                Scheduler.event_loop_pp_disagg_decode(stage)

        for depth in (0, 1):
            with self.subTest(pp_async_batch_depth=depth):
                order, row = run_one_iteration(pp_depth=depth, draft=True)
                self.assertEqual(order, ["run", "wait", "evict"])
                self.assertEqual(row, 99)
                order, row = run_one_iteration(pp_depth=depth, ignore_signal=True)
                self.assertEqual(order, ["run", "evict"])
                self.assertEqual(row, UNBOUND_ROW)

        protected = ["run", "wait", "evict", "push"]
        overlapped = ["run", "evict", "wait", "push"]
        for options, order, row in (
            ({}, protected, 99),
            ({"draft": True}, protected, 99),
            ({"coarse": True}, protected, 99),
            ({"preallocate": False}, ["run", "wait", "push"], 99),
            ({"sweep": False}, overlapped, None),
            ({"sweep": False, "coarse": True}, overlapped, None),
            # Negative control: evicting first makes the real lookup miss slot 4.
            ({"ignore_signal": True}, overlapped, UNBOUND_ROW),
        ):
            with self.subTest(**options):
                self.assertEqual(run_one_iteration(**options), (order, row))


if __name__ == "__main__":
    unittest.main()
