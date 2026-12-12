"""Unit tests for opt-in non-blocking PD decode preallocation and admission."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation import decode as decode_mod
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_DEFAULT = object()


def _make_req(
    *,
    grammar=None,
    output_dsa_topk_indices=None,
    retraction_backup=None,
    hidden_states_tensor=_DEFAULT,
):
    if hidden_states_tensor is _DEFAULT:
        hidden_states_tensor = torch.ones(4, dtype=torch.float32)
    return SimpleNamespace(
        grammar=grammar,
        output_dsa_topk_indices=output_dsa_topk_indices,
        kv=SimpleNamespace(retraction_backup=retraction_backup),
        hidden_states_tensor=hidden_states_tensor,
    )


class _DummyScheduler(SchedulerDisaggregationDecodeMixin):
    def __init__(self, *, is_eagle=True, enable_hisparse=False):
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: is_eagle)
        self.enable_hisparse = enable_hisparse
        self.enable_decode_hicache = False
        self.tree_cache = SimpleNamespace(linker=None)
        self.disagg_decode_transfer_queue = SimpleNamespace(
            resolve_deferred_releases=MagicMock(),
            publish_pending_metadata=MagicMock(),
            move_transferred=MagicMock(return_value=[]),
            staging_handler=None,
        )
        self.disagg_decode_prealloc_queue = SimpleNamespace(
            publish_pending_destinations=MagicMock(),
            prefetch_prefill_dp_rank_queries=MagicMock(),
            move_resumed=MagicMock(),
            retracted_queue=[],
        )
        self.waiting_queue = []
        self.scheduler_stage_metrics = None
        self._preallocate_new_requests = MagicMock()


class TestDecodeNonblockingAdmitFlag(CustomTestCase):
    def _eval_in_scope(
        self,
        *,
        launches_before_result=True,
        is_eagle=True,
        enable_hisparse=False,
        enable_radix_cache=False,
        host_receive_threshold=1,
        req=None,
    ):
        sched = _DummyScheduler(is_eagle=is_eagle, enable_hisparse=enable_hisparse)
        batch = SimpleNamespace(reqs=[_make_req(), req or _make_req()])
        schedule_bag = SimpleNamespace(launches_before_result=launches_before_result)
        disagg_bag = SimpleNamespace(
            disaggregation_decode_enable_radix_cache=enable_radix_cache,
            disaggregation_decode_host_receive_threshold=host_receive_threshold,
        )
        with (
            patch.object(decode_mod, "get_schedule", return_value=schedule_bag),
            patch.object(decode_mod, "get_disagg", return_value=disagg_bag),
        ):
            return sched._nonblocking_admit_in_scope(batch)

    def test_nonblocking_admit_in_scope_default_off_and_opt_in(self):
        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(False),
            envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(True),
            envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(False),
        ):
            envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.clear()
            self.assertFalse(self._eval_in_scope())

        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(False),
            envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(False),
            envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(True),
        ):
            self.assertTrue(self._eval_in_scope())

        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(True),
            envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(True),
            envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(False),
        ):
            self.assertTrue(self._eval_in_scope())

    def test_nonblocking_admit_in_scope_enforces_safety_guards(self):
        cases = (
            ("no_overlap", {"launches_before_result": False}),
            ("non_eagle", {"is_eagle": False}),
            ("hisparse", {"enable_hisparse": True}),
            ("radix_cache", {"enable_radix_cache": True}),
            ("host_receive", {"host_receive_threshold": 0.5}),
            ("grammar", {"req": _make_req(grammar=object())}),
            (
                "dsa_seed_host_readback",
                {"req": _make_req(output_dsa_topk_indices=torch.tensor([0, 1]))},
            ),
            ("retraction_backup", {"req": _make_req(retraction_backup=object())}),
            ("missing_hidden_states", {"req": _make_req(hidden_states_tensor=None)}),
        )
        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(False),
            envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(True),
        ):
            for name, kwargs in cases:
                with self.subTest(case=name):
                    self.assertFalse(self._eval_in_scope(**kwargs))

    def test_event_loop_overlap_disagg_decode_skips_deferred_prealloc_on_retraction(
        self,
    ):
        """Deferred preallocation must not run after batch selection retracts requests.

        When process_decode_queue defers preallocation and batch selection later
        pushes a request onto retracted_queue, running _preallocate_new_requests
        in either the active-batch or idle branch would allocate KV/Mamba pool
        slots to new arrivals ahead of retracted requests.
        """
        disagg_bag = SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=1,
            disaggregation_decode_host_receive_threshold=1,
        )
        cases = (
            ("default_off_inline", False, True, False, ["prealloc", "run_batch"]),
            ("active_no_retraction", True, True, False, ["run_batch", "prealloc"]),
            ("active_retracted_during_select", True, True, True, ["run_batch"]),
            ("idle_no_retraction", True, False, False, ["prealloc"]),
            ("idle_retracted_during_select", True, False, True, []),
        )
        for name, enable_flag, has_batch, retract_during_select, expected in cases:
            with self.subTest(case=name):
                events = []
                sched = _DummyScheduler()
                sched.gracefully_exit = False
                sched.forward_ct = 0
                sched._sched_idled = False
                sched.pause_state = SimpleNamespace(paused=False)
                sched.running_batch = SimpleNamespace(reqs=[])
                sched.chunked_req = None
                sched.increment_scheduler_iterations = MagicMock()
                sched.ingest_requests = MagicMock()
                sched.should_process_last_batch_early = MagicMock(return_value=False)
                sched.ngram_embedding_manager = SimpleNamespace(
                    prepare_for_forward=lambda batch, chunked_req: batch
                )
                sched._apply_war_barrier = MagicMock()
                sched.on_idle = MagicMock()
                sched._preallocate_new_requests = MagicMock(
                    side_effect=lambda: events.append("prealloc")
                )

                batch = SimpleNamespace(forward_iter=1)
                batch.copy = MagicMock(return_value=batch)

                def _select_batch(*, running_batch):
                    if retract_during_select:
                        sched.disagg_decode_prealloc_queue.retracted_queue.append(
                            object()
                        )
                    return SimpleNamespace(
                        running_batch=batch if has_batch else SimpleNamespace(reqs=[]),
                        batch_to_run=batch if has_batch else None,
                    )

                def _run_batch(run_b):
                    events.append("run_batch")
                    return object()

                def _stop_after_one_iteration(*_args, **_kwargs):
                    sched.gracefully_exit = True

                sched.get_next_disagg_decode_batch_to_run = MagicMock(
                    side_effect=_select_batch
                )
                sched.run_batch = MagicMock(side_effect=_run_batch)
                sched.invariant_checker = SimpleNamespace(
                    run=MagicMock(side_effect=_stop_after_one_iteration)
                )

                with (
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(False),
                    envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.override(
                        enable_flag
                    ),
                    patch.object(decode_mod, "get_disagg", return_value=disagg_bag),
                ):
                    if not enable_flag:
                        envs.SGLANG_ENABLE_DISAGG_DECODE_NONBLOCKING_ADMIT.clear()
                    sched.event_loop_overlap_disagg_decode()

                if has_batch:
                    sched.run_batch.assert_called_once_with(batch)
                else:
                    sched.run_batch.assert_not_called()
                    self.assertTrue(sched._sched_idled)
                    sched.on_idle.assert_called_once()
                self.assertEqual(events, expected)


if __name__ == "__main__":
    unittest.main()
