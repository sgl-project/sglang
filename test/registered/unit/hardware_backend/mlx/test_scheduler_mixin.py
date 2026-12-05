"""Unit tests for the MLX overlap scheduler mixin (hardware_backend/mlx/scheduler_mixin.py).

Covers:
  - Every MLX launch advances forward_ct and stamps forward_iter/launch_ts.
  - The profiler predicate runs before the async forward is enqueued, matching
    Scheduler.run_batch() so step-bounded profiling stops on the right step.
  - A retract-mode pause processes the in-flight MLX job before retracting.
  - Prompt-logprob requests are refused at admission on MLX, whatever
    --mlx-enable-sampling is; output-only logprob requests are admitted.

Skips on non-Apple-Silicon platforms and when ``mlx`` is missing (importing
scheduler_mixin requires ``mlx.core``).
"""

from __future__ import annotations

import importlib.util
import platform
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_mlx_ci

register_mlx_ci(est_time=5, suite="extra-unit-test-mlx")

_IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
_HAS_MLX = importlib.util.find_spec("mlx") is not None
_SKIP_REASON = "requires Apple Silicon and mlx"


def _use_real_launch_hook(scheduler):
    from sglang.srt.managers.scheduler import Scheduler

    scheduler._on_step_launch.side_effect = Scheduler._on_step_launch.__get__(scheduler)


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxLaunchBookkeeping(unittest.TestCase):
    """run_batch-style bookkeeping for the MLX overlap loop."""

    def _make_scheduler(self):
        scheduler = MagicMock()
        scheduler.forward_ct = 0
        scheduler._sched_idled = False
        _use_real_launch_hook(scheduler)
        result = MagicMock()
        result.next_token_ids = None
        scheduler.tp_worker.finalize_mlx_result.return_value = result
        return scheduler

    def test_prepare_launch_advances_forward_ct_and_runs_predicate(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        scheduler = self._make_scheduler()
        batch = MagicMock()

        SchedulerMlxOverlapMixin._prepare_mlx_launch(scheduler, batch)

        self.assertEqual(scheduler.forward_ct, 1)
        self.assertEqual(batch.forward_iter, 1)
        self.assertIsInstance(batch.launch_ts, float)
        scheduler.profiler_manager._profile_batch_predicate.assert_called_once_with(
            batch
        )

    def test_forward_ct_advances_once_per_launch(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        scheduler = self._make_scheduler()

        for expected in (1, 2, 3):
            SchedulerMlxOverlapMixin._prepare_mlx_launch(scheduler, MagicMock())
            self.assertEqual(scheduler.forward_ct, expected)

        self.assertEqual(
            scheduler.profiler_manager._profile_batch_predicate.call_count, 3
        )

    def test_finalize_does_not_double_count_launch(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        scheduler = self._make_scheduler()
        pending = MagicMock()

        SchedulerMlxOverlapMixin._prepare_mlx_launch(scheduler, pending.batch_copy)
        SchedulerMlxOverlapMixin._finalize_mlx_pending_job(scheduler, pending)

        self.assertEqual(scheduler.forward_ct, 1)
        self.assertEqual(pending.batch_copy.forward_iter, 1)
        scheduler.process_batch_result.assert_called_once()


class _StopLoop(Exception):
    """Sentinel to break out of the event loop's ``while True``."""


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestOverlapLoopStampsLaunchTs(unittest.TestCase):
    """Every batch the MLX overlap loop launches must carry ``launch_ts``.

    ``Scheduler.run_batch`` stamps ``batch.launch_ts`` on every forward, and
    ``process_batch_result`` -> ``_record_step_counters`` subtracts it
    unconditionally for prefill/decode batches.  The MLX overlap loop bypasses
    ``run_batch``, so if its launch paths skip the stamp, the first real
    request's result processing raises ``TypeError: float - NoneType`` and
    kills the scheduler (health-check requests are filtered from the counters,
    which keeps ``/health_generate`` green while every real request crashes).
    """

    def _make_scheduler(self, *, recv_side_effect):
        from collections import deque

        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        scheduler = MagicMock()
        scheduler.forward_ct = 0
        scheduler._sched_idled = False
        scheduler._prepare_mlx_launch.side_effect = lambda batch: (
            SchedulerMlxOverlapMixin._prepare_mlx_launch(scheduler, batch)
        )
        _use_real_launch_hook(scheduler)
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.waiting_queue = []
        scheduler.result_queue = deque()
        scheduler.ingest_requests.side_effect = recv_side_effect
        result = MagicMock()
        result.next_token_ids = None
        scheduler.tp_worker.finalize_mlx_result.return_value = result
        return scheduler

    def test_fresh_launch_stamps_launch_ts_before_input_resolution(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )
        from sglang.srt.hardware_backend.mlx.tp_worker import MlxLaunch

        scheduler = self._make_scheduler(recv_side_effect=[[], _StopLoop()])

        batch = MagicMock()
        events = []
        scheduler.profiler_manager._profile_batch_predicate.side_effect = (
            lambda _batch: events.append("profile")
        )
        launch_ts_at_copy_time = []
        batch.copy.side_effect = lambda: (
            launch_ts_at_copy_time.append(batch.launch_ts),
            MagicMock(),
        )[1]
        plan = MagicMock()
        plan.batch_to_run = batch
        scheduler.get_next_batch_to_run.return_value = plan
        scheduler.tp_worker.async_forward_batch_generation_mlx.side_effect = (
            lambda _batch: (
                events.append("forward"),
                MlxLaunch(
                    lazy_tokens=None,
                    prefills=[],
                    extends=[],
                    decode=None,
                    mode="extend",
                ),
            )[1]
        )

        with (
            patch(
                "sglang.srt.managers.scheduler.time.monotonic",
                side_effect=lambda: (events.append("launch_ts"), 1.0)[1],
            ),
            patch(
                "sglang.srt.hardware_backend.mlx.scheduler_mixin.resolve_forward_inputs",
                side_effect=lambda *_args: events.append("resolve_inputs"),
            ),
            self.assertRaises(_StopLoop),
        ):
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)

        self.assertEqual(events, ["launch_ts", "profile", "resolve_inputs", "forward"])
        self.assertEqual(len(launch_ts_at_copy_time), 1)
        self.assertEqual(launch_ts_at_copy_time[0], 1.0)

    def _run_two_decodes(self, *, still_running):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )
        from sglang.srt.hardware_backend.mlx.tp_worker import MlxLaunch

        # Iteration 1: fresh decode launch.  Iteration 2: chain a second
        # decode on top of it.  Iteration 3: stop.
        scheduler = self._make_scheduler(recv_side_effect=[[], [], _StopLoop()])

        events = []
        req = MagicMock()
        req.finished.return_value = False
        scheduler.running_reqs = [req] if still_running else []
        batch = MagicMock()
        batch.reqs = [req]
        fresh_copy = MagicMock()
        batch.copy.return_value = fresh_copy
        chained_copy = MagicMock()
        chained_copy.launch_ts = None
        fresh_copy.copy.return_value = chained_copy
        plan = MagicMock()
        plan.batch_to_run = batch
        scheduler.get_next_batch_to_run.return_value = plan

        pending_decode = MagicMock()
        scheduler.tp_worker.async_forward_batch_generation_mlx.return_value = MlxLaunch(
            lazy_tokens=MagicMock(),
            prefills=[],
            extends=[],
            decode=pending_decode,
            mode="decode",
        )
        scheduler.tp_worker.async_chained_decode_mlx.side_effect = lambda _decode: (
            events.append("chained_forward"),
            MlxLaunch(
                lazy_tokens=MagicMock(),
                prefills=[],
                extends=[],
                decode=MagicMock(),
                mode="decode",
            ),
        )[1]

        launch_times = iter((1.0, 2.0))

        def record_launch_ts():
            launch_ts = next(launch_times)
            events.append(f"launch_ts:{launch_ts}")
            return launch_ts

        with (
            patch(
                "sglang.srt.managers.scheduler.time.monotonic",
                side_effect=record_launch_ts,
            ),
            patch(
                "sglang.srt.hardware_backend.mlx.scheduler_mixin.resolve_forward_inputs"
            ),
            self.assertRaises(_StopLoop),
        ):
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)
        return scheduler, events, batch, chained_copy

    def test_chained_launch_restamps_launch_ts(self):
        scheduler, events, batch, chained_copy = self._run_two_decodes(
            still_running=True
        )

        scheduler.tp_worker.async_chained_decode_mlx.assert_called_once()
        self.assertLess(events.index("launch_ts:2.0"), events.index("chained_forward"))
        self.assertEqual(chained_copy.launch_ts, 2.0)
        # The live batch only needs the iteration for SWA maintenance before
        # the next fresh launch; per-step timing consumes the batch copy.
        self.assertEqual(batch.forward_iter, 2)
        self.assertEqual(batch.launch_ts, 1.0)

    def test_no_chain_after_a_request_left_running(self):
        scheduler, _, _, _ = self._run_two_decodes(still_running=False)
        scheduler.tp_worker.async_chained_decode_mlx.assert_not_called()


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestOverlapLoopGracefulExit(unittest.TestCase):
    """The MLX overlap loop must honor ``gracefully_exit`` like the standard loops.

    ``handle_shutdown`` (ShutdownReq) only sets ``scheduler.gracefully_exit``;
    actual teardown happens after the event loop returns —
    ``run_scheduler_process``'s ``finally`` calls ``release_host_resources()``
    only once the loop breaks.  ``event_loop_normal`` and ``event_loop_overlap``
    check the flag at the top of every iteration; a loop that never checks it
    spins forever, so the TokenizerManager's shutdown path times out after its
    15 s grace period and falls back to ``kill_process_tree`` — host resources
    never get their user-space release.
    """

    def _make_scheduler(self, *, recv_side_effect):
        from collections import deque

        scheduler = MagicMock()
        scheduler.forward_ct = 0
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.waiting_queue = []
        scheduler.result_queue = deque()
        recv_requests = MagicMock(side_effect=recv_side_effect)

        def ingest_requests():
            reqs = recv_requests()
            # Ingestion dispatches the shutdown request before the loop resumes.
            if reqs:
                scheduler.gracefully_exit = True
            return reqs

        scheduler.ingest_requests.side_effect = ingest_requests
        plan = MagicMock()
        plan.batch_to_run = None
        scheduler.get_next_batch_to_run.return_value = plan
        return scheduler

    def test_loop_exits_after_shutdown_req(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        # Iteration 1: recv the ShutdownReq stand-in (flag flips inside
        # process_input_requests).  Iteration 2 must break before polling
        # again; the sentinel raising instead means the loop never exits.
        scheduler = self._make_scheduler(recv_side_effect=[[MagicMock()], _StopLoop()])

        with patch(
            "sglang.srt.hardware_backend.mlx.scheduler_mixin.mx.synchronize"
        ) as synchronize:
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)

        self.assertEqual(scheduler.ingest_requests.call_count, 1)
        synchronize.assert_called_once_with()

    def test_loop_exits_when_shutdown_arrives_while_paused(self):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        # A paused engine still recvs and processes control requests — that is
        # how unpause (and shutdown) arrive — but `continue`s past the rest of
        # the body.  The flag check must sit above the paused-continue, like in
        # event_loop_normal/event_loop_overlap, or shutdown during a pause
        # spins forever.
        scheduler = self._make_scheduler(recv_side_effect=[[MagicMock()], _StopLoop()])
        scheduler.pause_state = PauseState()
        scheduler.pause_state.pause()

        with patch(
            "sglang.srt.hardware_backend.mlx.scheduler_mixin.mx.synchronize"
        ) as synchronize:
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)

        self.assertEqual(scheduler.ingest_requests.call_count, 1)
        scheduler.get_next_batch_to_run.assert_not_called()
        synchronize.assert_called_once_with()


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestRetractPauseDrainsInflightJob(unittest.TestCase):
    """``pause_generation(mode="retract")`` must process the in-flight MLX job first.

    The MLX overlap loop leaves a launched job queued in ``result_queue`` at
    the top of each iteration.  A retract-mode pause that does not drain it
    retracts the job's requests and frees their KV, and on resume the loop
    processes the stale job for requests that are back in the waiting queue.
    """

    def _make_scheduler(self, *, ingest_steps, events):
        from collections import deque

        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )
        from sglang.srt.hardware_backend.mlx.tp_worker import MlxLaunch
        from sglang.srt.managers.scheduler import Scheduler

        scheduler = MagicMock()
        scheduler.forward_ct = 0
        scheduler._sched_idled = False
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.enable_overlap_mlx = True
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.chunked_req = None
        scheduler.decode_offload_manager = None
        scheduler.hisparse_coordinator = None
        scheduler.dllm_config = None
        scheduler.last_batch = None
        scheduler.waiting_queue = []
        scheduler.result_queue = deque()
        scheduler.metrics_reporter.current_scheduler_metrics_enabled = False
        for name in (
            "_prepare_mlx_launch",
            "_finalize_mlx_pending_job",
            "_drain_mlx_pending_jobs",
        ):
            getattr(scheduler, name).side_effect = getattr(
                SchedulerMlxOverlapMixin, name
            ).__get__(scheduler)
        scheduler.pause_generation.side_effect = Scheduler.pause_generation.__get__(
            scheduler
        )
        scheduler._retract_batches.side_effect = Scheduler._retract_batches.__get__(
            scheduler
        )
        scheduler._start_pause_window.side_effect = (
            Scheduler._start_pause_window.__get__(scheduler)
        )

        req = MagicMock()
        req.rid = "r1"
        req.finished.return_value = False
        batch = MagicMock()
        batch.reqs = [req]
        batch.return_logprob = False
        batch.forward_mode.is_extend.return_value = False
        batch.copy.side_effect = lambda: MagicMock(reqs=list(batch.reqs))
        batch.filter_batch.side_effect = lambda keep_indices: setattr(
            batch, "reqs", [batch.reqs[i] for i in keep_indices]
        )
        scheduler.running_batch = batch

        def get_next_batch_to_run(running_batch, last_batch):
            plan = MagicMock()
            plan.running_batch = running_batch
            plan.batch_to_run = running_batch if running_batch.reqs else None
            return plan

        scheduler.get_next_batch_to_run.side_effect = get_next_batch_to_run
        # A decode launch without a chainable handle: one job in flight.
        scheduler.tp_worker.async_forward_batch_generation_mlx.side_effect = lambda b: (
            events.append(("launch", [r.rid for r in b.reqs])),
            MlxLaunch(
                lazy_tokens=None,
                prefills=[],
                extends=[],
                decode=None,
                mode="decode",
            ),
        )[1]
        result = MagicMock()
        result.next_token_ids = None
        scheduler.tp_worker.finalize_mlx_result.return_value = result
        scheduler.process_batch_result.side_effect = lambda b, _r: events.append(
            ("process", [r.rid for r in b.reqs])
        )

        steps = iter(ingest_steps)

        def ingest_requests():
            step = next(steps, None)
            if step is None:
                raise _StopLoop()
            step(scheduler)

        scheduler.ingest_requests.side_effect = ingest_requests
        return scheduler

    def _run_loop(self, scheduler, events):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
            SchedulerMlxOverlapMixin,
        )

        def fake_retract_all(reqs, **_kwargs):
            events.append(("retract", [r.rid for r in reqs]))
            return []

        with (
            patch("sglang.srt.managers.scheduler.retract_all", fake_retract_all),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=MagicMock(pp_size=1),
            ),
            patch(
                "sglang.srt.hardware_backend.mlx.scheduler_mixin.resolve_forward_inputs"
            ),
            self.assertRaises(_StopLoop),
        ):
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)

    def _pause(self, mode):
        from sglang.srt.managers.io_struct import PauseGenerationReqInput

        return lambda s: s.pause_generation(PauseGenerationReqInput(mode=mode))

    @staticmethod
    def _resume(scheduler):
        scheduler.pause_state = PauseState()

    def test_retract_pause_processes_inflight_job_before_retract(self):
        # Iteration 1 launches a decode job.  Iteration 2 pauses with retract
        # while that job is in flight.  Iteration 3 resumes; the retracted
        # request is no longer running, so the loop idles.
        events = []
        queue_after_pause = []
        pause = self._pause("retract")
        scheduler = self._make_scheduler(
            ingest_steps=[
                lambda s: None,
                lambda s: (pause(s), queue_after_pause.append(len(s.result_queue))),
                self._resume,
            ],
            events=events,
        )

        # Publish MLX's overlap loop: the torch overlap drain stays off.
        with (
            patch("sglang.srt.hardware_backend.mlx.runtime.use_mlx", return_value=True),
            get_context().override_server_args(disable_overlap_schedule=False),
        ):
            self._run_loop(scheduler, events)

        self.assertEqual(
            events,
            [("launch", ["r1"]), ("process", ["r1"]), ("retract", ["r1"])],
        )
        self.assertEqual(queue_after_pause, [0])
        self.assertEqual(len(scheduler.result_queue), 0)


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxPromptLogprobAdmission(unittest.TestCase):
    """MLX prefill returns no input logprobs, with or without --mlx-enable-sampling."""

    def _admit(self, *, logprob_start_len, mlx_enable_sampling):
        from array import array

        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_session_radix_cache = False
        scheduler.model_config = SimpleNamespace(
            hf_eos_token_id={1}, token_id_vocab_size=128
        )
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.tokenizer = None
        scheduler.dllm_config = None
        scheduler.uocr_runtime = None
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.max_req_input_len = 64
        scheduler._embedding_preserve_last_token_id = None
        scheduler.grammar_manager = MagicMock()
        scheduler.grammar_manager.process_req_with_grammar.return_value = False
        for name in (
            "_maybe_namespace_elastic_radix_cache",
            "_record_kv_event_lora_name",
            "init_req_max_new_tokens",
            "_bind_pp_arrival_prefetch",
            "invariant_checker",
            "_add_request_to_queue",
        ):
            setattr(scheduler, name, MagicMock())

        recv_req = TokenizedGenerateReqInput(
            rid="r",
            input_text="",
            input_ids=array("q", [5, 6, 7]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=True,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            bootstrap_port=1,
        )
        with (
            get_context().override_server_args(mlx_enable_sampling=mlx_enable_sampling),
            get_parallel().override(tp_rank=0),
            patch("sglang.srt.managers.scheduler.use_mlx", return_value=True),
        ):
            scheduler.handle_generate_request(recv_req)

        scheduler._add_request_to_queue.assert_called_once()
        return scheduler._add_request_to_queue.call_args.args[0]

    def test_prompt_logprobs_rejected_and_output_logprobs_admitted(self):
        """A prompt-logprob request must come back as a 400 whether or not
        --mlx-enable-sampling is set; an output-only one must be admitted."""
        from sglang.srt.managers.req_types import FINISH_ABORT

        for mlx_enable_sampling in (False, True):
            with self.subTest(mlx_enable_sampling=mlx_enable_sampling):
                req = self._admit(
                    logprob_start_len=0, mlx_enable_sampling=mlx_enable_sampling
                )
                self.assertIsInstance(req.to_finish, FINISH_ABORT)
                self.assertEqual(req.to_finish.status_code, HTTPStatus.BAD_REQUEST)
                self.assertIn("Prompt input logprobs", req.to_finish.message)

        req = self._admit(logprob_start_len=-1, mlx_enable_sampling=False)
        self.assertIsNone(req.to_finish)
        self.assertTrue(req.return_logprob)


if __name__ == "__main__":
    unittest.main()
