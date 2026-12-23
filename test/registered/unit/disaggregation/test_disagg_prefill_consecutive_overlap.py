"""Unit tests for disaggregated prefill overlap drain gating and fast SWA page indices."""

from __future__ import annotations

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import state_indices_per_entry
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.mem_cache.dsv41_request_window import RequestWindow
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


class _FakeBatch:
    def __init__(
        self,
        name: str,
        *,
        extend_lens: list[int] | None = None,
        reqs: list[SimpleNamespace] | None = None,
    ) -> None:
        self.name = name
        self.extend_lens = extend_lens
        self.reqs = reqs or []

    def copy(self) -> _FakeBatch:
        return _FakeBatch(
            self.name,
            extend_lens=None if self.extend_lens is None else list(self.extend_lens),
            reqs=list(self.reqs),
        )


class _DummyDisaggOverlapScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, batches: list[_FakeBatch | None]) -> None:
        self._batches = deque(batches)
        self.actions: list[tuple[str, str | None]] = []
        self.gracefully_exit = False
        self.pause_state = SimpleNamespace(paused=False, may_launch=lambda: True)
        self.dp_attn_adapter = SimpleNamespace(shutdown_vote_pending=lambda: False)
        self.running_batch = SimpleNamespace()
        self.last_batch = None
        self.chunked_req = None
        self.cur_batch_for_debug = None
        self.waiting_queue = []
        self.enable_staging = False
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.tree_cache = None
        self.disagg_prefill_transfer_queue = []
        self._war_barrier_enabled = True
        self._sched_idled = False
        self.inflight_steps = InflightSteps()
        self.invariant_checker = SimpleNamespace(run=lambda *_a, **_k: None)
        self.model_worker = SimpleNamespace(
            last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)
        )
        self.active_worker = self.model_worker
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=lambda _wq: []
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )

    def increment_scheduler_iterations(self) -> None:
        pass

    def _is_continuous_input_polling_enabled(self) -> bool:
        return False

    def _is_transfer_wait_polling_enabled(self) -> bool:
        return False

    def _is_hicache_wait_polling_enabled(self) -> bool:
        return False

    def ingest_requests(self, stop_at_pause: bool = False) -> bool:
        if not self._batches:
            raise _StopLoop
        return False

    def get_next_disagg_prefill_batch_to_run(
        self, running_batch, last_batch, should_retry_storage_prefetch: bool = True
    ) -> NextBatchPlan:
        batch = self._batches.popleft()
        self.actions.append(("prepare", batch.name if batch is not None else None))
        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    def run_batch(self, batch: _FakeBatch) -> SimpleNamespace:
        self.actions.append(("launch", batch.name))
        return SimpleNamespace(
            name=batch.name, logits_output=SimpleNamespace(mm_input_embeds=object())
        )

    def process_batch_result(self, batch: _FakeBatch, result: SimpleNamespace) -> None:
        self.actions.append(("process_result", batch.name))

    def process_disagg_prefill_transfer_queue(self) -> None:
        self.actions.append(("transfer_poll", None))

    def _apply_war_barrier(self) -> None:
        self.actions.append(("barrier", None))

    def is_disagg_prefill_batch_result_ready(
        self, batch_result, completion_status
    ) -> bool:
        return True

    def _yield_gil_if_needed(self) -> None:
        pass

    def on_idle(self) -> None:
        self.actions.append(("idle", None))


class TestDisaggPrefillConsecutiveOverlap(CustomTestCase):
    def test_disable_overlap_after_prefill_drains_before_next_launch(self) -> None:
        sched = _DummyDisaggOverlapScheduler([_FakeBatch("B1"), _FakeBatch("B2"), None])
        with envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(True):
            with self.assertRaises(_StopLoop):
                sched.event_loop_overlap_disagg_prefill()

        self.assertEqual(
            sched.actions,
            [
                ("prepare", "B1"),
                ("launch", "B1"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", "B2"),
                ("process_result", "B1"),
                ("launch", "B2"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", None),
                ("process_result", "B2"),
                ("transfer_poll", None),
            ],
        )

    def test_disable_overlap_takes_precedence_over_continuous_input_polling(
        self,
    ) -> None:
        ready_flags = deque([False, True])
        ingest_flags = deque([False, False, True, False])
        sched = _DummyDisaggOverlapScheduler(
            [_FakeBatch("B1"), None, _FakeBatch("B2"), None]
        )
        sched._is_continuous_input_polling_enabled = lambda: True  # type: ignore[method-assign]
        sched.is_disagg_prefill_batch_result_ready = (  # type: ignore[method-assign]
            lambda _res, _st: ready_flags.popleft() if ready_flags else True
        )

        def _ingest(stop_at_pause: bool = False) -> bool:
            if not sched._batches:
                raise _StopLoop
            return ingest_flags.popleft() if ingest_flags else False

        sched.ingest_requests = _ingest  # type: ignore[method-assign]

        with envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(True):
            with self.assertRaises(_StopLoop):
                sched.event_loop_overlap_disagg_prefill()

        self.assertEqual(
            sched.actions,
            [
                ("prepare", "B1"),
                ("launch", "B1"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", None),
                ("prepare", "B2"),
                ("process_result", "B1"),
                ("launch", "B2"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", None),
                ("process_result", "B2"),
                ("transfer_poll", None),
            ],
        )

    def test_default_keeps_two_forwards_queued_before_result_drain(self) -> None:
        sched = _DummyDisaggOverlapScheduler([_FakeBatch("B1"), _FakeBatch("B2"), None])
        with (
            envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
            envs.SGLANG_OPT_DISAGG_PREFILL_OVERLAP_MIN_TOKENS.override(0),
        ):
            with self.assertRaises(_StopLoop):
                sched.event_loop_overlap_disagg_prefill()

        self.assertEqual(
            sched.actions,
            [
                ("prepare", "B1"),
                ("launch", "B1"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", "B2"),
                ("launch", "B2"),
                ("process_result", "B1"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", None),
                ("process_result", "B2"),
                ("transfer_poll", None),
            ],
        )

    def test_min_tokens_drains_short_or_pre_eager_batches_and_overlaps_large_bcg(
        self,
    ) -> None:
        mm_req = SimpleNamespace(multimodal_inputs=object())
        text_req = SimpleNamespace(multimodal_inputs=None)
        sched = _DummyDisaggOverlapScheduler(
            [
                _FakeBatch("B1_short", extend_lens=[4096, 4096], reqs=[text_req]),
                _FakeBatch("B2_large", extend_lens=[32768], reqs=[text_req]),
                _FakeBatch("B3_large", extend_lens=[20480, 20480], reqs=[text_req]),
                _FakeBatch("B4_mm_eager", extend_lens=[8192], reqs=[mm_req]),
                None,
            ]
        )
        with (
            envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
            envs.SGLANG_OPT_DISAGG_PREFILL_OVERLAP_MIN_TOKENS.override(24576),
        ):
            with self.assertRaises(_StopLoop):
                sched.event_loop_overlap_disagg_prefill()

        self.assertEqual(
            sched.actions,
            [
                ("prepare", "B1_short"),
                ("launch", "B1_short"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", "B2_large"),
                ("process_result", "B1_short"),
                ("launch", "B2_large"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", "B3_large"),
                ("launch", "B3_large"),
                ("process_result", "B2_large"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", "B4_mm_eager"),
                ("process_result", "B3_large"),
                ("launch", "B4_mm_eager"),
                ("transfer_poll", None),
                ("barrier", None),
                ("prepare", None),
                ("process_result", "B4_mm_eager"),
                ("transfer_poll", None),
            ],
        )

    def _assert_launch_order(self, sched, *, overlap: bool) -> None:
        with (
            envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
            envs.SGLANG_OPT_DISAGG_PREFILL_OVERLAP_MIN_TOKENS.override(24576),
            self.assertRaises(_StopLoop),
        ):
            sched.event_loop_overlap_disagg_prefill()
        self.assertEqual(
            sched.actions.index(("launch", "B2"))
            < sched.actions.index(("process_result", "B1")),
            overlap,
        )
        pending = sched.inflight_steps.oldest().result
        self.assertIsNone(pending.logits_output.mm_input_embeds)

    def test_image_overlap_requires_replay_support(self) -> None:
        image = SimpleNamespace(modality=Modality.IMAGE)
        video = SimpleNamespace(modality=Modality.VIDEO)
        enabled = SimpleNamespace(supports_image_inputs=lambda: True)
        disabled = SimpleNamespace(supports_image_inputs=lambda: False)
        for items, adapter, capture, overlap in (
            ([image], enabled, True, True),
            ([], enabled, True, True),
            ([image, video], enabled, True, False),
            (None, enabled, True, False),
            ([image], enabled, False, False),
            ([image], disabled, True, False),
            ([image], object(), True, False),
        ):
            with self.subTest(items=items, adapter=adapter, capture=capture):
                req = SimpleNamespace(multimodal_inputs=SimpleNamespace(mm_items=items))
                sched = _DummyDisaggOverlapScheduler(
                    [
                        _FakeBatch("B1", extend_lens=[32768]),
                        _FakeBatch("B2", reqs=[SimpleNamespace(), req]),
                    ]
                )
                runner = SimpleNamespace(
                    enable_cp_bcg_capture=capture, prefill_cp_bcg_input=adapter
                )
                sched.tp_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(prefill_cuda_graph_runner=runner)
                )
                self._assert_launch_order(sched, overlap=overlap)

    def test_backlog_only_bypasses_the_short_batch_drain(self) -> None:
        for backlog in ("waiting", "chunked"):
            for req, overlap in (
                (SimpleNamespace(), True),
                (SimpleNamespace(input_embeds=[[1.0]]), False),
                (SimpleNamespace(positional_embed_overrides=object()), False),
                (SimpleNamespace(multimodal_inputs=object()), False),
            ):
                with self.subTest(backlog=backlog, req=req):
                    sched = _DummyDisaggOverlapScheduler(
                        [
                            _FakeBatch("B1", extend_lens=[64]),
                            _FakeBatch("B2", reqs=[req]),
                        ]
                    )
                    if backlog == "waiting":
                        sched.waiting_queue.append(object())
                    else:
                        sched.chunked_req = object()
                    self._assert_launch_order(sched, overlap=overlap)

    def test_request_window_page_indices_matches_torch_reference(self) -> None:
        win = object.__new__(RequestWindow)
        win.page_size = 64
        win.capacity = 4096

        for slot, start, end in (
            (0, 0, 4096),
            (7, 3968, 8064),
            (13, 128, 193),
            (5, 2048, 2048),
        ):
            got = win.page_indices(slot, start, end)
            ref_pos = torch.arange(start, end, win.page_size)
            ref = (
                ((slot * win.capacity + ref_pos % win.capacity) // win.page_size)
                .to(torch.int32)
                .numpy()
            )
            self.assertEqual(got.dtype, np.int32)
            np.testing.assert_array_equal(got, ref)

    def test_state_indices_per_entry_deduplicates_shared_builders(self) -> None:
        swa_builder = Mock(return_value=np.array([10, 11], dtype=np.int32))
        window_builder = Mock(side_effect=lambda name: f"win:{name}")
        kv_args = SimpleNamespace(state_sub_pools=[None, None, "sub0"])
        state_types = [StateType.SWA, StateType.BLOCK_SCALE_SWA, StateType.SWA]
        out = state_indices_per_entry(
            kv_args,
            state_types,
            {
                StateType.SWA: swa_builder,
                StateType.BLOCK_SCALE_SWA: swa_builder,
            },
            window_builder,
        )
        self.assertEqual(len(out), 3)
        swa_builder.assert_called_once_with()
        window_builder.assert_called_once_with("sub0")
        np.testing.assert_array_equal(out[0], out[1])
        self.assertEqual(out[2], "win:sub0")


if __name__ == "__main__":
    unittest.main()
