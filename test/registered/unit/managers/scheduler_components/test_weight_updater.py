"""Unit tests for SchedulerWeightUpdaterManager EPD pull-cache drain, cross-rank consensus, and KV memory lifecycle."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.constants import (
    GPU_MEMORY_TYPE_KV_CACHE,
    GPU_MEMORY_TYPE_WEIGHTS,
)
from sglang.srt.disaggregation.encoder.pull_cache import _EPDPullCacheManager
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.scheduler_components import weight_updater as wu_mod
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.embedding_cache_controller import EmbeddingCacheController
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_parallel


def _make_manager(
    *,
    pull_mgr=None,
    is_fully_idle=None,
    paused: bool = False,
) -> SchedulerWeightUpdaterManager:
    model = torch.nn.Linear(4, 4)
    runner = SimpleNamespace(
        model=model,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.ones((2, 4))),
    )
    tp_worker = SimpleNamespace(
        model_runner=runner,
        weight_update_runners=lambda: [("target", runner)],
    )
    memory_saver = MagicMock(enabled=False)
    flush_cache = MagicMock(return_value=True)
    mm_receiver = (
        SimpleNamespace(
            waiting_list=[],
            pull_cache_manager=pull_mgr,
            _pull_cache_manager=pull_mgr,
        )
        if pull_mgr is not None
        else None
    )
    scheduler = SimpleNamespace(
        pause_state=SimpleNamespace(paused=paused),
        disaggregation_mode=DisaggregationMode.NULL,
        request_lists=lambda: {},
        mm_receiver=mm_receiver,
    )
    if is_fully_idle is None:
        if pull_mgr is not None and hasattr(pull_mgr, "is_idle"):
            is_fully_idle = lambda **kwargs: bool(pull_mgr.is_idle())
        else:
            is_fully_idle = lambda **kwargs: True
    return SchedulerWeightUpdaterManager(
        tp_worker=tp_worker,
        spec_worker=None,
        memory_saver_adapter=memory_saver,
        flush_cache=flush_cache,
        is_fully_idle=is_fully_idle,
        scheduler=scheduler,
    )


class TestWeightUpdaterEpdPullCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        enter_scope(
            self, get_parallel().override(tp_group=SimpleNamespace(cpu_group=None))
        )

    def test_release_drains_epd_pull_cache_before_idle_vote(self):
        events: list[tuple] = []
        state = {"unpins_drained": False}

        pull_mgr = SimpleNamespace(
            memory_released=False,
            drain=lambda timeout: (
                events.append(("drain", timeout)),
                state.__setitem__("unpins_drained", True),
                True,
            )[-1],
            is_idle=lambda: (
                events.append(("is_idle", state["unpins_drained"])),
                state["unpins_drained"],
            )[-1],
            release_memory_occupation=lambda: (
                events.append(("pull_release",)),
                True,
            )[-1],
            resume_memory_occupation=lambda: events.append(("pull_resume",)),
        )

        def _is_fully_idle(*, ignore_waiting=False):
            events.append(("scheduler_idle", ignore_waiting))
            return bool(pull_mgr.is_idle())

        mgr = _make_manager(
            pull_mgr=pull_mgr, is_fully_idle=_is_fully_idle, paused=True
        )

        def _all_gather(val):
            events.append(("all_gather", val))
            return [val]

        with (
            patch.object(
                wu_mod, "control_request_all_gather_object", side_effect=_all_gather
            ),
            patch.object(
                wu_mod,
                "control_request_barrier",
                side_effect=lambda: events.append(("barrier",)),
            ),
            patch.object(
                wu_mod.torch,
                "get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            out = mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )

        self.assertTrue(out.success)
        self.assertEqual(mgr.offload_tags, {GPU_MEMORY_TYPE_KV_CACHE})
        drain_idx = next(i for i, e in enumerate(events) if e[0] == "drain")
        idle_idx = next(i for i, e in enumerate(events) if e[0] == "scheduler_idle")
        gather_idx = next(i for i, e in enumerate(events) if e[0] == "all_gather")
        rel_idx = next(i for i, e in enumerate(events) if e[0] == "pull_release")
        self.assertLess(drain_idx, idle_idx)
        self.assertLess(idle_idx, gather_idx)
        self.assertLess(gather_idx, rel_idx)
        self.assertEqual(events[gather_idx], ("all_gather", True))

    def test_drain_failure_votes_not_idle_before_all_gather_and_propagates_pp_error(
        self,
    ):
        gathered_votes: list[bool] = []
        release_calls: list[int] = []
        pull_mgr = SimpleNamespace(
            memory_released=False,
            drain=lambda _timeout: False,
            is_idle=lambda: True,
            release_memory_occupation=lambda: (release_calls.append(1), True)[-1],
            resume_memory_occupation=lambda: None,
        )
        # Even if scheduler.is_fully_idle returns True, drain_ok=False forces idle=False.
        mgr = _make_manager(pull_mgr=pull_mgr, is_fully_idle=lambda **kwargs: True)
        req = ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])

        with (
            patch.object(
                wu_mod,
                "control_request_all_gather_object",
                side_effect=lambda val: (gathered_votes.append(val), [val, True])[-1],
            ),
            patch.object(wu_mod, "control_request_barrier") as barrier_mock,
        ):
            out = mgr.release_memory_occupation(req)

        self.assertFalse(out.success)
        self.assertEqual(gathered_votes, [False])
        self.assertEqual(release_calls, [])
        self.assertIsNotNone(req.pp_upstream_error)
        self.assertEqual(out.message, req.pp_upstream_error)
        self.assertEqual(mgr.offload_tags, set())
        self.assertEqual(barrier_mock.call_count, 0)

        # Downstream PP stage sees pp_upstream_error and skips collectives/pauses cleanly.
        downstream_mgr = _make_manager(pull_mgr=None)
        downstream_out = downstream_mgr.release_memory_occupation(req)
        self.assertFalse(downstream_out.success)
        self.assertEqual(downstream_out.message, req.pp_upstream_error)
        self.assertEqual(downstream_mgr.offload_tags, set())

    def test_single_rank_pull_release_failure_rolls_back_peer_and_skips_barriers(self):
        events: list[str] = []
        state = {"released": False}

        def _release():
            events.append("pull_release")
            state["released"] = True
            return True

        def _resume():
            events.append("pull_resume_rollback")
            state["released"] = False

        pull_mgr = SimpleNamespace(
            memory_released=False,
            drain=lambda _timeout: True,
            is_idle=lambda: True,
            release_memory_occupation=_release,
            resume_memory_occupation=_resume,
        )
        mgr = _make_manager(pull_mgr=pull_mgr, is_fully_idle=lambda **kwargs: True)
        req = ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])

        # Call 1 (idle vote): both ranks vote True -> [True, True].
        # Call 2 (pull release consensus): rank 0 succeeded (True), peer rank 1 failed (False).
        gather_calls = []

        def _gather_side_effect(local_val):
            gather_calls.append(local_val)
            if len(gather_calls) == 1:
                return [True, True]
            return [local_val, False]

        with (
            patch.object(
                wu_mod,
                "control_request_all_gather_object",
                side_effect=_gather_side_effect,
            ),
            patch.object(
                wu_mod,
                "control_request_barrier",
                side_effect=lambda: events.append("barrier"),
            ),
            patch.object(
                wu_mod.torch,
                "get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            out = mgr.release_memory_occupation(req)

        self.assertFalse(out.success)
        self.assertEqual(gather_calls, [True, True])
        self.assertEqual(events, ["pull_release", "pull_resume_rollback"])
        self.assertFalse(state["released"])
        self.assertEqual(mgr.offload_tags, set())
        self.assertFalse(mgr.memory_saver_adapter.pause.called)
        self.assertIn("EPD pull-cache memory occupation", out.message)
        self.assertEqual(req.pp_upstream_error, out.message)

    def test_kv_cache_tag_releases_and_resumes_real_epd_pull_cache(self):
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.float32,
        )
        pull_mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.float32,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )
        mgr = _make_manager(pull_mgr=pull_mgr)
        try:
            with (
                patch.object(
                    wu_mod,
                    "control_request_all_gather_object",
                    side_effect=lambda v: [v],
                ),
                patch.object(wu_mod, "control_request_barrier"),
                patch.object(wu_mod, "assert_weight_cache_inactive"),
                patch.object(
                    wu_mod,
                    "_export_static_state",
                    return_value={"buffers": []},
                ),
                patch.object(wu_mod, "_import_static_state"),
                patch.object(
                    wu_mod.torch,
                    "get_device_module",
                    return_value=SimpleNamespace(synchronize=lambda: None),
                ),
            ):
                # 1) Reserved waiting key blocks release before VMM pause.
                ctrl.reserve_waiting_keys(["img-busy"], [32], Modality.IMAGE)
                busy_out = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertFalse(busy_out.success)
                self.assertFalse(ctrl.memory_released)
                self.assertFalse(mgr.memory_saver_adapter.pause.called)

                # 2) WEIGHTS-only release skips blocking EPD pull-cache drain while
                #    is_idle() reaps completed deferred H2D unpins and keeps host pool live.
                ctrl.release_waiting_keys(["img-busy"])
                pull_mgr.defer_unpin(SimpleNamespace(query=lambda: True), ())
                w_rel = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_WEIGHTS])
                )
                self.assertTrue(w_rel.success)
                self.assertEqual(len(pull_mgr._deferred_unpins), 0)
                self.assertFalse(ctrl.memory_released)
                self.assertEqual(mgr.offload_tags, {GPU_MEMORY_TYPE_WEIGHTS})

                # 3) KV_CACHE release releases pull_mgr memory occupation and pauses KV.
                kv_rel = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertTrue(kv_rel.success)
                self.assertTrue(ctrl.memory_released)
                self.assertEqual(
                    mgr.offload_tags,
                    {GPU_MEMORY_TYPE_WEIGHTS, GPU_MEMORY_TYPE_KV_CACHE},
                )

                # 4) After lazy online resume (pull_mgr.resume_memory_occupation() without
                #    resume_memory_occupation RPC, so KV_CACHE stays in offload_tags),
                #    a subsequent KV_CACHE release still releases pull_mgr!
                pull_mgr.resume_memory_occupation()
                self.assertFalse(pull_mgr.memory_released)
                self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, mgr.offload_tags)
                kv_rel2 = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertTrue(kv_rel2.success)
                self.assertTrue(pull_mgr.memory_released)

                # 5) WEIGHTS-only resume leaves pull_mgr released; KV_CACHE resume restores it.
                mgr.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_WEIGHTS])
                )
                self.assertTrue(ctrl.memory_released)
                self.assertEqual(mgr.offload_tags, {GPU_MEMORY_TYPE_KV_CACHE})

                mgr.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertFalse(ctrl.memory_released)
                self.assertEqual(mgr.offload_tags, set())
        finally:
            pull_mgr.close()


if __name__ == "__main__":
    unittest.main()
