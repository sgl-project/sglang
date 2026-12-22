"""Unit tests for SchedulerWeightUpdaterManager EPD pull-cache drain, idle gate, and KV memory lifecycle."""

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
    tp_worker = SimpleNamespace(model_runner=runner)
    memory_saver = MagicMock(enabled=False)
    flush_cache = MagicMock(return_value=True)
    mm_receiver = (
        SimpleNamespace(waiting_list=[], _pull_cache_manager=pull_mgr)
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
        draft_worker=None,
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

    def test_release_drains_and_checks_epd_pull_cache_before_all_gather(self):
        events: list[tuple] = []
        state = {"unpins_drained": False}

        pull_mgr = SimpleNamespace(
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

        def _all_gather(idle_val):
            events.append(("all_gather", idle_val))
            return [idle_val]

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
        # _drain_epd_pull_cache() and is_fully_idle() must execute BEFORE
        # control_request_all_gather_object, and pull_mgr.release_memory_occupation()
        # only runs after all_gather succeeds.
        self.assertEqual(
            events,
            [
                ("drain", 5.0),
                ("scheduler_idle", True),
                ("is_idle", True),
                ("all_gather", True),
                ("pull_release",),
                ("barrier",),
            ],
        )
        mgr.memory_saver_adapter.pause.assert_called_once_with(GPU_MEMORY_TYPE_KV_CACHE)
        mgr.flush_cache.assert_called_once_with()

    def test_release_declines_when_epd_pull_cache_busy_locally_or_on_peer(self):
        # 1) Local pull_mgr remains busy after drain -> all_gather receives False,
        #    release declines before VMM pause or pull_mgr.release_memory_occupation().
        pull_mgr = MagicMock()
        pull_mgr.drain.return_value = False
        pull_mgr.is_idle.return_value = False
        mgr = _make_manager(pull_mgr=pull_mgr)

        with (
            patch.object(
                wu_mod,
                "control_request_all_gather_object",
                side_effect=lambda v: [v],
            ) as gather_mock,
            patch.object(wu_mod, "control_request_barrier") as barrier_mock,
        ):
            out = mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )

        self.assertFalse(out.success)
        pull_mgr.drain.assert_called_once_with(5.0)
        pull_mgr.is_idle.assert_called_once_with()
        gather_mock.assert_called_once_with(False)
        pull_mgr.release_memory_occupation.assert_not_called()
        mgr.memory_saver_adapter.pause.assert_not_called()
        mgr.flush_cache.assert_not_called()
        barrier_mock.assert_not_called()
        self.assertEqual(mgr.offload_tags, set())

        # 2) Local rank is idle (True), but peer rank's EPD pull cache is busy (False)
        #    in control_request_all_gather_object -> declines cleanly in lockstep.
        pull_mgr.reset_mock()
        pull_mgr.drain.return_value = True
        pull_mgr.is_idle.return_value = True
        with (
            patch.object(
                wu_mod,
                "control_request_all_gather_object",
                return_value=[True, False],
            ) as peer_gather,
            patch.object(wu_mod, "control_request_barrier") as peer_barrier,
        ):
            peer_out = mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )

        self.assertFalse(peer_out.success)
        peer_gather.assert_called_once_with(True)
        pull_mgr.release_memory_occupation.assert_not_called()
        mgr.memory_saver_adapter.pause.assert_not_called()
        peer_barrier.assert_not_called()
        self.assertEqual(mgr.offload_tags, set())

        # 3) Unexpected race where pull_mgr.release_memory_occupation() returns False
        #    past the idle gate trips AssertionError before pausing KV memory.
        pull_mgr.reset_mock()
        pull_mgr.drain.return_value = True
        pull_mgr.is_idle.return_value = True
        pull_mgr.release_memory_occupation.return_value = False
        with (
            patch.object(
                wu_mod,
                "control_request_all_gather_object",
                side_effect=lambda v: [v],
            ),
            patch.object(wu_mod, "control_request_barrier"),
            patch.object(
                wu_mod.torch,
                "get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            with self.assertRaisesRegex(
                AssertionError, "EPD pull-cache release failed past the idle gate"
            ):
                mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
        mgr.memory_saver_adapter.pause.assert_not_called()
        self.assertEqual(mgr.offload_tags, set())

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
                    return_value={"static": 1},
                    create=True,
                ),
                patch.object(wu_mod, "_import_static_state", create=True),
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
                self.assertFalse(ctrl._memory_released)
                mgr.memory_saver_adapter.pause.assert_not_called()

                # 2) Completed deferred H2D unpin drains during _drain_epd_pull_cache();
                #    WEIGHTS-only release/resume does NOT release pull_mgr's host pool.
                ctrl.release_waiting_keys(["img-busy"])
                pull_mgr.defer_unpin(SimpleNamespace(query=lambda: True), ())
                w_rel = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_WEIGHTS])
                )
                self.assertTrue(w_rel.success)
                self.assertEqual(len(pull_mgr._deferred_unpins), 0)
                self.assertFalse(ctrl._memory_released)
                self.assertEqual(mgr.offload_tags, {GPU_MEMORY_TYPE_WEIGHTS})

                # 3) KV_CACHE release releases pull_mgr memory occupation and pauses KV.
                kv_rel = mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertTrue(kv_rel.success)
                self.assertTrue(ctrl._memory_released)
                self.assertEqual(
                    mgr.offload_tags,
                    {GPU_MEMORY_TYPE_WEIGHTS, GPU_MEMORY_TYPE_KV_CACHE},
                )

                # 4) WEIGHTS-only resume leaves pull_mgr released; KV_CACHE resume restores it.
                mgr.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_WEIGHTS])
                )
                self.assertTrue(ctrl._memory_released)
                self.assertEqual(mgr.offload_tags, {GPU_MEMORY_TYPE_KV_CACHE})

                mgr.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                )
                self.assertFalse(ctrl._memory_released)
                self.assertEqual(mgr.offload_tags, set())
                mgr.memory_saver_adapter.resume.assert_any_call(
                    GPU_MEMORY_TYPE_KV_CACHE
                )
        finally:
            pull_mgr.close()


if __name__ == "__main__":
    unittest.main()
