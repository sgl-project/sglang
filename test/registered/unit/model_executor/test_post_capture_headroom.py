import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import overrides
from sglang.srt.managers.scheduler_components import post_capture_transient
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.model_runner_components import kv_pool_runtime
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

_GIB = 1 << 30
_FREE_GB = 20
_MM_GB = 1
_BACKED_GB = 2
_ACTIVATION_RESERVE_GB = 8


class TestPostCaptureHeadroom(CustomTestCase):
    """Headroom kept free by compute_post_capture_kv_resize."""

    def _budget(
        self,
        *,
        explicit_fraction=None,
        transient_gb=0,
        mamba=False,
        prefill_backend=Backend.BREAKABLE,
        eager_gap=False,
        unreplayable=(),
        disaggregation_mode="null",
        indexer_logits_gb=0,
        sampling_headroom_gb=0,
    ):
        config = MemoryPoolConfig(max_total_num_tokens=1024)
        pool = Mock(post_capture_backed_bytes=_BACKED_GB * _GIB, dtype="bfloat16")
        raw = {"mem_fraction_static": explicit_fraction}
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            device="cuda",
            gpu_id=0,
            pre_model_load_memory=32,
            mem_fraction_static=explicit_fraction or 0.99,
            server_args=SimpleNamespace(_raw_input=raw),
            post_capture_transient_bytes=int(transient_gb * _GIB),
            post_capture_unreplayable_shapes=list(unreplayable),
            max_running_requests=16 if eager_gap else None,
            model_config=SimpleNamespace(is_multimodal=False),
            sampling_prewarm_result=SimpleNamespace(
                sampling_headroom_bytes=int(sampling_headroom_gb * _GIB)
            ),
            canary_manager=None,
            kv_cache_configurator=Mock(),
            max_total_num_tokens=1_000_000,
            token_to_kv_pool_allocator=Mock(),
            req_to_token_pool=Mock(),
        )
        runner.kv_cache_configurator.config_from_budget.return_value = config
        runner.kv_cache_configurator.resolve_max_num_reqs.return_value = 16
        with (
            get_context().override_server_args(
                disaggregation_mode=disaggregation_mode,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=8),
                    prefill=PhaseConfig(backend=prefill_backend, max_bs=16384),
                ),
            ),
            patch.object(kv_pool_runtime.torch.cuda, "synchronize"),
            get_parallel().override(
                world_group=SimpleNamespace(world_size=1, cpu_group=None)
            ),
            patch.object(
                kv_pool_runtime, "get_available_gpu_memory", return_value=_FREE_GB
            ),
            patch.object(
                kv_pool_runtime,
                "mambaish_config",
                return_value=object() if mamba else None,
            ),
            patch.object(
                kv_pool_runtime, "get_device_memory_capacity", return_value=32
            ),
            patch.object(
                kv_pool_runtime,
                "pre_capture_activation_reserve_mb",
                return_value=_ACTIVATION_RESERVE_GB * 1024,
            ),
            patch.object(
                kv_pool_runtime, "mm_runtime_reservation_gb", return_value=_MM_GB
            ),
            patch.object(
                kv_pool_runtime,
                "_dsa_indexer_logits_reserve_bytes",
                return_value=int(indexer_logits_gb * _GIB),
            ),
        ):
            kv_pool_runtime.compute_post_capture_kv_resize(runner)
        args, _ = runner.kv_cache_configurator.config_from_budget.call_args
        return args[0]

    def _expected(self, headroom_gb):
        return int((_FREE_GB - headroom_gb - _MM_GB) * _GIB) + _BACKED_GB * _GIB

    def test_measured_transient_plus_fixed_margin(self):
        for transient_gb in (0, 1.5):
            with self.subTest(transient_gb=transient_gb):
                self.assertEqual(
                    self._budget(transient_gb=transient_gb),
                    self._expected(
                        transient_gb + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB
                    ),
                )

    def test_explicit_fraction_keeps_its_headroom(self):
        self.assertEqual(
            self._budget(explicit_fraction=0.875, transient_gb=1.5),
            self._expected(32 * (1 - 0.875)),
        )

    def test_hybrid_linear_breakable_prefill_uses_measured_headroom(self):
        self.assertEqual(
            self._budget(mamba=True, transient_gb=1),
            self._expected(1 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB),
        )

    def test_hybrid_linear_full_prefill_keeps_activation_reserve(self):
        self.assertEqual(
            self._budget(mamba=True, prefill_backend=Backend.FULL, transient_gb=1),
            self._expected(_ACTIVATION_RESERVE_GB),
        )

    def test_pd_decode_worker_reserves_no_prefill_tail(self):
        """A decode worker runs no prefill forward, whatever its prefill backend."""
        self.assertEqual(
            self._budget(
                mamba=True,
                prefill_backend=Backend.FULL,
                transient_gb=1,
                disaggregation_mode="decode",
            ),
            self._expected(1 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB),
        )

    def test_unreplayable_worst_shape_keeps_activation_reserve(self):
        for shape in (("prefill", 16384), ("decode", 512)):
            with self.subTest(shape=shape):
                self.assertEqual(
                    self._budget(transient_gb=1, unreplayable=(shape,)),
                    self._expected(_ACTIVATION_RESERVE_GB),
                )

    def test_dsa_indexer_logits_scratch_is_reserved(self):
        self.assertEqual(
            self._budget(transient_gb=1, indexer_logits_gb=2),
            self._expected(1 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB) - 2 * _GIB,
        )

    def test_eager_decode_gap_keeps_activation_reserve(self):
        self.assertEqual(
            self._budget(eager_gap=True, transient_gb=1),
            self._expected(_ACTIVATION_RESERVE_GB),
        )

    def test_sampling_headroom_is_reserved_on_top_of_the_margin(self):
        """prewarm_sampling() measures a real sampling_headroom_bytes; this
        adds to the fixed margin, independent of graph-pool borrowing."""
        self.assertEqual(
            self._budget(sampling_headroom_gb=2.0),
            self._expected(kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB + 2.0),
        )

    def test_unmeasured_sampling_headroom_does_not_change_existing_sizing(self):
        """sampling_headroom_bytes defaults to 0 (prewarm_sampling() never ran, or
        post-capture sizing is not in play); the margin alone must still govern."""
        self.assertEqual(
            self._budget(transient_gb=1.5, sampling_headroom_gb=0),
            self._expected(1.5 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB),
        )

    def test_sampling_headroom_adds_even_when_smaller_than_the_transient(self):
        """A measured sampling headroom smaller than the already-accumulated
        headroom must still add bytes on top of it, not be discarded by a
        max() comparison against that larger value."""
        self.assertEqual(
            self._budget(transient_gb=1.5, sampling_headroom_gb=0.5),
            self._expected(1.5 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB + 0.5),
        )

    def test_sampling_headroom_adds_on_top_of_an_explicit_fraction(self):
        """An explicit --mem-fraction-static keeps its own headroom as the base
        (test_explicit_fraction_keeps_its_headroom), but a measured sampling
        need still adds to it."""
        self.assertEqual(
            self._budget(
                explicit_fraction=0.875, transient_gb=1.5, sampling_headroom_gb=1.0
            ),
            self._expected(32 * (1 - 0.875) + 1.0),
        )


class TestExpandableSegmentsHint(CustomTestCase):
    def test_detects_expandable_segments_in_either_variable(self):
        for env, expected in (
            ({}, False),
            ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}, False),
            ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, True),
            (
                {
                    "PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.8,expandable_segments:True"
                },
                True,
            ),
        ):
            with self.subTest(env=env):
                with patch.dict(os.environ, env, clear=True):
                    self.assertIs(
                        kv_pool_runtime.allocator_expandable_segments(), expected
                    )

    def test_hint_is_logged_only_without_expandable_segments(self):
        headroom = TestPostCaptureHeadroom("test_measured_transient_plus_fixed_margin")
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with (
                    patch.object(
                        kv_pool_runtime,
                        "allocator_expandable_segments",
                        return_value=enabled,
                    ),
                    self.assertLogs(kv_pool_runtime.logger, "INFO") as logs,
                ):
                    headroom._budget(transient_gb=1)
                hinted = any(
                    "expandable_segments is off" in line for line in logs.output
                )
                self.assertIs(hinted, not enabled)


class TestPostCaptureDecisionRecord(CustomTestCase):
    def test_recorded_decision_must_match_runtime(self):
        server_args = SimpleNamespace()
        for recorded in (True, False):
            overrides.record_post_capture_kv_sizing_plan(server_args, recorded)
            with self.subTest(recorded=recorded):
                with patch.object(
                    overrides, "post_capture_kv_sizing_planned", return_value=recorded
                ):
                    self.assertEqual(
                        overrides.post_capture_kv_sizing_plan(server_args), recorded
                    )
                with patch.object(
                    overrides,
                    "post_capture_kv_sizing_planned",
                    return_value=not recorded,
                ):
                    with self.assertRaises(RuntimeError):
                        overrides.post_capture_kv_sizing_plan(server_args)


class TestDecodeGraphRunningCap(CustomTestCase):
    def _cap(self, *, active=True, mode="null", backend=Backend.FULL, max_bs=512):
        configurator = SimpleNamespace(post_capture_kv_active=active)
        with get_context().override_server_args(
            disaggregation_mode=mode,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=backend, max_bs=max_bs)
            ),
        ):
            return KVCacheConfigurator._post_capture_decode_graph_max_bs(configurator)

    def test_cap_is_the_decode_graph_max_bs(self):
        self.assertEqual(self._cap(), 512)
        self.assertEqual(self._cap(mode="decode", max_bs=128), 128)

    def test_no_cap_without_a_decode_graph_to_cover(self):
        self.assertIsNone(self._cap(active=False))
        self.assertIsNone(self._cap(mode="prefill"))
        self.assertIsNone(self._cap(backend=Backend.DISABLED))


class TestPostCaptureTransient(CustomTestCase):
    """The transient is the largest growth of the prefill replay and of the decode
    replay, or of one speculative step when there is a draft."""

    def _measure(self, *, draft, disaggregation_mode="null"):
        replays = []
        runner = SimpleNamespace(
            replay_post_capture_shape=replays.append, post_capture_transient_bytes=0
        )
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            draft_worker=object() if draft else None,
        )
        growth = {"prefill": 3 * _GIB, "decode": 1 * _GIB}
        with (
            get_context().override_server_args(disaggregation_mode=disaggregation_mode),
            patch.object(
                post_capture_transient,
                "_peak_growth",
                lambda step: step() or growth[replays[-1]],
            ),
            patch.object(
                post_capture_transient, "_speculative_step", return_value=5 * _GIB
            ),
        ):
            post_capture_transient.measure_post_capture_transient(scheduler)
        return replays, runner.post_capture_transient_bytes

    def test_decode_replay_without_a_draft(self):
        self.assertEqual(self._measure(draft=False), (["prefill", "decode"], 3 * _GIB))

    def test_speculative_step_replaces_the_decode_replay(self):
        self.assertEqual(self._measure(draft=True), (["prefill"], 5 * _GIB))

    def test_pd_prefill_worker_runs_no_speculative_step(self):
        self.assertEqual(
            self._measure(draft=True, disaggregation_mode="prefill"),
            (["prefill", "decode"], 3 * _GIB),
        )


class TestSpeculativeStepBacking(CustomTestCase):
    """Before finalization only the backed prefix of a post-capture pool is valid
    memory, so every slot the synthetic batch writes must be backed in tokens; the
    backing granularity (2 MiB VMM chunks) gives slack only when a token is small."""

    _PAGE = 64
    _REQS = 48

    def _batch(self):
        # After the extend each request holds one page; allocation starts at page 1.
        rows = torch.zeros((self._REQS, 4 * self._PAGE), dtype=torch.int64)
        for i in range(self._REQS):
            rows[i, : self._PAGE] = (i + 1) * self._PAGE + torch.arange(self._PAGE)
        return SimpleNamespace(
            reqs=[object()] * self._REQS,
            req_to_token_pool=SimpleNamespace(req_to_token=rows),
            req_pool_indices=torch.arange(self._REQS),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=self._PAGE),
        )

    def _backed(self, *, decode_step, ahead):
        target = Mock(post_capture_active=True)
        draft = Mock(post_capture_active=True)
        eager = Mock(post_capture_active=False)
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(token_to_kv_pool=target)
            ),
            draft_worker=SimpleNamespace(
                _draft_model_runners=lambda: [
                    SimpleNamespace(token_to_kv_pool=draft),
                    SimpleNamespace(token_to_kv_pool=eager),
                ]
            ),
        )
        with (
            patch.object(
                post_capture_transient, "get_max_decode_ahead", return_value=ahead
            ),
            patch.object(
                post_capture_transient, "get_spec_decode_headroom", return_value=0
            ),
        ):
            post_capture_transient._back_used_slots(
                scheduler, self._batch(), decode_step=decode_step
            )
        eager.ensure_backed_tokens.assert_not_called()
        (target_tokens,), _ = target.ensure_backed_tokens.call_args
        (draft_tokens,), _ = draft.ensure_backed_tokens.call_args
        self.assertEqual(target_tokens, draft_tokens)
        return target_tokens

    def test_decode_step_allocations_are_backed(self):
        for ahead in (1, 2 * 8 + self._PAGE - 1, 3 * self._PAGE):
            with self.subTest(ahead=ahead):
                pages_per_req = -(-ahead // self._PAGE)
                # The step takes the lowest free pages, right after pages 1..N.
                last_page = self._REQS + self._REQS * pages_per_req
                self.assertGreaterEqual(
                    self._backed(decode_step=True, ahead=ahead),
                    (last_page + 1) * self._PAGE,
                )

    def test_extend_backs_the_used_slots(self):
        self.assertGreaterEqual(
            self._backed(decode_step=False, ahead=0), (self._REQS + 1) * self._PAGE
        )

    def test_composite_pools_back_every_sub_pool(self):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        swa = SWAKVPool.__new__(SWAKVPool)
        swa.full_kv_pool, swa.swa_kv_pool = Mock(), Mock()
        swa.ensure_backed_tokens(4096)
        swa.full_kv_pool.ensure_backed_tokens.assert_called_once_with(4096)
        swa.swa_kv_pool.ensure_backed_tokens.assert_called_once_with(4096)

        hybrid = HybridLinearKVPool.__new__(HybridLinearKVPool)
        hybrid.full_kv_pool = Mock()
        hybrid.ensure_backed_tokens(4096)
        hybrid.full_kv_pool.ensure_backed_tokens.assert_called_once_with(4096)


if __name__ == "__main__":
    unittest.main()
