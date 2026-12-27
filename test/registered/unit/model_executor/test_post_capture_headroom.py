import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components import post_capture_transient
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.model_runner_components import kv_pool_runtime
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkInfoDumper,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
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
        transient_gb=0,
        mamba=False,
        prefill_backend=Backend.BREAKABLE,
        eager_gap=False,
        running_requests=None,
        captured_decode_max_bs=None,
        unreplayable=(),
        disaggregation_mode="null",
        indexer_logits_gb=0,
    ):
        config = MemoryPoolConfig(max_total_num_tokens=1024)
        pool = Mock(post_capture_backed_bytes=_BACKED_GB * _GIB, dtype="bfloat16")
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            device="cuda",
            gpu_id=0,
            pre_model_load_memory=32,
            mem_fraction_static=0.99,
            post_capture_transient_bytes=int(transient_gb * _GIB),
            post_capture_unreplayable_shapes=list(unreplayable),
            post_capture_decode_max_bs=captured_decode_max_bs,
            max_running_requests=16 if eager_gap else running_requests,
            model_config=SimpleNamespace(is_multimodal=False),
            sampling_prewarm_result=SimpleNamespace(sampling_headroom_bytes=0),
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
                kv_pool_runtime, "graph_pool_borrow_enabled", return_value=True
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

    def test_eager_decode_gap_reads_the_captured_max_bs(self):
        # Configured max_bs 8 covers 8 running requests, but capture kept only
        # batch sizes up to 4 (attention alignment), so 5..8 run eagerly.
        self.assertEqual(
            self._budget(running_requests=8, captured_decode_max_bs=4, transient_gb=1),
            self._expected(_ACTIVATION_RESERVE_GB),
        )
        self.assertEqual(
            self._budget(running_requests=8, captured_decode_max_bs=8, transient_gb=1),
            self._expected(1 + kv_pool_runtime.POST_CAPTURE_FIXED_MARGIN_GB),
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

    def _measure(
        self,
        *,
        draft,
        disaggregation_mode="null",
        attn_dp_size=1,
        has_prefill_graph=False,
        all_ranks_max=None,
    ):
        replays = []

        def _replay(phase, *, replay_graph=True):
            replays.append((phase, replay_graph))

        prefill_runner = (
            Mock(spec=post_capture_transient.PrefillCudaGraphRunner)
            if has_prefill_graph
            else None
        )
        runner = SimpleNamespace(
            replay_post_capture_shape=_replay,
            prefill_cuda_graph_runner=prefill_runner,
            decode_cuda_graph_runner=None,
            post_capture_transient_bytes=0,
            post_capture_decode_max_bs=None,
        )
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            draft_worker=object() if draft else None,
        )
        growth = {
            ("prefill", True): 3 * _GIB,
            ("prefill", False): 4 * _GIB,
            ("decode", True): 1 * _GIB,
        }
        all_ranks_fn = (
            (lambda values, *, op: [all_ranks_max])
            if all_ranks_max is not None
            else (lambda values, *, op: list(values))
        )
        with (
            get_context().override_server_args(disaggregation_mode=disaggregation_mode),
            get_parallel().override(
                tp_size=attn_dp_size,
                attn_dp_size=attn_dp_size,
                moe_tp_size=attn_dp_size,
            ),
            patch.object(
                post_capture_transient,
                "_peak_growth",
                lambda step: step() or growth[replays[-1]],
            ),
            patch.object(
                post_capture_transient, "_speculative_step", return_value=5 * _GIB
            ),
            patch.object(post_capture_transient, "_all_ranks", all_ranks_fn),
        ):
            post_capture_transient.measure_post_capture_transient(scheduler)
        return replays, runner.post_capture_transient_bytes

    def test_decode_replay_without_a_draft(self):
        self.assertEqual(
            self._measure(draft=False),
            ([("prefill", True), ("decode", True)], 3 * _GIB),
        )

    def test_speculative_step_replaces_the_decode_replay(self):
        self.assertEqual(self._measure(draft=True), ([("prefill", True)], 5 * _GIB))

    def test_pd_prefill_worker_runs_no_speculative_step(self):
        self.assertEqual(
            self._measure(draft=True, disaggregation_mode="prefill"),
            ([("prefill", True), ("decode", True)], 3 * _GIB),
        )

    def test_dp_attention_also_measures_eager_prefill_and_reduces_max(self):
        self.assertEqual(
            self._measure(draft=False, attn_dp_size=2, has_prefill_graph=True),
            ([("prefill", True), ("prefill", False), ("decode", True)], 4 * _GIB),
        )
        self.assertEqual(
            self._measure(
                draft=False,
                attn_dp_size=2,
                has_prefill_graph=True,
                all_ranks_max=6 * _GIB,
            ),
            ([("prefill", True), ("prefill", False), ("decode", True)], 6 * _GIB),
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
                draft_kv_runners=lambda: [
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


class TestSpeculativeStepRecording(CustomTestCase):
    """Measuring the speculative step works while per-step recording is on, and what
    it records can't be taken for a served step, which are counted from 1."""

    def test_dflash_step_recorder_survives_the_measured_step(self):
        dumper = DsparkInfoDumper(
            components={"core"},
            gamma=3,
            verify_num_draft_tokens=4,
            attn_tp_rank=0,
            device=torch.device("cpu"),
            mode_value="static",
        )
        recorder = SimpleNamespace(_verify_planner=None, _info_dumper=dumper)

        def init_new(*, reqs, **_):
            batch = ScheduleBatch(reqs=reqs, sampling_info=Mock())
            batch.prepare_for_extend = batch.prepare_for_decode = lambda: None
            batch.num_prefill_rows = lambda: 0
            return batch

        def forward(batch):
            bs = len(batch.reqs)
            DFlashWorkerV2._observe_decode_step(
                recorder,
                batch=batch,
                layout=None,
                confidence=None,
                verify_token_budget=None,
                prefix_lens=torch.full((bs,), 4),
                draft_tokens=torch.zeros((bs, 4), dtype=torch.long),
                num_correct_drafts=torch.zeros(bs, dtype=torch.long),
                cap_trim_lens=None,
                bonus_tokens=torch.zeros(bs, dtype=torch.long),
                accept_lens=torch.ones(bs, dtype=torch.long),
            )
            return SimpleNamespace(next_draft_input=None, new_seq_lens=None)

        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=Mock(
                    decode_cuda_graph_runner=Mock(spec=DecodeCudaGraphRunner, max_bs=2)
                )
            ),
            draft_worker=Mock(forward_batch_generation=forward),
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
        )
        module = post_capture_transient
        with (
            patch.object(module.ScheduleBatch, "init_new", side_effect=init_new),
            patch.object(
                module,
                "get_schedule",
                return_value=SimpleNamespace(page_size=4, chunked_prefill_size=None),
            ),
            patch.object(module, "require_mlp_sync", return_value=False),
            patch.object(module, "_backed_slots_ctx", return_value=nullcontext()),
            patch.object(module, "_peak_growth", side_effect=lambda step: step() and 0),
        ):
            module._speculative_step(scheduler)

        records = dumper.dump()["records"]
        self.assertEqual({(r["forward_ct"], r["bs"]) for r in records}, {(0, 2)})


if __name__ == "__main__":
    unittest.main()
