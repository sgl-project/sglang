"""Profile synthetic chunks safely and handle stalls during latency fitting."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components import dynamic_chunk_sizer as module
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class TestChunkSizePredictor(CustomTestCase):
    def _fit(self, latencies):
        predictor = module.ChunkSizePredictor()
        predictor.fit(list(range(len(latencies), 0, -1)), latencies)
        predictor.set_target_latency(64)
        return predictor

    def test_slow_short_samples_after_warmup(self):
        # A new shape can hit a one-off pause well after the first forward.
        times = [0.01 * n**2 + n + 2 for n in range(128, 0, -1)]
        clean = self._fit(times)
        for n in (2, 4, 8, 16):
            times[-n] += 5000
        recovered = self._fit(times)
        self.assertAlmostEqual(recovered.target_latency, clean.target_latency)
        self.assertAlmostEqual(recovered.linear_coeff_b, 1.0)
        self.assertAlmostEqual(recovered.quadratic_coeff_a, 0.01)

    def test_slow_middle_sample_would_disable_chunking(self):
        times = [0.01 * n**2 + n + 2 for n in range(128, 0, -1)]
        times[-64] += 5000
        self.assertAlmostEqual(self._fit(times).target_latency, 104.96)

    def test_preserve_valid_fit_and_warmup_skip(self):
        times = [1e6] + [0.01 * n**2 + n + 2 for n in range(127, 0, -1)]
        with patch.object(
            module.np.linalg, "lstsq", wraps=module.np.linalg.lstsq
        ) as fit:
            predictor = self._fit(times)
        self.assertEqual(fit.call_count, 1)
        self.assertAlmostEqual(predictor.target_latency, 104.96)

    def test_insufficient_inliers_keep_original_fallback(self):
        # Eight samples after warmup. A second fit would only have seven.
        predictor = self._fit([1e5, 8, 7, 6, 5, 4, 3, 2, 1000])
        self.assertEqual(predictor.linear_coeff_b, 0)
        self.assertGreater(predictor.quadratic_coeff_a, 0)

    def test_preserve_slow_longest_inputs(self):
        # A slower backend for all long inputs is not a transient short spike.
        times = [n + 5000 if n >= 120 else n for n in range(128, 0, -1)]
        times[-1] += 5000  # A separate short stall must not hide the regime.
        with patch.object(
            module.np.linalg, "lstsq", wraps=module.np.linalg.lstsq
        ) as fit:
            predictor = self._fit(times)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(predictor.linear_coeff_b, 0)

    def test_invalid_retry_keeps_original_fallback(self):
        times = [300 * n - n**2 for n in range(128, 0, -1)]
        times[-1] += 1e6
        predictor = self._fit(times)
        self.assertEqual(predictor.linear_coeff_b, 0)
        self.assertGreater(predictor.quadratic_coeff_a, 0)

    def test_failed_refit_keeps_original_fallback(self):
        times = [n for n in range(128, 0, -1)]
        times[-1] += 5000
        solve = module.np.linalg.lstsq

        def fail_retry(X, T, rcond):
            if len(T) < 127:
                raise module.np.linalg.LinAlgError("refit failed")
            return solve(X, T, rcond=rcond)

        with patch.object(module.np.linalg, "lstsq", side_effect=fail_retry) as fit:
            predictor = self._fit(times)
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(predictor.linear_coeff_b, 0)

    def test_concave_profile_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "not positive"):
            self._fit([200 * n - n**2 for n in range(64, 0, -1)])


class TestDynamicChunkSizerProfiling(CustomTestCase):
    def _profile(
        self,
        *,
        context,
        mapping,
        prefill,
        base,
        kv_capacity=65536,
        swa_capacity=None,
        fail_forward=False,
        fail_prepare=None,
    ):
        prepared = []
        live = set()
        reqs = []
        locks = []

        def lock(_node):
            locks.append(object())
            return locks[-1]

        tree_cache = Mock(lock=Mock(side_effect=lock))
        available_capacity = (
            kv_capacity if swa_capacity is None else min(kv_capacity, swa_capacity)
        )
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                context_len=context, hidden_size=2, dtype=torch.float32
            ),
            get_pp_proxy_topk_size=lambda: None,
            get_pp_proxy_residual_num_blocks=lambda: None,
        )

        def make_req(**kwargs):
            req = SimpleNamespace(
                rid=kwargs["rid"],
                full_untruncated_fill_ids=kwargs["origin_input_ids"],
                init_next_round_input=Mock(),
                last_node=None,
                kv=ReqKvInfo(),
            )
            reqs.append(req)
            return req

        def make_batch(reqs, *_args, **_kwargs):
            req = reqs[0]

            def prepare():
                if req.extend_end > available_capacity:
                    raise RuntimeError("Synthetic prefill exceeds available KV rows")
                if fail_prepare == "before allocation":
                    raise RuntimeError("synthetic prepare failed before allocation")
                prepared.append(req.extend_end)
                live.add(req.rid)
                req.kv.req_pool_idx = len(prepared)
                req.kv.set_row_len(req.extend_end)
                if fail_prepare == "after allocation":
                    raise RuntimeError("synthetic prepare failed after allocation")

            return SimpleNamespace(
                prepare_for_extend=prepare,
                input_ids=torch.zeros(1, dtype=torch.int64),
                forward_mode=SimpleNamespace(is_extend=lambda: True),
            )

        def release(req, cache, *, checkpoint):
            self.assertFalse(checkpoint)
            live.remove(req.rid)
            req.kv.req_pool_idx = None
            req.kv.mark_kv_released()
            cache.unlock(req.lock)
            req.lock = None

        runner.forward = Mock(
            side_effect=RuntimeError("synthetic forward failed")
            if fail_forward
            else None
        )
        with (
            published_topology(pp_size=2),
            patch.object(module, "Req", side_effect=make_req),
            patch.object(module.ScheduleBatch, "init_new", side_effect=make_batch),
            patch.object(
                module.ForwardBatch, "init_new", return_value=SimpleNamespace()
            ),
            patch.object(module, "release_kv_cache", side_effect=release),
            patch.object(module, "is_dp_attention_enabled", return_value=False),
            patch.object(module, "set_is_extend_in_batch"),
            patch.object(module, "get_device_module", return_value=Mock()),
            patch.object(module, "tqdm", side_effect=lambda items, **_kwargs: items),
        ):
            sizer = module.DynamicChunkSizer(
                model_runner=runner,
                model_config=runner.model_config,
                tree_cache=tree_cache,
                req_to_token_pool=SimpleNamespace(row_width=mapping),
                token_to_kv_pool_allocator=Mock(
                    owner_available_size=Mock(return_value=kv_capacity),
                    available_size=Mock(return_value=available_capacity),
                ),
                spec_algorithm=Mock(),
                chunked_prefill_size=base,
                max_prefill_tokens=prefill,
                page_size=1,
                device="cpu",
            )
            if fail_prepare is not None:
                with self.assertRaisesRegex(
                    RuntimeError, f"synthetic prepare failed {fail_prepare}"
                ):
                    sizer._profile_prefill_latency()
            elif fail_forward:
                with self.assertRaisesRegex(RuntimeError, "synthetic forward failed"):
                    sizer._profile_prefill_latency()
                self.assertEqual(len(prepared), 1)
            else:
                lengths, latencies = sizer._profile_prefill_latency()
                self.assertEqual(lengths, prepared)
                self.assertEqual(len(latencies), len(lengths))
                self.assertGreater(len(set(lengths)), 8)
                self.assertGreater(min(lengths), 0)
                self.assertLessEqual(max(lengths), min(context, mapping))
            self.assertEqual(
                live, set(), "profiling left a prepared request holding KV"
            )
            self.assertEqual(
                [req.rid for req in reqs if req.lock is not None],
                [],
                "profiling left a request holding its tree lock",
            )
            self.assertEqual(
                [c.args[0] for c in tree_cache.unlock.call_args_list],
                locks,
                "profiling did not return every tree lock it took",
            )
            return prepared

    def test_samples_fit_request_capacity_and_preserve_probe_range(self):
        for context, mapping, prefill, base, expected_max in (
            (8192, 8196, 16384, 16384, 8192),
            (8192, 4096, 16384, 16384, 4096),
            (8192, 8196, 2048, 16384, 8192),
            (8192, 8196, 16384, 512, 640),
            (32768, 32772, 16384, 16384, 20480),
        ):
            with self.subTest(
                context=context, mapping=mapping, prefill=prefill, base=base
            ):
                lengths = self._profile(
                    context=context, mapping=mapping, prefill=prefill, base=base
                )
                self.assertEqual(max(lengths), expected_max)

    def test_samples_fit_kv_pool_when_smaller_than_request_mapping(self):
        lengths = self._profile(
            context=8192, mapping=8196, prefill=8192, base=4096, kv_capacity=3072
        )
        self.assertEqual(max(lengths), 3072)

    def test_samples_fit_swa_pool_when_smaller_than_full_attention_pool(self):
        lengths = self._profile(
            context=8192,
            mapping=8196,
            prefill=8192,
            base=4096,
            kv_capacity=8192,
            swa_capacity=4096,
        )
        self.assertEqual(max(lengths), 4096)

    def test_forward_failure_releases_prepared_request(self):
        self._profile(
            context=8192, mapping=8196, prefill=16384, base=512, fail_forward=True
        )

    def test_prepare_failure_returns_what_the_probe_took(self):
        """A probe that fails while preparing its batch returns its KV row and tree
        lock, and its own error is the one that surfaces."""
        for fail_prepare in ("before allocation", "after allocation"):
            with self.subTest(fail_prepare=fail_prepare):
                self._profile(
                    context=8192,
                    mapping=8196,
                    prefill=16384,
                    base=512,
                    fail_prepare=fail_prepare,
                )


class TestDynamicChunkSizerUnrecordedRow(CustomTestCase):
    """A probe whose KV allocation fails after binding its request row, before the
    row's length is recorded, gives the row back and surfaces its own error. The real
    ReqKvInfo, request table and release_kv_cache see that state."""

    def test_row_bound_before_a_failed_token_take_goes_back(self):
        pool = ReqToTokenPool(
            size=2, row_width=1024, device="cpu", enable_memory_saver=False
        )
        allocator = SimpleNamespace(
            storage=None, state=None, available_size=lambda: 4096
        )
        tree_cache = Mock()
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                context_len=1024, hidden_size=2, dtype=torch.float32
            ),
            get_pp_proxy_topk_size=lambda: None,
            get_pp_proxy_residual_num_blocks=lambda: None,
        )
        reqs = []

        def make_req(**kwargs):
            req = SimpleNamespace(
                rid=kwargs["rid"],
                full_untruncated_fill_ids=kwargs["origin_input_ids"],
                init_next_round_input=Mock(),
                last_node=None,
                kv=ReqKvInfo(),
            )
            reqs.append(req)
            return req

        def make_batch(batch_reqs, *_args, **_kwargs):
            def prepare():
                # alloc_for_extend binds the rows, then its token take fails.
                kv_storage_of(pool, allocator).acquire(batch_reqs)
                raise RuntimeError("Prefill out of memory")

            return SimpleNamespace(prepare_for_extend=prepare)

        with (
            published_topology(pp_size=2),
            patch.object(module, "Req", side_effect=make_req),
            patch.object(module.ScheduleBatch, "init_new", side_effect=make_batch),
            patch.object(module, "is_dp_attention_enabled", return_value=False),
            patch.object(module, "get_device_module", return_value=Mock()),
            patch.object(module, "tqdm", side_effect=lambda items, **_kwargs: items),
        ):
            sizer = module.DynamicChunkSizer(
                model_runner=runner,
                model_config=runner.model_config,
                tree_cache=tree_cache,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                spec_algorithm=Mock(),
                chunked_prefill_size=512,
                max_prefill_tokens=1024,
                page_size=1,
                device="cpu",
            )
            with self.assertRaisesRegex(RuntimeError, "Prefill out of memory"):
                sizer._profile_prefill_latency()

        (req,) = reqs
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(pool.available_size(), 2)
        tree_cache.on_release.assert_called_once_with(req, checkpointed=False)
        tree_cache.unlock.assert_called_once_with(tree_cache.lock.return_value)
        self.assertIsNone(req.lock)


class TestDynamicChunkSizerCacheRelease(CustomTestCase):
    """PP0 hands the probes' cached memory back before serving, whether or not they fit.

    Left cached, it starves allocations made outside the framework allocator (oneCCL,
    Level Zero) and the first request hangs or fails; after a failed probe the release
    frees nothing while the handler's traceback still holds the probe's activations.
    """

    def _profile_and_fit(self, *, probe_fails):
        probe_refs = []
        probe_freed_at_release = []

        def probe():
            activations = torch.empty(8)
            probe_refs.append(weakref.ref(activations))
            if probe_fails:
                raise torch.OutOfMemoryError("probe ran out of memory")
            lengths = list(range(4096, 1024, -256))
            return lengths, [1e-6 * n * n + 1e-2 * n + 5 for n in lengths]

        def empty_cache():
            probe_freed_at_release.append(probe_refs[0]() is None)

        with (
            published_topology(pp_size=2),
            get_parallel().override(
                pp_group=SimpleNamespace(is_first_rank=True),
                world_group=SimpleNamespace(rank=0, cpu_group=None),
            ),
            patch.object(
                module, "broadcast_pyobj", side_effect=lambda data, *_a, **_k: data
            ),
            patch.object(
                module.current_platform, "empty_cache", side_effect=empty_cache
            ),
        ):
            sizer = module.DynamicChunkSizer(
                model_runner=Mock(),
                model_config=Mock(),
                tree_cache=Mock(),
                req_to_token_pool=Mock(),
                token_to_kv_pool_allocator=Mock(),
                spec_algorithm=Mock(),
                chunked_prefill_size=2048,
                max_prefill_tokens=16384,
                page_size=1,
                device="cpu",
            )
            with patch.object(sizer, "_profile_prefill_latency", side_effect=probe):
                ready = sizer.profile_and_fit()
        return ready, probe_freed_at_release

    def test_probe_memory_is_released_after_profiling(self):
        for probe_fails in (False, True):
            with self.subTest(probe_fails=probe_fails):
                ready, freed = self._profile_and_fit(probe_fails=probe_fails)
                self.assertEqual(ready, not probe_fails)
                self.assertEqual(freed, [True])


class TestChunkSizePredictorSmoothing(CustomTestCase):
    """The smoothing factor and floor semantics the PP long-context guide promises."""

    BASE = 12288
    PAGE = 128
    # Coefficients fitted on Llama-3.1-8B PP4 on Intel Arc Pro B60 (ms, tokens).
    COEFFS = (1.18e-06, 3.85e-02, 22.5)
    HISTORY = (12288, 32768, 65536, 98304, 131072, 262144, 524288)

    def _predictor(self, base):
        a, b, c = self.COEFFS
        # Same probe shape as the profiler: 128 descending lengths up to 1.25x base.
        top = int(base * 1.25)
        lengths = [top - i * (top // 128) for i in range(128)]
        predictor = module.ChunkSizePredictor()
        predictor.fit(lengths, [a * n * n + b * n + c for n in lengths])
        predictor.set_target_latency(base)
        predictor.is_ready = True
        return predictor

    def _schedule(self, smooth_factor, base=BASE, page=PAGE):
        predictor = self._predictor(base)
        with module.envs.SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR.override(smooth_factor):
            return [
                predictor.predict_next_chunk_size(
                    history_len=history,
                    base_chunk_size=base,
                    page_size=page,
                    context_len=1 << 20,
                    max_chunk_size=16384,
                )
                for history in self.HISTORY
            ]

    def test_zero_smoothing_keeps_the_fixed_chunk_size(self):
        self.assertEqual(self._schedule(0.0), [self.BASE] * len(self.HISTORY))

    def test_chunks_shrink_with_history_down_to_a_quarter_of_the_base(self):
        for smooth_factor in (0.65, 0.75, 1.0):
            with self.subTest(smooth_factor=smooth_factor):
                sizes = self._schedule(smooth_factor)
                self.assertEqual(sizes, sorted(sizes, reverse=True))
                self.assertLess(sizes[-1], self.BASE)
                for size in sizes:
                    self.assertEqual(size % self.PAGE, 0)
                    self.assertGreaterEqual(size, self.BASE // 4)
        # Strict smoothing reaches the floor well inside a 512K prefix.
        self.assertEqual(self._schedule(1.0)[-1], self.BASE // 4)

    def test_larger_smoothing_factor_shrinks_chunks_faster(self):
        gentle, default, strict = (self._schedule(s) for s in (0.65, 0.75, 1.0))
        for g, d, s in zip(gentle, default, strict):
            self.assertGreaterEqual(g, d)
            self.assertGreaterEqual(d, s)
        self.assertGreater(sum(gentle), sum(default))
        self.assertGreater(sum(default), sum(strict))

    def test_unaligned_bases_round_down_to_the_alignment(self):
        """Chunks are multiples of max(page_size, 64), so a base or quarter floor that
        is not one rounds down to the multiple below it."""
        # The 320-token quarter floor of a 1280 base on 128-token pages becomes 256.
        self.assertEqual(self._schedule(1.0, base=1280, page=128)[-1], 256)
        # Factor 0 keeps a 1000 base on 1-token pages (64-token alignment) at 960.
        self.assertEqual(
            self._schedule(0.0, base=1000, page=1), [960] * len(self.HISTORY)
        )


if __name__ == "__main__":
    unittest.main()
