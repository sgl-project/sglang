"""Profile synthetic chunks safely and handle stalls during latency fitting."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.scheduler_components import dynamic_chunk_sizer as module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
    ):
        prepared = []
        live = set()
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
            return SimpleNamespace(
                rid=kwargs["rid"],
                full_untruncated_fill_ids=kwargs["origin_input_ids"],
                init_next_round_input=Mock(),
                last_node=None,
                kv=SimpleNamespace(holds_kv=False),
            )

        def make_batch(reqs, *_args, **_kwargs):
            req = reqs[0]

            def prepare():
                if req.extend_end > available_capacity:
                    raise RuntimeError("Synthetic prefill exceeds available KV rows")
                prepared.append(req.extend_end)
                live.add(req.rid)
                req.kv.holds_kv = True

            return SimpleNamespace(
                prepare_for_extend=prepare,
                input_ids=torch.zeros(1, dtype=torch.int64),
                forward_mode=SimpleNamespace(is_extend=lambda: True),
            )

        def release(req, _cache, *, checkpoint):
            self.assertFalse(checkpoint)
            live.remove(req.rid)
            req.kv.holds_kv = False

        runner.forward = Mock(
            side_effect=RuntimeError("synthetic forward failed")
            if fail_forward
            else None
        )
        with (
            patch.object(
                module, "get_parallel", return_value=SimpleNamespace(pp_rank=0)
            ),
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
                tree_cache=Mock(),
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
            if fail_forward:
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


if __name__ == "__main__":
    unittest.main()
