"""Unit tests for ModelRunner.prewarm_sampling().

Post-capture KV sizing (compute_post_capture_kv_resize, see
model_runner_components/kv_pool_runtime.py and
test_post_capture_headroom.py) reserves model_runner.sampling_prewarm_result
.sampling_headroom_bytes for the sampler. prewarm_sampling() is where that
value comes from.

These tests mock the sampler and the CUDA allocator stats (allocated_bytes
.all.current / .peak from torch.cuda.memory_stats()) so they run on CPU: they
check prewarm_sampling()'s own orchestration (what shape it rehearses, how it
turns allocator growth into a result, how it reacts to an OOM during the
rehearsal), not sampler kernel correctness, which other tests already cover.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.model_runner import ModelRunner, SamplingPrewarmResult
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_GIB = 1 << 30


def _runner(
    *,
    post_capture_active,
    max_running_requests=8,
    vocab_size=128,
    sampler=None,
):
    runner = ModelRunner.__new__(ModelRunner)
    runner.token_to_kv_pool = SimpleNamespace(post_capture_active=post_capture_active)
    runner.max_running_requests = max_running_requests
    runner.model_config = SimpleNamespace(vocab_size=vocab_size)
    runner.device = "cpu"
    runner.sampler = sampler if sampler is not None else Mock()
    return runner


def _prewarm(runner, *, current_bytes=0, peak_growth_bytes=0):
    """Run prewarm_sampling() with the allocator growth it measures fixed to
    peak_growth_bytes, without touching a real CUDA device. current_bytes is
    the pre-existing baseline the real peak reading already includes, so a
    measurement that forgot to subtract it would report peak_growth_bytes +
    current_bytes instead."""
    stats = iter(
        [
            {"allocated_bytes.all.current": current_bytes},
            {"allocated_bytes.all.peak": current_bytes + peak_growth_bytes},
        ]
    )
    with (
        patch.object(torch.cuda, "synchronize"),
        patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
        patch.object(torch.cuda, "memory_stats", side_effect=lambda: next(stats)),
    ):
        result = runner.prewarm_sampling()
    reset.assert_called_once()
    return result


class TestPrewarmSampling(CustomTestCase):
    def test_inactive_pool_skips_the_measurement(self):
        """Without post-capture sizing the result stays zeroed and nothing on
        the server's usual (non post-capture) startup path changes."""
        runner = _runner(post_capture_active=False)
        result = runner.prewarm_sampling()
        self.assertEqual(result, SamplingPrewarmResult())
        runner.sampler.assert_not_called()

    def test_active_pool_rehearses_the_default_unseeded_untruncated_draw(self):
        """The rehearsal is at the worst served shape (max_running_requests
        rows, the real vocabulary), with the defaults that select the
        Gumbel-max path (sampling_from_probs_torch): not greedy, no
        top-k/top-p/min-p, unseeded. Shapes are kept small here on purpose;
        this checks prewarm_sampling()'s own orchestration, not how large a
        production vocabulary and batch would actually measure."""
        runner = _runner(
            post_capture_active=True, max_running_requests=8, vocab_size=128
        )
        peak = 3 * 1024  # bytes; any nonzero value distinct from the input size
        result = _prewarm(runner, peak_growth_bytes=peak)

        runner.sampler.assert_called_once()
        (
            (
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
            ),
            kwargs,
        ) = runner.sampler.call_args
        self.assertEqual(tuple(logits_output.next_token_logits.shape), (8, 128))
        self.assertEqual(logits_output.next_token_logits.dtype, torch.float32)
        self.assertFalse(return_logprob)
        self.assertEqual(len(top_logprobs_nums), 8)
        self.assertEqual(len(token_ids_logprobs), 8)
        self.assertEqual(tuple(positions.shape), (8,))
        self.assertFalse(kwargs)
        self.assertFalse(sampling_info.facts.all_greedy)
        self.assertFalse(sampling_info.facts.truncates)
        self.assertIsNone(sampling_info.sampling_seeds)

        sampling_input_bytes = 8 * 128 * 4  # the synthetic fp32 logits
        self.assertEqual(result.sampling_input_bytes, sampling_input_bytes)
        self.assertEqual(result.sampling_headroom_bytes, peak + sampling_input_bytes)
        self.assertIs(runner.sampling_prewarm_result, result)

    def test_peak_growth_subtracts_the_pre_existing_baseline(self):
        """The rehearsal's own peak reading must subtract the allocator's
        current usage at the moment it starts, not report the raw peak: a
        process that already held memory before the rehearsal ran would
        otherwise have that pre-existing usage counted again as if the
        sampler itself needed it."""
        runner = _runner(post_capture_active=True, max_running_requests=4, vocab_size=8)
        result = _prewarm(runner, current_bytes=5 * _GIB, peak_growth_bytes=512)
        sampling_input_bytes = 4 * 8 * 4
        self.assertEqual(result.sampling_headroom_bytes, 512 + sampling_input_bytes)

    def test_unmeasured_growth_still_reserves_the_synthetic_input(self):
        """Even a sampler that allocates nothing new must reserve the logits
        buffer itself: it runs outside the captured graphs, so a real decode
        step allocates it fresh every time."""
        runner = _runner(
            post_capture_active=True, max_running_requests=4, vocab_size=100
        )
        result = _prewarm(runner, peak_growth_bytes=0)
        self.assertEqual(result.sampling_headroom_bytes, 4 * 100 * 4)

    def test_batch_size_falls_back_to_the_decode_graph_when_unset(self):
        """A runner with no max_running_requests (e.g. an aggregated server
        sized by the KV pool alone) rehearses at the decode CUDA graph's
        largest captured batch instead, matching the same fallback
        compute_post_capture_kv_resize uses."""
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.runtime_context import get_context

        runner = _runner(
            post_capture_active=True, max_running_requests=None, vocab_size=1000
        )
        with get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
            )
        ):
            _prewarm(runner, peak_growth_bytes=0)
        (logits_output, *_rest), _ = runner.sampler.call_args
        self.assertEqual(logits_output.next_token_logits.shape[0], 64)

    def test_an_oom_during_the_rehearsal_disables_borrowing_and_retries(self):
        """Graph-pool borrowing can hand the rehearsal itself too little
        memory; when so, disable it and measure again rather than crash
        server startup, mirroring DFLASH's prewarm_sampling()."""
        runner = _runner(post_capture_active=True, max_running_requests=4, vocab_size=8)
        calls = []

        def sampler_side_effect(*_args, **_kwargs):
            calls.append("sampler")
            if len(calls) == 1:
                raise torch.OutOfMemoryError("simulated")

        def disable_side_effect(_reason):
            calls.append("disable")

        runner.sampler = Mock(side_effect=sampler_side_effect)
        stats = iter(
            [
                {"allocated_bytes.all.current": 0},  # attempt 1 base
                {"allocated_bytes.all.current": 0},  # attempt 2 base
                {"allocated_bytes.all.peak": 2 * _GIB},  # attempt 2 peak
            ]
        )
        with (
            patch.object(
                model_runner_module, "graph_pool_borrow_enabled", return_value=True
            ),
            patch.object(
                model_runner_module,
                "disable_graph_pool_borrow",
                side_effect=disable_side_effect,
            ) as disable,
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
            patch.object(torch.cuda, "memory_stats", side_effect=lambda: next(stats)),
        ):
            result = runner.prewarm_sampling()

        disable.assert_called_once()
        self.assertEqual(reset.call_count, 2)
        # The rehearsal itself ran twice (the failed attempt, then the retry),
        # and disabling borrowing happened between them, not after.
        self.assertEqual(calls, ["sampler", "disable", "sampler"])
        sampling_input_bytes = 4 * 8 * 4
        self.assertEqual(
            result.sampling_headroom_bytes, 2 * _GIB + sampling_input_bytes
        )

    def test_an_oom_without_borrowing_propagates(self):
        """Without graph-pool borrowing there is no idle graph storage to
        fall back to, so a rehearsal OOM must surface as a real startup
        failure, without ever disabling borrowing (there is nothing to
        disable)."""
        runner = _runner(post_capture_active=True)
        runner.sampler = Mock(side_effect=torch.OutOfMemoryError("simulated"))
        with (
            patch.object(
                model_runner_module, "graph_pool_borrow_enabled", return_value=False
            ),
            patch.object(model_runner_module, "disable_graph_pool_borrow") as disable,
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(
                torch.cuda,
                "memory_stats",
                return_value={"allocated_bytes.all.current": 0},
            ),
        ):
            with self.assertRaises(torch.OutOfMemoryError):
                runner.prewarm_sampling()
        disable.assert_not_called()
        runner.sampler.assert_called_once()


if __name__ == "__main__":
    unittest.main()
