import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.jit import warmup
from sglang.kernels.ops.sampling import argmax_jit
from sglang.srt.layers import sampler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _runner(is_generation=True, vocab_size=128, device="cuda"):
    return SimpleNamespace(
        device=device,
        model_config=SimpleNamespace(
            is_generation=is_generation, vocab_size=vocab_size
        ),
    )


class TestSamplingArgmaxJitPrewarm(unittest.TestCase):
    def setUp(self):
        self.kernel = SimpleNamespace(sampling_backend="flashinfer")
        for patch in (
            mock.patch.object(
                sampler, "get_exec", return_value=SimpleNamespace(kernel=self.kernel)
            ),
            mock.patch.object(
                argmax_jit,
                "current_arch",
                return_value=SimpleNamespace(cuda=SimpleNamespace(max_vec_bytes=32)),
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_submits_cached_fp32_argmax_builder(self):
        with (
            mock.patch.object(sampler, "is_cuda", return_value=True),
            mock.patch.object(warmup, "submit") as submit,
        ):
            sampler.prewarm_sampling_argmax(_runner())
            sampler.prewarm_sampling_argmax(_runner())
        self.assertEqual(submit.call_count, 2)
        first = submit.call_args_list[0].args[0]
        second = submit.call_args_list[1].args[0]
        self.assertIs(first, second)
        self.assertIs(first.func, argmax_jit._jit_argmax_module)
        self.assertEqual(first.args, (torch.float32,))
        self.assertEqual(first.keywords, {})

    def test_skips_non_cuda_and_non_generation(self):
        with (
            mock.patch.object(sampler, "is_cuda", return_value=False),
            mock.patch.object(warmup, "submit") as submit,
        ):
            sampler.prewarm_sampling_argmax(_runner())
            submit.assert_not_called()
        with (
            mock.patch.object(sampler, "is_cuda", return_value=True),
            mock.patch.object(warmup, "submit") as submit,
        ):
            sampler.prewarm_sampling_argmax(_runner(device="cpu"))
            sampler.prewarm_sampling_argmax(_runner(is_generation=False))
            submit.assert_not_called()

    def test_skips_unaligned_vocab_and_custom_sampler(self):
        with (
            mock.patch.object(sampler, "is_cuda", return_value=True),
            mock.patch.object(warmup, "submit") as submit,
        ):
            sampler.prewarm_sampling_argmax(_runner(vocab_size=132))
            submit.assert_not_called()
            with mock.patch.dict(
                sampler._CUSTOM_SAMPLER_FACTORIES, {"flashinfer": mock.Mock()}
            ):
                sampler.prewarm_sampling_argmax(_runner())
                submit.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
