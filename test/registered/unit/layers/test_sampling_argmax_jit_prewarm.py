import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import sampler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _inputs(is_generation=True):
    return SimpleNamespace(model_config=SimpleNamespace(is_generation=is_generation))


class TestSamplingArgmaxJitPrewarmProvider(unittest.TestCase):
    def test_builds_fp32_argmax_module(self):
        from sglang.kernels.ops.sampling.argmax_jit import _jit_argmax_module

        with mock.patch.object(sampler, "is_cuda", return_value=True):
            (builder,) = sampler.sampling_argmax_jit_prewarm_builders(_inputs())
        self.assertIs(builder.func, _jit_argmax_module)
        self.assertEqual(builder.args, (torch.float32,))
        self.assertEqual(builder.keywords, {})

    def test_skips_non_cuda_and_non_generation(self):
        with mock.patch.object(sampler, "is_cuda", return_value=False):
            self.assertEqual(
                sampler.sampling_argmax_jit_prewarm_builders(_inputs()), []
            )
        with mock.patch.object(sampler, "is_cuda", return_value=True):
            self.assertEqual(
                sampler.sampling_argmax_jit_prewarm_builders(_inputs(False)), []
            )


if __name__ == "__main__":
    unittest.main()
