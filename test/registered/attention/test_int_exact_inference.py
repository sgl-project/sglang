"""quantization=int_exact with the int_exact attention backend: a request's tokens and
logprobs do not depend on its batch, chunked prefill, prefix-cache hits or whether a
position is computed in prefill or decode; accuracy stays that of the bf16 model."""

import unittest

from sglang.srt.environ import envs
from sglang.test import test_deterministic as deterministic_bench
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.test_deterministic import BenchArgs
from sglang.test.test_deterministic_utils import TestDeterministicBase

register_amd_ci(est_time=600, stage="extra-a", runner_config="1-gpu-small-amd")


class TestIntExactInference(TestDeterministicBase, GSM8KMixin):
    gsm8k_backend = "sgl_eval"
    gsm8k_num_examples = 200
    # Measured on MI350X, 200 examples: int_exact 0.960, the default path 0.970.
    gsm8k_score_threshold = 0.93

    @classmethod
    def get_server_args(cls):
        return [
            "--trust-remote-code",
            "--cuda-graph-max-bs-decode",
            "32",
            "--quantization",
            "int_exact",
            "--attention-backend",
            "int_exact",
            # Small chunks: the prefix test then also covers chunked prefill.
            "--chunked-prefill-size",
            "128",
            # The exact log-softmax of input logprobs needs a few MB of float64 temporaries.
            "--mem-fraction-static",
            "0.85",
        ]

    @classmethod
    def setUpClass(cls):
        # AITER's fused paths (and its shuffled KV layout) bypass the exact ops.
        with envs.SGLANG_USE_AITER.override(False):
            super().setUpClass()

    def _run(self, mode, **overrides):
        args = BenchArgs()
        args.host, args.port = self._extract_host_and_port(self.base_url)
        args.test_mode = mode
        for name, value in overrides.items():
            setattr(args, name, value)
        # Called through its module: pytest would collect the imported test_deterministic.
        for result in deterministic_bench.test_deterministic(args):
            self.assertEqual(result, 1)

    def test_radix_cache(self):
        self._run("radix_cache", temperature=0.5)

    def test_prefill_vs_decode(self):
        self._run("p_vs_d", return_logprob=True, n_trials=8)


if __name__ == "__main__":
    unittest.main()
