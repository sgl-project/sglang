"""Unit tests for Ollama serving option conversion."""

import unittest

from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class OllamaOptionsCase(CustomTestCase):
    def test_seed_maps_to_sampling_seed(self):
        serving = OllamaServing(None)
        sampling_params = serving._convert_options_to_sampling_params({"seed": 42})

        self.assertEqual(sampling_params["sampling_seed"], 42)
        self.assertNotIn("seed", sampling_params)
        # The converted kwargs must be accepted by the SamplingParams constructor.
        SamplingParams(**sampling_params)


if __name__ == "__main__":
    unittest.main()
