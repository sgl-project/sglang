"""Mixed chunk prefill with EAGLE3 speculative decoding."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.spec_server_kits import SpecAccuracyKit, SpecCorrectnessKit
from sglang.test.server_fixtures.spec_eagle_fixture import Eagle3Base

register_cuda_ci(est_time=280, stage="extra-a", runner_config="1-gpu-large")


class TestEagle3MixedChunk(
    Eagle3Base,
    SpecCorrectnessKit,
    SpecAccuracyKit,
):
    disable_overlap = False
    # Small chunks so eval prompts span several of them and mixing engages
    # (the Eagle3Base preset raises the fixture default to 1024).
    chunked_prefill_size = 128
    extra_args = ("--enable-mixed-chunk",)


if __name__ == "__main__":
    unittest.main()
