"""Full 200-question GSM8K accuracy checks for mixed chunk prefill x speculative decoding.

The fast per-commit mixed-chunk smoke and penalized-EOS checks live in
test_spec_mixed_chunk.py (base-b).
"""

import unittest

# Import the non-TestCase launch mixins (not Test* classes) so unittest only
# collects the accuracy classes here and hf_repo_scan resolves the models.
from test_spec_mixed_chunk import DFlashMixedChunkBase, DSparkMixedChunkBase

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=220, stage="extra-a", runner_config="1-gpu-large")


class TestDFlashMixedChunkAccuracy(DFlashMixedChunkBase, GSM8KMixin, CustomTestCase):
    gsm8k_num_questions = 200
    # Observed 0.755-0.78 across local runs; accept length is the tighter guard.
    gsm8k_accuracy_thres = 0.70
    gsm8k_accept_length_thres = 2.8


class TestDSparkMixedChunkAccuracy(DSparkMixedChunkBase, GSM8KMixin, CustomTestCase):
    gsm8k_num_questions = 200
    gsm8k_accuracy_thres = 0.80
    gsm8k_accept_length_thres = 2.0


if __name__ == "__main__":
    unittest.main()
