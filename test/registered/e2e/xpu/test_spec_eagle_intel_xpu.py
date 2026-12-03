"""intel_xpu attention backend (EAGLE3 topk=1 chain + EAGLE/Llama-2 spec)."""

import unittest

import requests

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.kits.matched_stop_kit import MatchedStopMixin
from sglang.test.kits.spec_server_kits import (
    SpecAccuracyKit,
    SpecFeatureKit,
    SpecHiddenStatesKit,
    SpecLogprobKit,
    SpecPenaltyKit,
)
from sglang.test.server_fixtures.spec_eagle_fixture import Eagle3Base, EagleLlama2Base

register_xpu_ci(est_time=1800, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)


class TestEagle3IntelXPU(
    Eagle3Base,
    MatchedStopMixin,
    SpecAccuracyKit,
    SpecLogprobKit,
    SpecPenaltyKit,
    SpecFeatureKit,
):
    """EAGLE3 spec v2 on the intel_xpu attention backend (kits listed in bases)."""

    attention_backend = "intel_xpu"
    max_running_requests = 24
    gsm8k_num_examples = 300
    gsm8k_check_accept_len = True
    mem_fraction_static = 0.95
    extra_args = ("--max-total-tokens", "16384", "--disable-decode-cuda-graph")
    env_overrides = ((envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY, 1),)


class TestEagleLlama2IntelXPU(
    EagleLlama2Base, SpecAccuracyKit, SpecFeatureKit, SpecHiddenStatesKit
):
    """EAGLE/Llama-2 on intel_xpu using the supported topk = 1 paged config."""

    attention_backend = "intel_xpu"
    spec_topk = 1
    page_size = 64
    gsm8k_check_accept_len = True
    gsm8k_num_examples = 300
    enable_return_hidden_states = True
    mem_fraction_static = 0.95
    max_running_requests = 6
    chunked_prefill_size = 512
    extra_args = ("--max-total-tokens", "16384", "--disable-decode-cuda-graph")


class TestEagle3RejectionSamplingIntelXPU(Eagle3Base, GSM8KMixin):
    """EAGLE3 with --speculative-use-rejection-sampling on intel_xpu."""

    attention_backend = "intel_xpu"
    page_size = 64
    max_running_requests = 8
    mem_fraction_static = 0.9
    extra_args = ("--speculative-use-rejection-sampling", "--max-total-tokens", "16384")
    gsm8k_backend = "sgl_eval"
    # Llama-3.1-8B-Instruct's generation_config sampling.
    gsm8k_temperature = 0.6
    gsm8k_top_p = 0.9
    gsm8k_max_tokens = 1024
    gsm8k_num_threads = 8
    gsm8k_score_threshold = 0.70
    gsm8k_accept_length_thres = 2.3

    def _sample(self, seed):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": "Once upon a time",
                "sampling_params": {
                    "temperature": 1.0,
                    "max_new_tokens": 32,
                    "sampling_seed": seed,
                },
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["text"]

    def test_sampled_request_is_not_argmax(self):
        """A temperature > 0 request must sample; an argmax verify answers every seed alike."""
        # At least 3 of 4, not 2: bf16 near-ties can split an argmax run in two.
        texts = {self._sample(seed) for seed in range(4)}
        self.assertGreaterEqual(len(texts), 3, texts)


if __name__ == "__main__":
    unittest.main()
