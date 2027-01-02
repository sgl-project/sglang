"""SWA KV across mismatched attention TP.

Prefill TP2 -> decode TP1: two prefill ranks write disjoint KV heads per SWA page.
Prefill TP1 -> decode TP2: each decode rank takes a head slice of every SWA page.
"""

import time
import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
    configure_nixl_pd_backend,
)
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE,
    try_cached_model,
)

register_cuda_ci(est_time=474, stage="extra-b", runner_config="4-gpu-h100")

SWA_SERVER_ARGS = ["--page-size", "64", "--attention-backend", "triton"]


class TestDisaggregationSWAPrefillLargerTP(PDDisaggregationServerBase, GSM8KMixin):
    prefill_tp_size = 2
    decode_tp_size = 1
    decode_base_gpu_id = 2
    extra_prefill_args = SWA_SERVER_ARGS
    extra_decode_args = SWA_SERVER_ARGS
    # Same eval and floor as the equal-TP case in
    # test_disaggregation_decode_radix_cache_swa.py.
    gsm8k_score_threshold = 0.45
    gsm8k_num_examples = 500
    gsm8k_num_threads = 100
    gsm8k_num_shots = 6

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE)
        configure_nixl_pd_backend(cls)
        cls.launch_all()


class TestDisaggregationSWADecodeLargerTP(PDDisaggregationServerBase, GSM8KMixin):
    # Mooncake gathers each decode rank's heads on the prefill GPU before writing.
    prefill_tp_size = 1
    decode_tp_size = 2
    decode_base_gpu_id = 2
    extra_prefill_args = SWA_SERVER_ARGS
    extra_decode_args = SWA_SERVER_ARGS
    gsm8k_backend = "sgl_eval"
    gsm8k_score_threshold = 0.45
    gsm8k_num_examples = 500
    gsm8k_num_threads = 100
    gsm8k_num_shots = 6

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE)
        cls.transfer_backend = ["--disaggregation-transfer-backend", "mooncake"]
        cls.launch_all()


class TestDisaggregationSWADecodeLargerTPDirectKV(TestDisaggregationSWADecodeLargerTP):
    extra_prefill_env = {"SGLANG_ENABLE_MOONCAKE_TP_UP_DIRECT_WRITE": "1"}
    capture_per_side_logs = True

    def test_kv_written_directly(self):
        """Prefill must send full-attention KV through the direct gather."""
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 4},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        # The fixture's log reader threads run behind the response.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            log = (
                self._prefill_stdout_buf.getvalue()
                + self._prefill_stderr_buf.getvalue()
            )
            if "Direct TP-up KV write: attention TP 1 -> 2" in log:
                break
            time.sleep(0.5)
        self.assertIn("Direct TP-up KV write: attention TP 1 -> 2", log)
        self.assertNotIn("Direct TP-up KV write skipped", log)


if __name__ == "__main__":
    unittest.main()
