import time
import unittest

import requests
from test_disaggregation_xpu import _XPU_DEVICE_COUNT, _DisaggregationXpuTestMixin

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import is_in_ci

register_xpu_ci(est_time=600, suite="nightly-kernel-main-test-4-gpu-xpu", nightly=True)


@unittest.skipUnless(
    _XPU_DEVICE_COUNT >= 4 or is_in_ci(),
    f"DCP decode needs 4 XPUs, found {_XPU_DEVICE_COUNT}",
)
class TestDisaggregationNixlDcpDecode(
    _DisaggregationXpuTestMixin, PDDisaggregationServerBase
):
    transfer_backend_name = "nixl"
    backend_module = "nixl._api"
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    prefill_tp_size = 2
    decode_tp_size = 2
    decode_base_gpu_id = 2
    extra_xpu_decode_args = ("--dcp-size", "2")
    min_xpu_device_count = 4
    capture_per_side_logs = True

    def test_kv_sent_through_dcp_pack(self):
        info = requests.get(self.decode_url + "/server_info", timeout=60).json()
        self.assertEqual(info.get("dcp_size"), 2, info.get("dcp_size"))
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 4},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        deadline = time.monotonic() + 10
        while (
            "PD DCP pack buffers allocated"
            not in (log := self._prefill_stderr_buf.getvalue())
            and time.monotonic() < deadline
        ):
            time.sleep(0.5)
        self.assertIn("PD DCP pack buffers allocated", log)


if __name__ == "__main__":
    unittest.main()
