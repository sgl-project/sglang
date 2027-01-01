import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestQSADecodeBackendPolicy(CustomTestCase):
    def test_triton_packed_decode_selection(self):
        cases = [
            ("cuda", (8, 0), False, True),
            ("cuda", (8, 9), False, True),
            ("cuda", (9, 0), False, False),
            ("cuda", (10, 0), False, False),
            ("cpu", None, False, False),
            ("cuda", None, True, True),
        ]
        for device_type, capability, is_hip, expected in cases:
            with self.subTest(
                device=device_type,
                capability=capability,
                is_hip=is_hip,
            ):
                with (
                    patch.object(backend, "is_hip", return_value=is_hip),
                    patch.object(
                        backend.torch.cuda,
                        "get_device_capability",
                        return_value=capability,
                    ) as get_capability,
                ):
                    self.assertEqual(
                        backend._use_triton_packed_decode(torch.device(device_type)),
                        expected,
                    )
                    if capability is None:
                        get_capability.assert_not_called()


if __name__ == "__main__":
    unittest.main()
