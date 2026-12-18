"""Single-step MTP has no intermediate DSA draft backends to initialize."""

import unittest
from types import SimpleNamespace

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnMultiStepBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSingleStepDSAMetadata(CustomTestCase):
    def test_empty_intermediate_steps_need_no_graph_metadata(self):
        backend = DeepseekSparseAttnMultiStepBackend.__new__(
            DeepseekSparseAttnMultiStepBackend
        )
        backend.speculative_num_steps = 1
        backend.attn_backends = []
        backend.init_cuda_graph_state(max_bs=8, max_num_tokens=8)
        for capture in (True, False):
            backend.init_forward_metadata_out_graph(
                SimpleNamespace(), in_capture=capture
            )
        self.assertEqual(backend.attn_backends, [])


if __name__ == "__main__":
    unittest.main()
