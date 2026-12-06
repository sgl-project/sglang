"""The eager warmup sizes its dummy decode buffers with the attention backend's
padded seq-len fill value, also for backends that run without CUDA graphs."""

import unittest

from sglang.srt.layers.attention.torch_flex_backend import TorchFlexAttnBackend
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTorchBackendsWarmupFillValue(CustomTestCase):
    def test_torch_backends_provide_seq_len_fill_value(self):
        for backend_cls in (TorchNativeAttnBackend, TorchFlexAttnBackend):
            with self.subTest(backend=backend_cls.__name__):
                backend = backend_cls.__new__(backend_cls)
                self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)


if __name__ == "__main__":
    unittest.main()
