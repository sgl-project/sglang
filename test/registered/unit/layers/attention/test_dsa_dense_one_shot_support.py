import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDSADenseOneShotSupport(CustomTestCase):
    def supported(self, device_sm, *, cuda=True, gfx95=False):
        with (
            patch.object(dsa_backend, "_is_cuda", cuda),
            patch.object(dsa_backend, "_IS_GFX95", gfx95),
        ):
            return dsa_backend._supports_dsa_mha_one_shot(device_sm)

    def test_cuda_architecture_support(self):
        for device_sm in (90, 100, 103, 107, 120):
            with self.subTest(device_sm=device_sm):
                self.assertTrue(self.supported(device_sm))

        for device_sm in (80, 89, 110, 121):
            with self.subTest(device_sm=device_sm):
                self.assertFalse(self.supported(device_sm))

    def test_non_cuda_architecture_support(self):
        self.assertTrue(self.supported(0, cuda=False, gfx95=True))
        # gfx1250 also reports major 12; it must not select the CUDA FA4 path.
        self.assertFalse(self.supported(120, cuda=False, gfx95=False))

    def test_runtime_options_keep_sparse_semantics(self):
        supported = dsa_backend._dsa_mha_one_shot_runtime_options_supported

        self.assertTrue(
            supported(
                device_sm=120,
                return_indexer_topk=False,
                skip_softmax_prefill_threshold_scale_factor=None,
            )
        )
        self.assertFalse(
            supported(
                device_sm=120,
                return_indexer_topk=True,
                skip_softmax_prefill_threshold_scale_factor=None,
            )
        )
        self.assertFalse(
            supported(
                device_sm=120,
                return_indexer_topk=False,
                skip_softmax_prefill_threshold_scale_factor=0.0,
            )
        )
        # Existing device paths keep their established behavior.
        self.assertTrue(
            supported(
                device_sm=100,
                return_indexer_topk=True,
                skip_softmax_prefill_threshold_scale_factor=0.0,
            )
        )

    def test_mxfp4_one_shot_requires_prefix_free_extend(self):
        from sglang.srt.runtime_context import get_context

        def run(store_mxfp4, prefix_lens, return_indexer_topk=False):
            backend = dsa_backend.DeepseekSparseAttnBackend.__new__(
                dsa_backend.DeepseekSparseAttnBackend
            )
            backend.enable_auto_select_prefill_impl = False
            backend.supports_mha_one_shot = True
            backend.dsa_kv_cache_store_mxfp4 = store_mxfp4
            backend.token_to_kv_pool = SimpleNamespace(dtype=torch.uint8)
            backend.hisparse_coordinator = None
            backend._is_in_breakable_cuda_graph = lambda: False
            backend._is_in_tc_piecewise_cuda_graph = lambda: False
            backend._get_device_sm = lambda: 0
            backend._is_blackwell = lambda: False
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                seq_lens_cpu=torch.tensor([32, 32]),
                extend_prefix_lens_cpu=prefix_lens,
                get_max_chunk_capacity=lambda: 1024,
            )
            with (
                get_context().override_server_args(
                    enable_return_indexer_topk=return_indexer_topk
                ),
                patch.object(dsa_backend, "_is_cuda", False),
                patch.object(dsa_backend, "_IS_GFX95", True),
                patch.object(dsa_backend, "is_dsa_enable_prefill_cp", return_value=False),
            ):
                backend.set_dsa_prefill_impl(batch)
            return backend.use_mha

        self.assertTrue(run(True, [0, 0]))
        self.assertFalse(run(True, [0, 0], return_indexer_topk=True))
        self.assertFalse(run(True, [4, 0]))
        self.assertFalse(run(True, None))
        self.assertFalse(run(False, [0, 0]))


if __name__ == "__main__":
    unittest.main()
