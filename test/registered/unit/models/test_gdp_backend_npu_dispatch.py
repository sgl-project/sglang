"""Ascend GDP selection and dispatch without an accelerator."""

import multiprocessing
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _select_npu():
    maybe_stub_sgl_kernel()
    from sglang.srt.layers.attention.linear.gdp_backend import _gdp_prefill_backend

    torch.utils.rename_privateuse1_backend("npu")
    with patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
        return [_gdp_prefill_backend(torch.device(d)) for d in ("npu", "npu:0")]


class TestGDPDispatch(CustomTestCase):
    def test_npu_does_not_query_cuda(self):
        # Renaming PrivateUse1 is irreversible in the current process.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            self.assertEqual(pool.apply(_select_npu), ["npu", "npu"])

    def test_npu_forward_paths(self):
        maybe_stub_sgl_kernel()
        from sglang.srt.hardware_backend.npu.attention import gdp_triton as npu
        from sglang.srt.layers.attention.linear import gdp_backend as gdp

        backend = gdp.GDPAttnBackend.__new__(gdp.GDPAttnBackend)
        backend.prefill_backend = "npu"
        backend.num_householder = 2
        slots = torch.tensor([0], dtype=torch.int32)
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=slots, retrieve_parent_token=None
        )
        backend.req_to_token_pool = SimpleNamespace(size=1)
        backend.verify_intermediate_state_indices = slots
        cache = Mock(conv=[None], intermediate_conv_window=[None])
        backend.state_layer_cache = Mock(return_value=cache)
        layer = Mock(layer_id=0, num_v_heads=1, head_k_dim=1, head_v_dim=1)
        batch = Mock(mamba_track_mask=None, req_pool_indices=slots)
        batch.spec_info.draft_token_num = 1
        mixed = torch.arange(5.0).view(1, 5)
        q = torch.ones(1, 1, 1)
        with (
            patch.object(gdp, "causal_conv1d_update", lambda x, *args, **kw: x),
            patch.object(npu, "gdp_prefill_npu", autospec=True, return_value=q),
            patch.object(npu, "gdp_decode_npu", autospec=True, return_value=q + 1),
            patch.object(npu, "gdp_verify_npu", autospec=True, return_value=q + 2),
        ):
            self.assertIs(backend._prefill(q, q, q, q, q, q, slots, slots), q)
            args = layer, batch, mixed, None, None
            torch.testing.assert_close(
                backend.forward_decode(*args), (q + 1).unsqueeze(0)
            )
            torch.testing.assert_close(backend._forward_target_verify(*args), q + 2)


if __name__ == "__main__":
    unittest.main()
