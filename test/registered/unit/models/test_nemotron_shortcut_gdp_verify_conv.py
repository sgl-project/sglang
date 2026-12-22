"""GDP target-verify conv: the dense q/k/v output equals the stock conv output split
by channel, and the conv state and verify window written are unchanged (GPU)."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestVerifyConvSplitOut(CustomTestCase):
    def test_split_out_matches_stock_output(self):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        torch.manual_seed(0)
        dev = "cuda"
        B, T, H, V, K, n, W = 3, 4, 2, 64, 128, 3, 4
        dimv, dimk, dimq = n * H * V, n * H * K, H * K
        dim = dimv + dimk + dimq
        x = torch.randn(B * T, dim, dtype=torch.bfloat16, device=dev)
        x = x.view(B, T, -1).transpose(1, 2)
        weight = torch.randn(dim, W, dtype=torch.bfloat16, device=dev)
        conv0 = torch.randn(8, dim, W - 1, dtype=torch.bfloat16, device=dev)
        slots = torch.tensor([5, 2, -1], dtype=torch.int32, device=dev)
        rows = torch.tensor([1, 0, 3], dtype=torch.int32, device=dev)
        window0 = torch.randn(4, T, dim, W - 1, dtype=torch.bfloat16, device=dev)

        def run(split):
            conv, window = conv0.clone(), window0.clone()
            outs = [
                torch.zeros(B, T, d, dtype=torch.bfloat16, device=dev)
                for d in (dimv, dimk, dimq)
            ]
            ret = causal_conv1d_update(
                x,
                conv,
                weight,
                None,
                "silu",
                conv_state_indices=slots,
                intermediate_conv_window=window,
                intermediate_state_indices=rows,
                split_out=tuple(outs) if split else None,
            )
            return ret, outs, conv, window

        ref, _, conv_ref, window_ref = run(False)
        none, outs, conv, window = run(True)
        self.assertIsNone(none)
        dense = ref.transpose(1, 2)  # [B, T, dim]
        for got, want in zip(outs, dense.split([dimv, dimk, dimq], dim=-1)):
            # The padded row (slot -1) is not computed by either path.
            self.assertTrue(torch.equal(got[:2], want[:2]))
        self.assertTrue(torch.equal(conv, conv_ref))
        self.assertTrue(torch.equal(window, window_ref))


if __name__ == "__main__":
    unittest.main()
