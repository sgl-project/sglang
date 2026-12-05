"""DeepSeek-V4.1 ViT: the fused kernel paths against the plain-torch path."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm.deepgemm_fused_linear import fused_linear_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")

ARGS = SimpleNamespace(
    vision_dim=1024,
    vision_n_heads=16,
    vision_inter_dim=2816,
    vision_patch_size=14,
    vision_n_layers=3,
    vision_rope_theta=10000.0,
)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDeepseekV41ViTFused(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )
        from sglang.test.layer_ut_utils import init_single_process_dist

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        init_single_process_dist()

    def _compare(self, fast_flags, plain_flags):
        """Build two towers with the given gate overrides and shared random weights."""
        import sglang.srt.models.deepseek_v41_vit as vit_module
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        def build(flags):
            with ExitStack() as stack:
                for name, on in flags.items():
                    stack.enter_context(
                        mock.patch.object(vit_module, name, return_value=on)
                    )
                return vit_module.ViT(ARGS).cuda()

        torch.manual_seed(0)
        with set_default_torch_dtype(torch.bfloat16):
            fast, plain = build(fast_flags), build(plain_flags)
        for name, param in fast.named_parameters():
            if "norm" in name:
                param.data.uniform_(0.5, 1.5)
            else:
                param.data.normal_(std=0.02)
        plain.load_state_dict(fast.state_dict())

        n_h, n_w = 12, 11
        patches = torch.randn(n_h * n_w, 3, 14, 14, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            actual = fast(patches, [(n_h, n_w)]).float()
            expected = plain(patches, [(n_h, n_w)]).float()
        return fast, plain, actual, expected

    def test_fused_tower_matches_torch_tower(self):
        """Each block's last linear applies the next block's norm1 and the last
        block applies the final norm, so every norm weight is distinct here."""
        if not fused_linear_supported(ARGS.vision_dim, ARGS.vision_inter_dim):
            self.skipTest(
                "needs SM10x and a DeepGEMM build that exports deep_gemm.experimental"
            )
        fused, _, actual, expected = self._compare(
            fast_flags={}, plain_flags={"_use_fused_linears": False}
        )
        self.assertTrue(fused.use_fused_linears)
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
        self.assertGreater(cosine.min().item(), 0.999)
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)

    def test_cuda_kernel_tower_matches_torch_tower(self):
        """The CUDA norms add each sublayer's output into the residual stream, and
        each block's last norm is the next block's norm1."""
        fast, plain, actual, expected = self._compare(
            fast_flags={"_use_fused_linears": False},
            plain_flags={"_use_fused_linears": False, "_use_cuda_kernels": False},
        )
        self.assertTrue(fast.use_cuda_kernels)
        self.assertFalse(plain.use_cuda_kernels)
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
        self.assertGreater(cosine.min().item(), 0.9999)
        # SiluAndMul rounds once; the torch MLP also rounds silu(gate).
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    unittest.main()
