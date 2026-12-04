"""HIP fused M-RoPE for 1-D text positions vs forward_native."""

import unittest

import torch

from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm-only path")
class TestMRope1DTextHip(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_1d_text_positions_match_forward_native(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        rotary_dim = 128
        head_size = 128
        mrope_section = [44, 42, 42]
        rope = MRotaryEmbedding(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=mrope_section,
        ).to(device)
        tokens = 16
        # Q/K as [tokens, num_heads * head_size] 2-D layout the HIP branch requires.
        num_heads = 4
        q = torch.randn(
            tokens, num_heads * head_size, dtype=torch.bfloat16, device=device
        )
        k = torch.randn_like(q)
        positions = torch.arange(tokens, dtype=torch.int64, device=device)

        q_fused, k_fused = rope.forward_cuda(positions, q.clone(), k.clone())
        q_ref, k_ref = rope.forward_native(positions, q.clone(), k.clone())
        # Commit claim: 1-ULP BF16 differences against forward_native.
        torch.testing.assert_close(q_fused.float(), q_ref.float(), rtol=0, atol=2e-2)
        torch.testing.assert_close(k_fused.float(), k_ref.float(), rtol=0, atol=2e-2)
        self.assertFalse(torch.equal(q_fused, q), "rotary must modify query")


if __name__ == "__main__":
    unittest.main()
