"""HIP fused M-RoPE for 1-D text positions vs forward_native."""

import unittest

import torch

from sglang.srt.layers.rotary_embedding import get_rope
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

    def test_qwen4_geometry_prefill_and_decode(self):
        """Qwen4 full attention, built as Qwen3_5AttentionDecoderLayer builds it:
        256-dim heads whose first 64 dims rotate with interleaved sections
        [11, 11, 10], and 16 query heads against 2 key/value heads."""
        torch.manual_seed(13)
        device = torch.device("cuda")
        head_size, num_q_heads, num_kv_heads = 256, 16, 2
        rope = get_rope(
            head_size=head_size,
            rotary_dim=head_size,
            max_position=8192,
            base=10000000,
            is_neox_style=True,
            rope_scaling={
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
            },
            dtype=torch.bfloat16,
            partial_rotary_factor=0.25,
        ).to(device)
        self.assertIsInstance(rope, MRotaryEmbedding)
        rotary_dim = rope.rotary_dim
        self.assertEqual(rotary_dim, 64)

        cases = {
            # 37 new tokens after a 1000-token prefix, and one decode token.
            "prefill": torch.arange(1000, 1037),
            "decode": torch.tensor([4321]),
        }
        for name, positions in cases.items():
            with self.subTest(name):
                positions = positions.to(device)
                tokens = positions.numel()
                q = torch.randn(
                    tokens,
                    num_q_heads * head_size,
                    dtype=torch.bfloat16,
                    device=device,
                )
                k = torch.randn(
                    tokens,
                    num_kv_heads * head_size,
                    dtype=torch.bfloat16,
                    device=device,
                )

                # Called as the attention layer calls it: 1-D text positions.
                q_text, k_text = rope(positions, q.clone(), k.clone())
                q_rows, k_rows = rope(positions.repeat(3, 1), q.clone(), k.clone())
                # The kernel computes in FP32 and rounds once to BF16.
                q_ref, k_ref = rope.forward_native(positions, q.float(), k.float())

                for out, rows, ref, x, heads in (
                    (q_text, q_rows, q_ref, q, num_q_heads),
                    (k_text, k_rows, k_ref, k, num_kv_heads),
                ):
                    # Text positions are M-RoPE positions with three equal rows.
                    self.assertTrue(torch.equal(out, rows))
                    # Rounding once from FP32 is off by at most half a BF16
                    # ulp, which is at most 2**-8 of the value.
                    torch.testing.assert_close(out.float(), ref, rtol=2**-8, atol=1e-5)
                    out = out.view(tokens, heads, head_size)
                    x = x.view(tokens, heads, head_size)
                    self.assertTrue(
                        torch.equal(out[..., rotary_dim:], x[..., rotary_dim:])
                    )
                    self.assertFalse(
                        torch.equal(out[..., :rotary_dim], x[..., :rotary_dim])
                    )


if __name__ == "__main__":
    unittest.main()
