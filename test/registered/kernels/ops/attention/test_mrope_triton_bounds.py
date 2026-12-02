import unittest

import torch

from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMRopeTritonBounds(CustomTestCase):
    def test_partial_rotary_at_last_cache_row(self):
        """Padded head lanes must stay within the rotary cache and GLM axis map."""
        configs = (
            (False, 256, [8, 12, 12]),  # Qwen3.5 partial rotary.
            # With [12, 10, 10], the GLM map matches forward_native's interleaving.
            (True, 128, [12, 10, 10]),
        )
        for glm, head_size, section in configs:
            for is_neox_style in (True, False):
                with self.subTest(glm=glm, is_neox_style=is_neox_style):
                    self._check_forward(glm, head_size, section, is_neox_style)

    def _check_forward(self, glm, head_size, section, is_neox_style):
        rotary_dim = 64
        max_position_embeddings = 256
        dtype = torch.float32
        rope = MRotaryEmbedding(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=10000,
            is_neox_style=is_neox_style,
            dtype=dtype,
            mrope_section=section,
            mrope_interleaved=True,
            mrope_interleaved_glm=glm,
        ).cuda()

        last = max_position_embeddings - 1
        positions = torch.tensor(
            [[last, last - 1], [last, last - 2], [last, last - 3]], device="cuda"
        )
        num_tokens = positions.shape[1]
        generator = torch.Generator(device="cuda").manual_seed(0)
        query = torch.randn(
            num_tokens, 4 * head_size, device="cuda", dtype=dtype, generator=generator
        )
        key = torch.randn(
            num_tokens, 2 * head_size, device="cuda", dtype=dtype, generator=generator
        )

        actual_q, actual_k = rope.forward_cuda(positions, query.clone(), key.clone())
        expected_q, expected_k = rope.forward_native(positions, query, key)
        for actual, expected, original in (
            (actual_q, expected_q, query),
            (actual_k, expected_k, key),
        ):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(
                actual.view(num_tokens, -1, head_size)[..., rotary_dim:],
                original.view(num_tokens, -1, head_size)[..., rotary_dim:],
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
