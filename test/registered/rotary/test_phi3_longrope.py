import unittest

import torch

from sglang.srt.layers.rotary_embedding.rope_variant import (
    Phi3LongRoPEScaledRotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.utils import rotate_neox
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _apply_cache(
    cache: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    query = query.unflatten(1, (-1, head_size))
    key = key.unflatten(1, (-1, head_size))
    cos_sin = torch.index_select(cache.to(positions.device), 0, positions)
    cos, sin = cos_sin.chunk(2, dim=-1)
    cos = cos.repeat(1, 2).unsqueeze(-2)
    sin = sin.repeat(1, 2).unsqueeze(-2)
    q_rot = query[..., :rotary_dim] * cos + rotate_neox(query[..., :rotary_dim]) * sin
    k_rot = key[..., :rotary_dim] * cos + rotate_neox(key[..., :rotary_dim]) * sin
    q_out = torch.cat((q_rot, query[..., rotary_dim:]), dim=-1)
    k_out = torch.cat((k_rot, key[..., rotary_dim:]), dim=-1)
    return q_out.flatten(-2), k_out.flatten(-2)


class TestPhi3LongRoPE(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head_size = 16
        self.rotary_dim = 16
        self.orig_max_pos = 8
        self.max_pos = 32
        self.short_factor = [1.0] * (self.rotary_dim // 2)
        self.long_factor = [4.0] * (self.rotary_dim // 2)

    def _run_and_compare(self, positions: torch.Tensor, expect_long: bool):
        seq_len = positions.numel()
        rope = Phi3LongRoPEScaledRotaryEmbedding(
            head_size=self.head_size,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_pos,
            original_max_position_embeddings=self.orig_max_pos,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
            short_factor=self.short_factor,
            long_factor=self.long_factor,
            # The shortest context length that can hold these positions.
            context_length=max(int(positions.max()) + 1, self.orig_max_pos),
        )
        q = torch.randn(seq_len, 2 * self.head_size, device=positions.device)
        k = torch.randn(seq_len, 2 * self.head_size, device=positions.device)
        got_q, got_k = rope(positions, q.clone(), k.clone())
        cache = rope._compute_cos_sin_cache(
            self.max_pos,
            self.long_factor if expect_long else self.short_factor,
            rope.long_mscale if expect_long else rope.short_mscale,
        )
        want_q, want_k = _apply_cache(
            cache, positions, q, k, self.head_size, self.rotary_dim
        )
        torch.testing.assert_close(got_q, want_q, rtol=0, atol=0)
        torch.testing.assert_close(got_k, want_k, rtol=0, atol=0)

    def test_short_boundary_uses_short_table(self):
        # Sequence length == original_max_position_embeddings (positions 0..k-1).
        self._run_and_compare(
            torch.arange(self.orig_max_pos, dtype=torch.long), expect_long=False
        )

    def test_long_boundary_at_k_uses_long_table(self):
        # Sequence length == original_max_position_embeddings + 1 includes position k,
        # which the short factors do not cover.
        self._run_and_compare(
            torch.arange(self.orig_max_pos + 1, dtype=torch.long), expect_long=True
        )
        self._run_and_compare(
            torch.tensor([self.orig_max_pos], dtype=torch.long), expect_long=True
        )

    def test_long_beyond_k_uses_long_table(self):
        self._run_and_compare(
            torch.arange(self.orig_max_pos + 4, dtype=torch.long), expect_long=True
        )

    def test_long_boundary_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_and_compare(
            torch.arange(self.orig_max_pos + 1, dtype=torch.long, device="cuda"),
            expect_long=True,
        )


if __name__ == "__main__":
    unittest.main()
