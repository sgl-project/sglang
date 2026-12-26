"""Unit test for MiniCPM-V 4.5 Resampler4_5 2D positional embedding placement."""

import unittest

import torch
import torch.nn as nn

from sglang.srt.models.minicpmv import (
    Resampler2_5,
    Resampler4_5,
    get_2d_sincos_pos_embed,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _IdentityLinear(nn.Module):
    def forward(self, x):
        return x, None


class _SpyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.captured = {}

    def forward(self, query, key, value, key_padding_mask=None):
        self.captured = {
            "query": query.detach().clone(),
            "key": key.detach().clone(),
            "value": value.detach().clone(),
            "key_padding_mask": key_padding_mask.detach().clone(),
        }
        return query, None


class TestMiniCPMV45Resampler(unittest.TestCase):
    def test_resampler45_adds_2d_pos_embed_to_key_not_value(self):
        """Resampler4_5 must compute k = x + pos_embed_2d and v = x (matching HF)."""
        embed_dim = 16
        resampler = object.__new__(Resampler4_5)
        nn.Module.__init__(resampler)
        resampler.embed_dim = embed_dim
        resampler.num_queries = 4
        resampler.max_size = (8, 8)
        resampler.max_temporal_size = 16
        resampler._set_2d_pos_cache(resampler.max_size, device="cpu")
        resampler._set_temporal_pos_cache(resampler.max_temporal_size, device="cpu")

        resampler.query = nn.Parameter(torch.zeros(4, embed_dim))
        resampler.kv_proj = _IdentityLinear()
        resampler.ln_q = nn.Identity()
        resampler.ln_kv = nn.Identity()
        resampler.ln_post = nn.Identity()
        resampler.proj = nn.Parameter(torch.eye(embed_dim))
        spy_attn = _SpyAttention()
        resampler.attn = spy_attn

        torch.manual_seed(0)
        x = torch.randn(2, 6, embed_dim)
        tgt_sizes = torch.tensor([[2, 3], [2, 2]], dtype=torch.int32)

        resampler.forward(x, tgt_sizes)

        expected_v = x.permute(1, 0, 2)  # (L, B, D)
        dense_pos = torch.from_numpy(
            get_2d_sincos_pos_embed(embed_dim, (2, 3), version=(2, 5))
        ).float()
        pos0 = dense_pos.reshape(6, embed_dim)
        pos1 = torch.cat(
            [
                dense_pos[:2, :2, :].reshape(4, embed_dim),
                torch.zeros(2, embed_dim),
            ],
            dim=0,
        )
        expected_pos_2d = torch.stack([pos0, pos1], dim=1)  # (L, B, D)
        expected_k = expected_v + expected_pos_2d

        torch.testing.assert_close(spy_attn.captured["value"], expected_v)
        torch.testing.assert_close(spy_attn.captured["key"], expected_k)
        # Guard against the swapped regression (k=x, v=x+pos_embed_2d)
        self.assertGreater(
            (spy_attn.captured["key"] - spy_attn.captured["value"]).abs().max().item(),
            0.5,
        )


class TestMiniCPMVResamplerPosCache(unittest.TestCase):
    def _make_resampler(self, cls, embed_dim=16):
        resampler = object.__new__(cls)
        nn.Module.__init__(resampler)
        resampler.embed_dim = embed_dim
        resampler.max_size = (8, 8)
        resampler._set_2d_pos_cache(resampler.max_size, device="cpu")
        return resampler

    def test_pos_embed_matches_dense_formula(self):
        for cls in (Resampler2_5, Resampler4_5):
            with self.subTest(cls=cls.__name__):
                resampler = self._make_resampler(cls)
                for tgt_h, tgt_w in ((1, 1317), (1448, 1), (32, 21), (70, 70)):
                    resampler._adjust_pos_cache(
                        torch.tensor([[tgt_h, tgt_w]]), device="cpu"
                    )
                    expected = torch.from_numpy(
                        get_2d_sincos_pos_embed(
                            resampler.embed_dim,
                            (tgt_h, tgt_w),
                            version=(2, 5),
                        )
                    ).float()
                    actual = resampler._get_2d_pos_embed(
                        tgt_h, tgt_w, torch.float32
                    )
                    torch.testing.assert_close(
                        actual, expected.reshape(tgt_h * tgt_w, -1)
                    )

    def test_cache_is_bounded_by_longest_axis(self):
        for cls in (Resampler2_5, Resampler4_5):
            for sizes in (((1, 1317), (1448, 1)), ((1448, 1), (1, 1317))):
                with self.subTest(cls=cls.__name__, sizes=sizes):
                    resampler = self._make_resampler(cls, embed_dim=64)
                    for tgt_h, tgt_w in sizes:
                        resampler._adjust_pos_cache(
                            torch.tensor([[tgt_h, tgt_w]]), device="cpu"
                        )
                    self.assertEqual(
                        tuple(resampler.pos_embed_1d.shape),
                        (1448, resampler.embed_dim // 2),
                    )


if __name__ == "__main__":
    unittest.main()
