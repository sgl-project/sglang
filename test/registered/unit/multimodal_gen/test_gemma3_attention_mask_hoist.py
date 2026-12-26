import unittest

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.encoders.gemma_3 import Gemma3TextModel


class _Attention:
    def __init__(self, is_sliding, sliding_window=3):
        self.is_sliding = is_sliding
        self.sliding_window = sliding_window


class _Layer:
    def __init__(self, is_sliding, sliding_window=3):
        self.self_attn = _Attention(is_sliding, sliding_window)


class TestGemma3AttentionMaskHoist(unittest.TestCase):
    def test_builds_full_and_sliding_masks_once(self):
        model = object.__new__(Gemma3TextModel)
        model.layers = [_Layer(False), _Layer(True, 2), _Layer(True, 2)]
        embeds = torch.zeros(2, 5, 8)
        padding = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)

        full, sliding = model._build_attention_masks(padding, embeds)

        self.assertEqual(full.shape, (2, 1, 5, 5))
        self.assertEqual(sliding.shape, (2, 1, 5, 5))
        self.assertTrue(
            torch.equal(
                full[0, 0], torch.tril(torch.ones(5, 5, dtype=torch.bool)) & padding[0]
            )
        )
        expected = torch.tril(torch.ones(5, 5, dtype=torch.bool))
        idx = torch.arange(5)
        expected &= idx[:, None] - idx[None, :] <= 2
        self.assertTrue(torch.equal(sliding[0, 0], expected & padding[0]))
        self.assertFalse(sliding[0, 0, 4, 0])

    def test_no_sliding_layers_returns_full_mask(self):
        model = object.__new__(Gemma3TextModel)
        model.layers = [_Layer(False), _Layer(False)]
        embeds = torch.zeros(1, 4, 8)
        full, sliding = model._build_attention_masks(None, embeds)
        self.assertTrue(torch.equal(full, sliding))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_enable_gqa_matches_materialized_repeat(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        q = torch.randn(1, 8, 17, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 17, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 17, 32, device=device, dtype=torch.bfloat16)
        mask = torch.ones(1, 1, 17, 17, device=device, dtype=torch.bool)
        mask[
            ..., torch.triu(torch.ones(17, 17, device=device, dtype=torch.bool), 1)
        ] = False
        groups = q.shape[1] // k.shape[1]
        k_repeat = k[:, :, None].expand(-1, -1, groups, -1, -1).reshape_as(q)
        v_repeat = v[:, :, None].expand(-1, -1, groups, -1, -1).reshape_as(q)
        ref = F.scaled_dot_product_attention(
            q, k_repeat, v_repeat, attn_mask=mask, dropout_p=0.0
        )
        got = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, enable_gqa=True
        )
        self.assertTrue(torch.equal(ref.view(torch.int16), got.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
