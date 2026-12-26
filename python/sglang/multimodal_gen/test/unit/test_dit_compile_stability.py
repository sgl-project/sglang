"""A compiled DiT stays one graph and compiles once: the QK-norm/RoPE fallback
finds its RotaryEmbedding already built, and the DiT input has standard strides."""

import unittest

import torch

from sglang.multimodal_gen.runtime.layers import layernorm
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    _with_standard_strides,
)
from sglang.test.test_utils import CustomTestCase


class TestQKNormRopeEmbeddingIsPrebuilt(CustomTestCase):
    def test_common_head_dims_are_built_at_import(self):
        for key in ((64, False), (64, True), (128, False), (128, True)):
            self.assertIn(key, layernorm._QK_NORM_ROPE_DICT)

    def test_lookup_returns_the_prebuilt_module(self):
        built = layernorm._QK_NORM_ROPE_DICT[(128, False)]
        self.assertIs(layernorm._qk_norm_rope_emb(128, False), built)


class TestStandardStrides(CustomTestCase):
    def test_standard_tensor_is_returned_as_is(self):
        x = torch.randn(1, 512, 128)
        self.assertIs(_with_standard_strides(x), x)

    def test_shard_view_is_copied_to_standard_strides(self):
        full = torch.randn(1, 4096, 128)
        shard = full[:, 512:1024]  # a rank's sequence shard, as the warmup passes it
        self.assertTrue(shard.is_contiguous())  # size-1 batch: strides are ignored
        self.assertNotEqual(shard.stride(), (512 * 128, 128, 1))

        out = _with_standard_strides(shard)

        self.assertEqual(out.stride(), (512 * 128, 128, 1))
        self.assertTrue(torch.equal(out, shard))

    def test_non_tensor_passes_through(self):
        self.assertIsNone(_with_standard_strides(None))


if __name__ == "__main__":
    unittest.main()
