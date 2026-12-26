"""MXFP4 exclusions must allow BF16 embeddings and output heads to construct."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization import mxfp4
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMxfp4EmbeddingConfig(CustomTestCase):
    def test_excluded_embedding_weights_remain_bf16(self):
        """Explicit exclusions construct BF16 weights; unlisted layers still fail."""
        with (
            patch.object(mxfp4, "_is_hip", False),
            patch.object(mxfp4, "_is_sail", False),
            patch(
                "sglang.srt.layers.vocab_parallel_embedding._is_cpu_amx_available",
                False,
            ),
        ):
            config = mxfp4.Mxfp4Config(
                ignored_layers=["lm_head", "model.embed_tokens"],
                is_checkpoint_mxfp4_serialized=True,
            )
            for layer_type, prefix in (
                (ParallelLMHead, "lm_head"),
                (VocabParallelEmbedding, "model.embed_tokens"),
            ):
                with self.subTest(layer_type=layer_type.__name__):
                    layer = layer_type(
                        128,
                        32,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        prefix=prefix,
                        enable_tp=False,
                    )
                    self.assertIsInstance(
                        layer.quant_method, UnquantizedEmbeddingMethod
                    )
                    self.assertEqual(layer.weight.dtype, torch.bfloat16)
                    self.assertEqual(tuple(layer.weight.shape), (128, 32))
                    with self.assertRaises(NotImplementedError):
                        layer_type(
                            128,
                            32,
                            quant_config=config,
                            prefix="unlisted",
                            enable_tp=False,
                        )


if __name__ == "__main__":
    unittest.main()
