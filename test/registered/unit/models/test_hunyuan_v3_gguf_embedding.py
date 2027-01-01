"""Regression: HYV3 embeddings must receive the active quantization config."""

import unittest

from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from sglang.srt.models import hunyuan_v3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeDecoderLayer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class TestHyV3GGUFEmbedding(CustomTestCase):
    def test_embed_tokens_receives_quant_config(self):
        quant_config = object()
        config = SimpleNamespace(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=1,
            rms_norm_eps=1e-5,
        )
        with (
            patch.object(hunyuan_v3, "VocabParallelEmbedding") as embed,
            patch.object(hunyuan_v3, "HYV3DecoderLayer", _FakeDecoderLayer),
            patch.object(hunyuan_v3, "RMSNorm"),
            patch.object(hunyuan_v3, "get_stream", return_value=None),
            patch.object(hunyuan_v3, "is_cuda", return_value=False),
        ):
            hunyuan_v3.HYV3Model(config, quant_config=quant_config)
        self.assertIs(embed.call_args.kwargs["quant_config"], quant_config)


if __name__ == "__main__":
    unittest.main()
