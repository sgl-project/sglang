import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd")


class TestPoolerNormalize(CustomTestCase):
    """Regression test: Pooler must normalize half-precision embeddings in
    float32 so the result is unit length.

    Normalizing in the model dtype (bf16/fp16) leaves the pooled embedding
    measurably off unit length (norms ~0.997-1.003 in bf16), which silently
    skews dot-product indexes that assume unit vectors. See #60159.
    """

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def _pooled(self, dtype):
        torch.manual_seed(0)
        n, dim = 8, 1024
        hidden = torch.randn(n, dim, dtype=dtype, device="cuda")
        forward_batch = SimpleNamespace(
            extend_seq_lens=torch.ones(n, dtype=torch.long), dimensions=None
        )
        with mock.patch(
            "sglang.srt.layers.pooler._disable_normalize_embedding",
            return_value=False,
        ):
            pooler = Pooler(PoolingType.LAST, normalize=True)
        return pooler.forward(hidden, forward_batch).embeddings

    def _assert_unit_length(self, emb):
        self.assertEqual(emb.dtype, torch.float32)
        lengths = emb.float().norm(dim=-1)
        self.assertTrue(
            torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5),
            f"not unit length: min={lengths.min().item():.5f} "
            f"max={lengths.max().item():.5f}",
        )

    def test_bf16_unit_length(self):
        self._assert_unit_length(self._pooled(torch.bfloat16))

    def test_fp16_unit_length(self):
        self._assert_unit_length(self._pooled(torch.float16))

    def test_fp32_unchanged(self):
        self._assert_unit_length(self._pooled(torch.float32))
