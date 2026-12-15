"""ModernBERT local attention on packed batches, against an explicit band mask."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.models.modernbert import ModernBertSelfAttention
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")

NUM_HEADS = 12
HEAD_DIM = 64
WINDOW = 64


class TestModernBertLocalAttention(CustomTestCase):
    def _reference(self, q, k, v, seq_lens):
        """fp32 attention over the whole pack: same sequence and within the window."""
        seq_ids = torch.repeat_interleave(
            torch.arange(len(seq_lens)), torch.tensor(seq_lens)
        ).to(q.device)
        positions = torch.arange(q.shape[0], device=q.device)
        mask = (seq_ids[:, None] == seq_ids[None]) & (
            (positions[:, None] - positions[None]).abs() <= WINDOW
        )
        q, k, v = (x.float().transpose(0, 1)[None] for x in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(
            0, 1
        )

    def test_packed_batch_matches_band_mask(self):
        """Neighbouring sequences must not leak into each other, and the window
        must reach exactly WINDOW tokens on both sides. The one-call kernel has to
        serve the batch: the per-sequence fallback gives the same values."""
        attention = ModernBertSelfAttention.__new__(ModernBertSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.num_heads = attention.num_kv_heads = NUM_HEADS
        attention.head_dim = HEAD_DIM
        attention.scaling = HEAD_DIM**-0.5
        attention.local_attention_window = WINDOW

        # 65 is the longest sequence the window covers entirely.
        seq_lens = [1, 65, 66, 300, 2, 129, 517]
        batch = SimpleNamespace(extend_seq_lens_cpu=seq_lens)
        for dtype, tolerance in ((torch.float16, 5e-3), (torch.bfloat16, 3e-2)):
            with self.subTest(dtype=dtype):
                generator = torch.Generator("cuda").manual_seed(0)
                q, k, v = (
                    torch.randn(
                        sum(seq_lens),
                        NUM_HEADS,
                        HEAD_DIM,
                        device="cuda",
                        dtype=dtype,
                        generator=generator,
                    )
                    for _ in range(3)
                )
                with patch.object(
                    F,
                    "scaled_dot_product_attention",
                    side_effect=AssertionError("fell back to one call per sequence"),
                ):
                    output = attention._forward_local_attention(q, k, v, batch)
                torch.testing.assert_close(
                    output.view(-1, NUM_HEADS, HEAD_DIM).float(),
                    self._reference(q, k, v, seq_lens),
                    atol=tolerance,
                    rtol=0,
                )


if __name__ == "__main__":
    unittest.main()
