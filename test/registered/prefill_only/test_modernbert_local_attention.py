"""ModernBERT local attention on packed batches, against an explicit band mask."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import ModernBertConfig

from sglang.srt.models import modernbert
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")

NUM_HEADS = 12
HEAD_DIM = 64
# ModernBERT-base: a 128-token window, so 64 tokens on each side.
CONFIG = ModernBertConfig(
    hidden_size=NUM_HEADS * HEAD_DIM,
    num_attention_heads=NUM_HEADS,
    num_hidden_layers=2,
    global_attn_every_n_layers=2,
    local_attention=128,
)
WINDOW = 64
# 65 is the longest sequence the window covers entirely.
SEQ_LENS = [1, 65, 66, 300, 2, 129, 517]


def _no_call(name):
    return AssertionError(f"{name} must not be called on this path")


class TestModernBertLocalAttention(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy", tp_size=1), role="test")
        self.addCleanup(reset_context)
        # Layer 1 is local: global_attn_every_n_layers=2 makes layer 0 global.
        self.attention = modernbert.ModernBertSelfAttention(CONFIG, layer_id=1)
        self.assertEqual(self.attention.local_attention_window, WINDOW)

    def _inputs(self, seq_lens, dtype=torch.float16):
        generator = torch.Generator("cuda").manual_seed(0)
        return [
            torch.randn(
                sum(seq_lens),
                NUM_HEADS,
                HEAD_DIM,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            for _ in range(3)
        ]

    def _run(self, q, k, v, seq_lens):
        batch = SimpleNamespace(extend_seq_lens_cpu=seq_lens)
        return self.attention._forward_local_attention(q, k, v, batch)

    def _assert_matches_band_mask(self, output, q, k, v, seq_lens, atol=5e-3):
        """fp32 attention over the whole pack: same sequence and within the window."""
        seq_ids = torch.repeat_interleave(
            torch.arange(len(seq_lens)), torch.tensor(seq_lens)
        ).to(q.device)
        positions = torch.arange(q.shape[0], device=q.device)
        mask = (seq_ids[:, None] == seq_ids[None]) & (
            (positions[:, None] - positions[None]).abs() <= WINDOW
        )
        q, k, v = (x.float().transpose(0, 1)[None] for x in (q, k, v))
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.testing.assert_close(
            output.view(-1, NUM_HEADS, HEAD_DIM).float(),
            expected[0].transpose(0, 1),
            atol=atol,
            rtol=0,
        )

    def test_packed_batch_runs_in_one_varlen_call(self):
        """Neighbouring sequences must not leak into each other, and the window
        must reach exactly WINDOW tokens on both sides. The one-call kernel has to
        serve the batch: the per-sequence fallback gives the same values."""
        for dtype, atol in ((torch.float16, 5e-3), (torch.bfloat16, 3e-2)):
            with self.subTest(dtype=dtype):
                q, k, v = self._inputs(SEQ_LENS, dtype)
                with patch.object(
                    F, "scaled_dot_product_attention", side_effect=_no_call("SDPA")
                ):
                    output = self._run(q, k, v, SEQ_LENS)
                self._assert_matches_band_mask(output, q, k, v, SEQ_LENS, atol)

    def test_falls_back_where_flash_cannot_serve(self):
        """With flash SDPA disabled, or on a GPU older than SM80, varlen_attn would
        raise instead of attending, so the per-sequence loop must serve the batch."""
        unsupported = {
            "flash disabled": lambda: sdpa_kernel(SDPBackend.MATH),
            "SM75": lambda: patch.object(
                torch.cuda, "get_device_capability", return_value=(7, 5)
            ),
        }
        for name, context in unsupported.items():
            with self.subTest(name):
                q, k, v = self._inputs(SEQ_LENS)
                with (
                    context(),
                    patch.object(
                        modernbert, "varlen_attn", side_effect=_no_call("varlen_attn")
                    ),
                ):
                    output = self._run(q, k, v, SEQ_LENS)
                self._assert_matches_band_mask(output, q, k, v, SEQ_LENS)

    def test_empty_batch_keeps_the_output_shape(self):
        q, k, v = self._inputs([])
        with patch.object(
            modernbert, "varlen_attn", side_effect=_no_call("varlen_attn")
        ):
            output = self._run(q, k, v, [])
        self.assertEqual(output.shape, (0, NUM_HEADS * HEAD_DIM))


if __name__ == "__main__":
    unittest.main()
