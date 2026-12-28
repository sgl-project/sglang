import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.mem_cache.ple_state_pool import ShortConvPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuQwen4PLE(CustomTestCase):
    @patch.object(qwen4_exp, "_is_npu", True)
    def test_prefill_short_conv(self):
        """Bound the convolution size and keep each request's own history."""
        for mode, lengths in (
            (ForwardMode.EXTEND, [384, 0, 2]),
            (ForwardMode.MIXED, [384, 1, 1]),
            (ForwardMode.EXTEND, [384, 384, 384]),
        ):
            with self.subTest(mode=mode, lengths=lengths):
                self._check_prefill(mode, lengths)

    def _check_prefill(self, mode, lengths):
        channels, state_len, dilation = 2, 9, 3
        x = torch.randn(sum(lengths), channels)
        weight = torch.randn(channels, 1, 4)
        layer = SimpleNamespace(
            layer_id=0,
            conv_channels=channels,
            short_conv_state_len=state_len,
            short_conv_dilation=dilation,
            conv1d=SimpleNamespace(weight=weight),
        )
        pool = ShortConvPool(
            size=4,
            state_shape=(channels, state_len),
            layer_ids=[0],
            dtype=x.dtype,
            device="cpu",
        )
        state = pool.layer_cache(0)
        before = state.normal_().clone()
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=pool, view_layer_id=0)
        )
        # The first request uses slot 2 and saves a prefix in slot 4.
        # A request shorter than 9 tokens must keep part of its old history.
        working = [2, 3, 1]
        slots = SimpleNamespace(working=torch.tensor(working))
        track = torch.tensor([4, 0, 0])
        backend = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(),
            token_to_kv_pool=SimpleNamespace(layer_router=router),
            forward_state_slots=lambda *_: slots,
            linear_attn_backend=SimpleNamespace(state_tracking_indices=track),
        )
        fb = ForwardBatch(
            forward_mode=mode,
            batch_size=len(lengths),
            input_ids=torch.arange(sum(lengths)),
            req_pool_indices=torch.tensor([1, 2, 3]),
            seq_lens=torch.tensor(lengths),
            seq_lens_sum=sum(lengths),
            out_cache_loc=torch.arange(1, sum(lengths) + 1),
            extend_seq_lens=torch.tensor(lengths),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=torch.zeros_like(track),
            mamba_track_indices=track,
            mamba_track_mask=track.ne(0),
            mamba_track_seqlens=torch.tensor([128, 0, 0]),
        )

        conv1d = F.conv1d

        def bounded_conv1d(inputs, *args, **kwargs):
            # Allow the real tokens plus one history per request.
            self.assertLessEqual(
                inputs.numel(), x.numel() + len(lengths) * state_len * channels
            )
            result = conv1d(inputs, *args, **kwargs)
            if len(set(lengths)) == 1:
                # Equal lengths need no extra windows between requests.
                self.assertEqual(result.numel(), x.numel())
            return result

        with (
            forward_context(ForwardContext(attn_backend=backend)),
            patch(
                "sglang.srt.model_executor.forward_batch_info.mamba_cache_chunk_size",
                return_value=128,
            ),
            patch.object(F, "conv1d", bounded_conv1d),
        ):
            batch = qwen4_exp._prepare_ple_batch(
                fb.input_ids, fb, ngram_size=None, ngram_eos_token_id=None
            )
            output = qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, fb, batch)

        # Compare with separate convolutions, one per nonempty request.
        for slot, tokens, actual in zip(
            working, x.split(lengths), output.split(lengths)
        ):
            if tokens.shape[0] == 0:
                torch.testing.assert_close(state[slot], before[slot])
                continue
            seq = torch.cat([before[slot], tokens.t()], dim=1)
            expected = F.conv1d(seq, weight, dilation=dilation, groups=channels)
            torch.testing.assert_close(actual, F.silu(expected.t()))
            torch.testing.assert_close(state[slot], seq[:, -state_len:])
            if slot == 2:
                torch.testing.assert_close(state[4], seq[:, 128 : 128 + state_len])


if __name__ == "__main__":
    unittest.main()
