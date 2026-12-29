import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.ple_state_pool import SHORT_CONV_PART, ShortConvPool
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
        num_reqs, num_tokens = len(lengths), sum(lengths)
        x = torch.randn(num_tokens, channels)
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
        conv_state = pool.layer_cache(0)
        initial_conv_state = conv_state.normal_().clone()
        token_to_kv_pool = SimpleNamespace(layer_transfer_counter=None)
        token_to_kv_pool.layer_router = KVLayerRouter.from_layer_maps(
            token_to_kv_pool, []
        )
        token_to_kv_pool.layer_router.bind_part(
            sub_pool="mamba",
            part=SHORT_CONV_PART,
            view=pool,
            indices=pool.layer_map,
        )
        # The first request uses slot 2 and saves a prefix in slot 4.
        # A request shorter than 9 tokens must keep part of its old history.
        state_indices = [2, 3, 1]
        state_slots = ForwardStateSlots(working=torch.tensor(state_indices))
        track_indices = torch.tensor([4, 0, 0])
        backend = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(),
            token_to_kv_pool=token_to_kv_pool,
            forward_state_slots=lambda *_: state_slots,
            linear_attn_backend=SimpleNamespace(state_tracking_indices=track_indices),
        )
        forward_batch = ForwardBatch(
            forward_mode=mode,
            batch_size=num_reqs,
            input_ids=torch.arange(num_tokens),
            req_pool_indices=torch.tensor([1, 2, 3]),
            seq_lens=torch.tensor(lengths),
            seq_lens_sum=num_tokens,
            out_cache_loc=torch.arange(1, num_tokens + 1),
            extend_seq_lens=torch.tensor(lengths),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=torch.zeros_like(track_indices),
            mamba_track_indices=track_indices,
            mamba_track_mask=track_indices.ne(0),
            mamba_track_seqlens=torch.tensor([128, 0, 0]),
        )

        original_conv1d = F.conv1d

        def bounded_conv1d(conv_input, *args, **kwargs):
            # Allow the real tokens plus one history per request.
            self.assertLessEqual(
                conv_input.numel(), x.numel() + num_reqs * state_len * channels
            )
            conv_output = original_conv1d(conv_input, *args, **kwargs)
            if len(set(lengths)) == 1:
                # Equal lengths need no extra windows between requests.
                self.assertEqual(conv_output.numel(), x.numel())
            return conv_output

        with (
            forward_context(ForwardContext(attn_backend=backend)),
            patch(
                "sglang.srt.model_executor.forward_batch_info.mamba_cache_chunk_size",
                return_value=128,
            ),
            patch.object(F, "conv1d", bounded_conv1d),
        ):
            batch = qwen4_exp._prepare_ple_batch(
                forward_batch.input_ids,
                forward_batch,
                ngram_size=None,
                ngram_eos_token_id=None,
            )
            output = qwen4_exp.Qwen4ExpPLELayer._short_conv(
                layer, x, forward_batch, batch
            )

        # Compare with separate convolutions, one per nonempty request.
        for state_index, req_x, req_output in zip(
            state_indices, x.split(lengths), output.split(lengths)
        ):
            if req_x.shape[0] == 0:
                torch.testing.assert_close(
                    conv_state[state_index], initial_conv_state[state_index]
                )
                continue
            req_conv_input = torch.cat(
                [initial_conv_state[state_index], req_x.t()], dim=1
            )
            expected_conv_output = F.conv1d(
                req_conv_input, weight, dilation=dilation, groups=channels
            )
            torch.testing.assert_close(req_output, F.silu(expected_conv_output.t()))
            torch.testing.assert_close(
                conv_state[state_index], req_conv_input[:, -state_len:]
            )
            if state_index == 2:
                torch.testing.assert_close(
                    conv_state[4], req_conv_input[:, 128 : 128 + state_len]
                )


if __name__ == "__main__":
    unittest.main()
