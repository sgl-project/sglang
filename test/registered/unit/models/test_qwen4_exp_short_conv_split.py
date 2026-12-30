"""The Qwen4-Exp PLE prefill short conv stays under the int32 element limit."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHANNELS, KERNEL, DILATION = 4, 4, 3
STATE_LEN = (KERNEL - 1) * DILATION


def _build_layer():
    """The real constructor, pinned to one rank without a process group, as in
    test_qwen4_ple_offload.py. This config gives the conv constants above."""
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(
            tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1
        ):
            config = Qwen4ExpTextConfig(
                vocab_size=64,
                hidden_size=2,
                hc_count=2,
                ple_embed_dim=8,
                ngram_size=3,
                heads_per_ngram=2,
                ngram_vocab_size_base=16,
                eos_token_id=1,
            )
            return qwen4_exp.Qwen4ExpPLELayer(
                config, prefix="ple", layer_id=0, ple_layer_index=0
            )
    finally:
        override.restore()


class TestQwen4ExpShortConvSplit(CustomTestCase):
    def test_padded_prefill_conv_is_split_under_the_limit(self):
        # One long request among short ones: the padded conv input is
        # 4 rows x 4 channels x (37 + 9) = 736 elements.
        lengths = [37, 1, 3, 2]
        layer = _build_layer()
        self.assertEqual(
            (
                layer.conv_channels,
                layer.short_conv_dilation,
                layer.short_conv_state_len,
                tuple(layer.conv1d.weight.shape),
            ),
            (CHANNELS, DILATION, STATE_LEN, (CHANNELS, 1, KERNEL)),
        )
        # Small integers keep every sum exact, so split and unsplit results match.
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            layer.conv1d.weight.copy_(
                torch.randint(-2, 3, layer.conv1d.weight.shape, generator=gen)
            )
        x = torch.randint(-3, 4, (sum(lengths), CHANNELS), generator=gen).float()
        initial_state = torch.randint(
            -3, 4, (len(lengths) + 1, CHANNELS, STATE_LEN), generator=gen
        ).float()

        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            _original_forward_mode=None,
            tbo_parent_token_range=None,
            spec_algorithm=None,
            spec_info=None,
            out_cache_loc=None,
            global_num_token_non_padded_cpu=None,
            extend_seq_lens=torch.tensor(lengths),
            extend_seq_lens_cpu=lengths,
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        # Request i uses state slot i + 1; slot 0 is the pools' dummy slot.
        attn_backend = SimpleNamespace(
            forward_state_slots=lambda count, _: SimpleNamespace(
                working=torch.arange(1, count + 1)
            )
        )

        def run(limit):
            state = initial_state.clone()
            short_conv = SimpleNamespace(
                view=SimpleNamespace(layer_cache=lambda view_layer_id: state),
                view_layer_id=0,
            )
            kv_pool = SimpleNamespace(
                layer_router=SimpleNamespace(read=lambda layer_id, part: short_conv)
            )
            inputs = []
            padded = []
            padded_freed = []
            real_conv1d = F.conv1d
            real_cat = torch.cat

            def cat(tensors, *args, **kwargs):
                # _short_conv passes the padded batch to torch.cat as a transposed view.
                padded.extend(
                    weakref.ref(t._base) for t in tensors if t._base is not None
                )
                return real_cat(tensors, *args, **kwargs)

            def conv1d(conv_input, *args, **kwargs):
                inputs.append(conv_input.numel())
                padded_freed.append(bool(padded) and all(r() is None for r in padded))
                return real_conv1d(conv_input, *args, **kwargs)

            with (
                patch.object(qwen4_exp, "get_req_to_token_pool", return_value=Mock()),
                patch.object(qwen4_exp, "get_token_to_kv_pool", return_value=kv_pool),
                patch.object(qwen4_exp, "get_attn_backend", return_value=attn_backend),
                patch.object(qwen4_exp, "_SHORT_CONV_MAX_NUMEL", limit, create=True),
                patch.object(qwen4_exp.F, "conv1d", conv1d),
            ):
                batch = qwen4_exp._prepare_ple_batch(
                    torch.zeros(sum(lengths), dtype=torch.long),
                    forward_batch,
                    ngram_size=None,
                    ngram_eos_token_id=None,
                )
                with patch.object(qwen4_exp.torch, "cat", cat):
                    output = layer._short_conv(x, forward_batch, batch)
            return output, inputs, padded_freed

        expected_output, inputs, padded_freed = run(2**31 - 1)
        self.assertEqual(inputs, [len(lengths) * CHANNELS * (max(lengths) + STATE_LEN)])
        with self.subTest(limit=2**31 - 1):
            # The conv input holds a copy of the padded batch, so it is freed first.
            self.assertEqual(padded_freed, [True])
        # 200 splits by rows; 100 also splits each row's columns.
        for limit in (200, 100):
            with self.subTest(limit=limit):
                output, inputs, padded_freed = run(limit)
                self.assertGreater(len(inputs), 1)
                self.assertLess(max(inputs), limit)
                self.assertTrue(torch.equal(output, expected_output))
                self.assertEqual(padded_freed, [True] * len(inputs))


if __name__ == "__main__":
    unittest.main()
