from unittest.mock import Mock

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMLPSyncHiddenStates(CustomTestCase):
    def _round_trip(self, source):
        spec = EagleDraftInput(hidden_states=source)
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=torch.arange(5),
            positions=torch.arange(5),
            req_pool_indices=torch.arange(2),
            seq_lens=torch.ones(2, dtype=torch.int64),
            out_cache_loc=torch.arange(5),
            seq_lens_sum=5,
            spec_info=spec,
        )
        batch._original_batch_size = 2
        batch._original_num_tokens = 5
        runner = Mock()
        runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
        runner.attn_backend.get_cuda_graph_seq_len_fill_value.return_value = 1
        batch._pad_inputs_to_size(runner, num_tokens=8, bs=3)
        self.assertIs(batch.hidden_states_backup, source)
        padded = spec.hidden_states
        output = LogitsProcessorOutput(
            next_token_logits=torch.ones(8, 7), hidden_states=padded
        )
        batch.post_forward_mlp_sync_batch(output)
        self.assertIs(spec.hidden_states, source)
        self.assertEqual(output.next_token_logits.shape, (5, 7))
        return padded, output.hidden_states

    def test_split_captures_keep_order_values_and_rows(self):
        captures = (
            torch.arange(15).reshape(5, 3),
            torch.arange(10).reshape(5, 2).float(),
        )
        for kind in (tuple, list):
            with self.subTest(kind=kind):
                source = kind(captures)
                padded, trimmed = self._round_trip(source)
                self.assertIs(type(padded), kind)
                self.assertIs(type(trimmed), kind)
                self.assertEqual(len(trimmed), 2)
                for original, wide, narrow in zip(
                    captures, padded, trimmed, strict=True
                ):
                    torch.testing.assert_close(
                        wide,
                        torch.cat((original, original.new_zeros(3, original.shape[1]))),
                    )
                    torch.testing.assert_close(narrow, original)

    def test_tensor_and_absent_captures_keep_existing_behavior(self):
        source = torch.arange(15).reshape(5, 3)
        padded, trimmed = self._round_trip(source)
        torch.testing.assert_close(padded, torch.cat((source, source.new_zeros(3, 3))))
        torch.testing.assert_close(trimmed, source)
        padded, trimmed = self._round_trip(None)
        self.assertIsNone(padded)
        self.assertIsNone(trimmed)


if __name__ == "__main__":
    import unittest

    unittest.main()
