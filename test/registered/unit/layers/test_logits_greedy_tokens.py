"""Greedy next-token ids instead of logits - CPU only.

A forward whose spec input sets ``greedy_tokens_only`` gets
``LogitsProcessorOutput.next_token_ids`` (the argmax of the logits it would
otherwise return) and ``next_token_logits=None``. One rank takes the argmax of
its own vocabulary; tensor-parallel ranks reduce their shards to (max, index)
pairs and gather only those (``deferred_argmax``). Where the logits are not a
plain vocab-parallel split the processor returns logits as usual.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import logits_processor as logits_mod
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _VerifyInput(SpecInput):
    def __init__(self, greedy: bool):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        self.greedy_tokens_only = greedy


def _head(valid: int, padded: int = 0, **attrs):
    """An LM head stand-in: ``valid`` vocabulary columns in its shard."""
    return SimpleNamespace(
        weight=None,
        shard_indices=SimpleNamespace(
            num_org_elements=valid, num_added_elements_padded=padded
        ),
        **attrs,
    )


def _processor(shard_logits, *, tp_gather=False, **flags):
    """A LogitsProcessor stand-in whose LM head returns ``shard_logits``."""
    processor = SimpleNamespace(
        do_tensor_parallel_all_gather=tp_gather,
        do_tensor_parallel_all_gather_dp_attn=flags.get("dp_attn", False),
        use_attn_tp_group=flags.get("attn_tp", False),
        use_tp_lm_head_all_to_all=flags.get("all_to_all", False),
        final_logit_softcapping=flags.get("softcap", None),
        logit_scale=flags.get("logit_scale", None),
        _compute_lm_head=lambda hidden_states, lm_head: shard_logits.clone(),
        deferred_argmax=mock.MagicMock(return_value=torch.tensor([7, 7])),
    )
    processor.greedy_tokens = lambda head: LogitsProcessor._get_greedy_tokens(
        processor, None, head
    )
    return processor


@contextlib.contextmanager
def _no_forward_context():
    forward = mock.MagicMock()
    forward.scoped.side_effect = lambda **kw: contextlib.nullcontext()
    with mock.patch.object(logits_mod, "get_forward", return_value=forward):
        yield


class TestGreedyTokenIds(CustomTestCase):
    def test_one_rank_takes_the_argmax_of_its_vocabulary(self):
        torch.manual_seed(0)
        logits = torch.randn(5, 37)
        # Columns past the vocabulary (shard padding) never win.
        padded = torch.cat([logits, torch.full((5, 3), 1e9)], dim=-1)
        with _no_forward_context():
            ids = _processor(padded).greedy_tokens(_head(37))
        self.assertEqual(ids.dtype, torch.int64)
        torch.testing.assert_close(ids, torch.argmax(logits, dim=-1))

    def test_ties_pick_the_lowest_id(self):
        logits = torch.zeros(2, 12)
        logits[0, [2, 9]] = 5.0
        logits[1, [7, 11]] = 5.0
        with _no_forward_context():
            ids = _processor(logits).greedy_tokens(_head(12))
        self.assertEqual(ids.tolist(), [2, 7])

    def test_logit_scale_is_applied(self):
        logits = torch.tensor([[1.0, 3.0, 2.0]])
        with _no_forward_context():
            ids = _processor(logits, logit_scale=-1.0).greedy_tokens(_head(3))
        self.assertEqual(ids.tolist(), [0])

    def test_tensor_parallel_ranks_gather_row_maxima_only(self):
        logits = torch.tensor([[1.0, 3.0, 2.0], [0.0, 0.0, 4.0]])
        processor = _processor(logits, tp_gather=True, logit_scale=2.0)
        with _no_forward_context():
            ids = processor.greedy_tokens(_head(3))
        self.assertIs(ids, processor.deferred_argmax.return_value)
        (shard,) = processor.deferred_argmax.call_args.args
        torch.testing.assert_close(shard, logits * 2.0)

    def test_declines_logits_that_are_not_plain_shards(self):
        logits = torch.zeros(1, 3)
        with _no_forward_context():
            for flags in (
                {"dp_attn": True},
                {"attn_tp": True},
                {"all_to_all": True},
                {"softcap": 30.0},
            ):
                with self.subTest(flags=flags):
                    processor = _processor(logits, tp_gather=True, **flags)
                    self.assertIsNone(processor.greedy_tokens(_head(3)))
                    processor.deferred_argmax.assert_not_called()
            # An added vocabulary sits after the shard padding, a head without
            # shard indices or a weight is not a plain vocab-parallel embedding.
            self.assertIsNone(_processor(logits).greedy_tokens(_head(3, padded=2)))
            self.assertIsNone(
                _processor(logits).greedy_tokens(SimpleNamespace(weight=None))
            )
            head = _head(3)
            del head.weight
            self.assertIsNone(_processor(logits).greedy_tokens(head))


def _forward(processor, metadata, hidden_states, lm_head):
    with mock.patch.object(
        logits_mod.layernorm_sp,
        "maybe_exit_gather",
        side_effect=lambda hidden_states, hidden_states_before_norm, **kw: (
            hidden_states,
            hidden_states_before_norm,
        ),
    ):
        return LogitsProcessor.forward(
            processor, None, hidden_states, lm_head, metadata
        )


class TestForwardReturnsTokenIds(CustomTestCase):
    def _processor(self, ids, sample_indices=None):
        processor = SimpleNamespace(
            expected_aux_hidden_states=None, beam_trie_output_head=None
        )
        processor._get_pruned_states = lambda hs, before_norm, aux, metadata: (
            hs,
            None,
            None,
            sample_indices,
            None,
            [],
        )
        processor._get_hidden_states_to_store = lambda *args: "stored"
        processor._get_last_hidden_states_to_store = lambda *args: None
        processor._verify_vocab_shard = lambda lm_head, metadata: None
        processor._get_logits = mock.MagicMock(return_value=torch.zeros(3, 5))
        processor._get_greedy_tokens = mock.MagicMock(return_value=ids)
        return processor

    def test_greedy_input_gets_ids_and_no_logits(self):
        ids = torch.tensor([4, 0, 2])
        processor = self._processor(ids)
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.TARGET_VERIFY, greedy_tokens_only=True
        )
        out = _forward(processor, metadata, torch.randn(3, 4), object())
        processor._get_logits.assert_not_called()
        self.assertIs(out.next_token_ids, ids)
        self.assertIsNone(out.next_token_logits)
        self.assertEqual(out.hidden_states, "stored")

    def test_other_forwards_and_declined_ids_get_logits(self):
        for greedy, ids in ((False, torch.tensor([1, 1, 1])), (True, None)):
            with self.subTest(greedy=greedy):
                processor = self._processor(ids)
                metadata = LogitsMetadata(
                    forward_mode=ForwardMode.TARGET_VERIFY, greedy_tokens_only=greedy
                )
                out = _forward(processor, metadata, torch.randn(3, 4), object())
                processor._get_logits.assert_called_once()
                self.assertIsNone(out.next_token_ids)
                self.assertIs(out.next_token_logits, processor._get_logits.return_value)
                if not greedy:
                    processor._get_greedy_tokens.assert_not_called()

    def test_a_forward_that_samples_some_rows_gets_logits(self):
        """Greedy ids cover a forward whose every row is sampled; one that
        prunes rows (sample_indices) keeps the logits path."""
        processor = self._processor(torch.tensor([1]), sample_indices=torch.tensor([2]))
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.TARGET_VERIFY, greedy_tokens_only=True
        )
        out = _forward(processor, metadata, torch.randn(3, 4), object())
        processor._get_greedy_tokens.assert_not_called()
        self.assertIsNone(out.next_token_ids)
        self.assertEqual(tuple(out.next_token_logits.shape), (1, 5))

    def test_metadata_reads_the_spec_input_flag(self):
        for spec_info, expected in (
            (_VerifyInput(True), True),
            (_VerifyInput(False), False),
            (None, False),
            # Only a real True counts: a mocked spec input's attribute is truthy.
            (mock.MagicMock(), False),
        ):
            with self.subTest(spec_info=spec_info):
                batch = mock.MagicMock(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    _original_forward_mode=None,
                    return_logprob=False,
                    beam=None,
                    spec_info=spec_info,
                )
                metadata = LogitsMetadata.from_forward_batch(batch)
                self.assertIs(metadata.greedy_tokens_only, expected)

    def test_output_defaults_to_no_ids(self):
        self.assertIsNone(LogitsProcessorOutput(next_token_logits=None).next_token_ids)

    def test_spec_input_flag_defaults_off(self):
        self.assertFalse(SpecInput.greedy_tokens_only)
        self.assertTrue(_VerifyInput(True).greedy_tokens_only)


if __name__ == "__main__":
    unittest.main()
