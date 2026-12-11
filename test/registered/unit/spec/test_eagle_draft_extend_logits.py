import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models.deepseek_v2 import (
    _compute_draft_extend_select_index,
    _prune_draft_extend_rows,
)
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEagleDraftExtendLogitsPruning(unittest.TestCase):
    def setUp(self):
        self.hidden_states = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        self.select_index = torch.tensor([2, 4], dtype=torch.int64)

    def _metadata(self, capture_hidden_mode=CaptureHiddenMode.LAST):
        return LogitsMetadata(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            capture_hidden_mode=capture_hidden_mode,
            draft_extend_select_index=self.select_index,
        )

    def _stored_hidden_states(
        self,
        *,
        hidden_states_before_norm=None,
        aux_hidden_states=None,
        capture_hidden_mode=CaptureHiddenMode.LAST,
    ):
        metadata = self._metadata(capture_hidden_mode)
        (
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            _,
            _,
        ) = LogitsProcessor._get_pruned_states(
            None,
            self.hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            metadata,
        )
        return LogitsProcessor._get_hidden_states_to_store(
            None,
            self.hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            metadata,
        )

    def test_last_hidden_states_use_selected_rows(self):
        actual = self._stored_hidden_states()
        torch.testing.assert_close(actual, self.hidden_states[self.select_index])

    def test_last_pre_norm_hidden_states_use_selected_rows(self):
        hidden_states_before_norm = self.hidden_states + 100
        actual = self._stored_hidden_states(
            hidden_states_before_norm=hidden_states_before_norm
        )
        torch.testing.assert_close(actual, hidden_states_before_norm[self.select_index])

    def test_last_aux_hidden_states_use_selected_rows(self):
        aux_hidden_states = [self.hidden_states + 100, self.hidden_states + 200]
        actual = self._stored_hidden_states(aux_hidden_states=aux_hidden_states)
        expected = pack_aux_hidden_states(
            [hidden[self.select_index] for hidden in aux_hidden_states]
        )
        torch.testing.assert_close(actual, expected)

    def test_last_packed_aux_hidden_states_use_selected_rows(self):
        aux_hidden_states = torch.cat(
            [self.hidden_states + 100, self.hidden_states + 200], dim=-1
        )
        actual = self._stored_hidden_states(aux_hidden_states=aux_hidden_states)
        torch.testing.assert_close(actual, aux_hidden_states[self.select_index])

    def test_full_hidden_capture_stays_unpruned(self):
        aux_hidden_states = [self.hidden_states + 100, self.hidden_states + 200]
        actual = self._stored_hidden_states(
            aux_hidden_states=aux_hidden_states,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        torch.testing.assert_close(actual, pack_aux_hidden_states(aux_hidden_states))

    def test_pre_pruned_draft_extend_rows_skip_reindexing(self):
        pruned_in = self.hidden_states[self.select_index]
        pre_norm_in = pruned_in + 100
        pruned_states, pruned_before_norm, _, _, _, _ = (
            LogitsProcessor._get_pruned_states(
                None, pruned_in, pre_norm_in, None, self._metadata()
            )
        )
        torch.testing.assert_close(pruned_states, pruned_in)
        torch.testing.assert_close(pruned_before_norm, pre_norm_in)

    def test_extend_without_logprob_selects_sequence_last_tokens(self):
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            extend_return_logprob=False,
            extend_seq_lens=torch.tensor([3, 3], dtype=torch.int64),
        )
        pruned_states, _, _, _, _, _ = LogitsProcessor._get_pruned_states(
            None, self.hidden_states, None, None, metadata
        )
        torch.testing.assert_close(pruned_states, self.hidden_states[[2, 5]])


class TestNextNDraftExtendRowSelect(CustomTestCase):
    def _make_batch(
        self,
        *,
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        capture_hidden_mode=CaptureHiddenMode.LAST,
        return_logprob=False,
        select_index=None,
        extend_seq_lens=None,
        residual=None,
    ):
        return SimpleNamespace(
            forward_mode=forward_mode,
            capture_hidden_mode=capture_hidden_mode,
            return_logprob=return_logprob,
            spec_info=EagleDraftExtendInput(select_index=select_index),
            extend_seq_lens=extend_seq_lens,
            residual_stream=ResidualStream(residual=residual),
        )

    @contextmanager
    def _patch_ctx(self, *, dp_attn=False, sp_active=False, input_scattered=False):
        with (
            patch(
                "sglang.srt.models.deepseek_v2.is_dp_attention_enabled",
                return_value=dp_attn,
            ),
            patch(
                "sglang.srt.models.deepseek_v2.get_forward",
                return_value=SimpleNamespace(sp_active=sp_active),
            ),
            patch(
                "sglang.srt.models.deepseek_v2.get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=input_scattered),
            ),
        ):
            yield

    def test_prunes_tensor_and_residual_in_lockstep(self):
        select_index = torch.tensor([2, 4], dtype=torch.int64)
        hidden = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        residual = hidden + 100
        batch = self._make_batch(select_index=select_index, residual=residual)
        with self._patch_ctx():
            out = _prune_draft_extend_rows(hidden, batch)
        torch.testing.assert_close(out, hidden[select_index])
        torch.testing.assert_close(
            batch.residual_stream.residual, residual[select_index]
        )

    def test_prunes_unreduced_output_struct_and_preserves_metadata(self):
        select_index = torch.tensor([1, 5], dtype=torch.int64)
        partial = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        residual = partial + 50
        sentinel_group = object()
        unreduced = UnreducedOutput(partial=partial, group=sentinel_group)
        batch = self._make_batch(select_index=select_index, residual=residual)
        with self._patch_ctx():
            out = _prune_draft_extend_rows(unreduced, batch)
        self.assertIsInstance(out, UnreducedOutput)
        self.assertIs(out.group, sentinel_group)
        torch.testing.assert_close(out.partial, partial[select_index])
        torch.testing.assert_close(
            batch.residual_stream.residual, residual[select_index]
        )

    def test_rejects_unsafe_or_eager_batches(self):
        sel = torch.tensor([2, 4], dtype=torch.int64)
        ext_lens = torch.tensor([3, 3], dtype=torch.int64)
        for label, batch_kw, ctx_kw in (
            (
                "eager_select_index_none",
                dict(select_index=None, extend_seq_lens=ext_lens),
                {},
            ),
            (
                "full_capture",
                dict(select_index=sel, capture_hidden_mode=CaptureHiddenMode.FULL),
                {},
            ),
            ("return_logprob", dict(select_index=sel, return_logprob=True), {}),
            (
                "extend_mode",
                dict(select_index=sel, forward_mode=ForwardMode.EXTEND),
                {},
            ),
            ("dp_attn", dict(select_index=sel), dict(dp_attn=True)),
            ("sp_active", dict(select_index=sel), dict(sp_active=True)),
            ("input_scattered", dict(select_index=sel), dict(input_scattered=True)),
        ):
            with self.subTest(case=label), self._patch_ctx(**ctx_kw):
                self.assertIsNone(
                    _compute_draft_extend_select_index(self._make_batch(**batch_kw))
                )


if __name__ == "__main__":
    unittest.main()
