"""CPU regressions for explicit CP batch fields and model capabilities."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as prefill
from sglang.srt.layers.cp.bcg.bcg import execute_prefill_cp_bcg
from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_interfaces import (
    CPBoundedTailLogits,
    CPOutputPostprocessing,
    DecoderTailGraphCapture,
    LanguageModelInputPreparation,
    ModelForwardPreparation,
    prepare_language_model_inputs,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.models.deepseek_v4_replay_tail import _unpadded_batch
from sglang.srt.models.nano_nemotron_vl import NemotronH_Omni_Reasoning_V3
from sglang.srt.models.nemotron_h import NemotronHForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MODEL = "sglang.srt.models.deepseek_v4"
BCG = "sglang.srt.layers.cp.bcg.bcg"


class _PreparedModel(NS, LanguageModelInputPreparation):
    pass


class _ForwardPreparedModel(NS, ModelForwardPreparation):
    def prepare_for_forward(self, forward_batch):
        self.prepare(forward_batch)


class _TailModel(NS, CPBoundedTailLogits):
    prepare_cp_logits_inputs = DeepseekV4ForCausalLM.prepare_cp_logits_inputs


def make_batch():
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.arange(6),
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([6]),
        out_cache_loc=torch.arange(6),
        seq_lens_sum=6,
        positions=torch.arange(6),
        extend_seq_lens=torch.tensor([6]),
        extend_seq_lens_cpu=[6],
        extend_prefix_lens_cpu=[0],
        dp_padding_mode=NS(is_max_len=lambda: True),
    )


class TestCPModelInterfaces(CustomTestCase):
    def test_declared_preparation_runs_and_propagates_failures(self):
        batch = make_batch()
        normalized = batch.input_ids + 100
        embeds = torch.ones(6, 2)
        model = _PreparedModel(
            prepare_language_model_inputs=Mock(return_value=(normalized, embeds))
        )
        ids, prepared = prepare_language_model_inputs(model, batch.input_ids, batch)
        self.assertIs(ids, normalized)
        self.assertIs(prepared, embeds)
        model.prepare_language_model_inputs.assert_called_once_with(
            batch.input_ids, batch, None
        )
        model.prepare_language_model_inputs.side_effect = ValueError("vision failed")
        with self.assertRaisesRegex(ValueError, "vision failed"):
            prepare_language_model_inputs(model, batch.input_ids, batch)

    def test_undeclared_forward_preparation_is_not_called(self):
        batch = make_batch()
        model = NS(prepare_for_forward=Mock(side_effect=AssertionError("unowned hook")))
        runner = prefill.PrefillCudaGraphRunner.__new__(prefill.PrefillCudaGraphRunner)
        runner.model_runner = NS(model=model)
        original = batch.input_ids.clone()
        runner._prepare_model_for_capture_batch(batch)
        torch.testing.assert_close(batch.input_ids, original)
        model.prepare_for_forward.assert_not_called()

    def test_declared_forward_preparation_runs_for_capture_and_propagates_errors(self):
        batch = make_batch()
        runner = prefill.PrefillCudaGraphRunner.__new__(prefill.PrefillCudaGraphRunner)
        model = _ForwardPreparedModel(prepare=lambda fb: fb.input_ids.add_(10))
        runner.model_runner = NS(model=model)
        runner._prepare_model_for_capture_batch(batch)
        torch.testing.assert_close(batch.input_ids, torch.arange(6) + 10)
        model.prepare = Mock(side_effect=ValueError("preparation failed"))
        with self.assertRaisesRegex(ValueError, "preparation failed"):
            runner._prepare_model_for_capture_batch(batch)

    def test_registered_model_hooks_keep_their_declared_capabilities(self):
        # Dropping an opt-in silently loses preparation or CP output handling.
        for model, capability in (
            (NemotronHForCausalLM, ModelForwardPreparation),
            (NemotronH_Omni_Reasoning_V3, ModelForwardPreparation),
            (DeepseekV4ForCausalLM, CPOutputPostprocessing),
            (DeepseekV4ForCausalLM, DecoderTailGraphCapture),
        ):
            with self.subTest(model=model.__name__, capability=capability.__name__):
                self.assertTrue(issubclass(model, capability))

    def test_tail_batch_view_separates_request_rows_from_token_rows(self):
        for has_cpu_lengths in (False, True):
            with self.subTest(cpu_lengths=has_cpu_lengths):
                batch = make_batch()
                batch.batch_size = 4
                batch.extend_seq_lens_cpu = [2, 1]
                batch.req_pool_indices = torch.tensor([11, 12, 0, 0])
                batch.seq_lens = torch.tensor([7, 9, 0, 0])
                batch.seq_lens_cpu = batch.seq_lens.clone() if has_cpu_lengths else None
                batch.extend_seq_lens = torch.tensor([2, 1, 0, 0])
                batch.extend_prefix_lens = torch.tensor([5, 8, 0, 0])
                batch.extend_start_loc = torch.tensor([0, 2, 0, 0])
                view = _unpadded_batch(batch)
                self.assertEqual(view.batch_size, 2)
                torch.testing.assert_close(
                    view.req_pool_indices, torch.tensor([11, 12])
                )
                torch.testing.assert_close(view.seq_lens, torch.tensor([7, 9]))
                torch.testing.assert_close(view.extend_seq_lens, torch.tensor([2, 1]))
                torch.testing.assert_close(
                    view.extend_prefix_lens, torch.tensor([5, 8])
                )
                torch.testing.assert_close(view.extend_start_loc, torch.tensor([0, 2]))
                if has_cpu_lengths:
                    torch.testing.assert_close(view.seq_lens_cpu, torch.tensor([7, 9]))
                else:
                    self.assertIsNone(view.seq_lens_cpu)
                for value in (view.input_ids, view.positions, view.out_cache_loc):
                    torch.testing.assert_close(value, torch.arange(3))
                self.assertEqual(batch.batch_size, 4)
                self.assertEqual(batch.seq_lens.numel(), 4)
                self.assertEqual(batch.input_ids.numel(), 6)

    def _make_capture_runner(self, cp):
        runner = prefill.PrefillCudaGraphRunner.__new__(prefill.PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.enable_cp_bcg_capture = cp
        runner.prefill_cp_bcg_input = DSV4CPBCGInput(
            input_embeds=torch.empty(0), positions=torch.empty(0)
        )
        runner._prefill_forward_context = lambda *a, **kw: nullcontext()
        runner._capture_pp_proxy_tensors = lambda n: None
        runner._uses_eager_prefill_tail = lambda: True
        runner._pack_qwen_bcg_hc_output = lambda output: output
        runner.layer_model = NS(forward=Mock(return_value=torch.ones(3, 2)))
        return runner

    def _capture(self, runner, batch):
        with (
            patch.object(prefill, "set_dp_buffer_len"),
            patch.object(prefill, "set_is_extend_in_batch"),
            patch.object(prefill, "_build_layer_model_forward_kwargs", return_value={}),
        ):
            return runner._run_forward(batch, 6)

    def test_cp_capture_requires_prepared_positions_and_ids(self):
        batch = make_batch()
        runner = self._make_capture_runner(cp=True)
        with self.assertRaisesRegex(RuntimeError, "positions must be prepared"):
            self._capture(runner, batch)
        batch.cp_positions = batch.positions[::2]
        with self.assertRaisesRegex(RuntimeError, "token IDs must be prepared"):
            self._capture(runner, batch)
        runner.layer_model.forward.assert_not_called()

    def test_cp_capture_uses_local_fields_without_mutating_global_inputs(self):
        batch = make_batch()
        global_ids = batch.input_ids.clone()
        global_positions = batch.positions.clone()
        batch.cp_positions = batch.positions[::2].clone()
        batch.cp_input_ids = batch.input_ids[::2].clone()
        runner = self._make_capture_runner(cp=True)
        self._capture(runner, batch)
        args = runner.layer_model.forward.call_args.args
        self.assertIs(args[0], batch.cp_input_ids)
        self.assertIs(args[1], batch.cp_positions)
        torch.testing.assert_close(batch.input_ids, global_ids)
        torch.testing.assert_close(batch.positions, global_positions)

    def _tail_model(self, **kwargs):
        return _TailModel(
            capture_aux_hidden_states=True,
            model=NS(late_layer_start=1),
            pp_group=NS(is_last_rank=True),
            lm_head=object(),
            logits_processor=Mock(return_value=NS()),
            **kwargs,
        )

    def _replay(self, model, batch, local_output):
        runner = NS(
            prefill_cp_bcg_input=NS(live_local_tokens=6),
            model_runner=NS(model=model),
            backend=NS(replay=Mock(return_value=local_output)),
            _prefill_forward_context=lambda *a, **kw: nullcontext(),
        )
        with (
            patch(BCG + ".cp_gather_after_forward", side_effect=lambda x, *a: x),
            patch(BCG + ".torch.cuda.current_stream", return_value=None),
        ):
            return execute_prefill_cp_bcg(runner, batch, batch, 6, 6)

    def test_bounded_tail_metadata_and_output_mapping_survive_cp_replay(self):
        batch = make_batch()
        indices = torch.tensor([1, 4])
        tail = NS(
            rows=lambda x: x[indices],
            extend_seq_lens=torch.tensor([2]),
            extend_seq_lens_cpu=[2],
            token_indices=indices,
        )
        backend = NS(tail_forward_metadata=NS(late_layer_tail=tail))
        model = self._tail_model()
        hidden = torch.ones(2, 3)
        aux = [torch.full((2, 3), 2.0)]
        with (
            patch(MODEL + ".get_attn_backend", return_value=backend),
            patch(MODEL + ".LogitsMetadata.from_forward_batch", return_value=NS()),
        ):
            output = self._replay(model, batch, (hidden, aux))
        args = model.logits_processor.call_args.args
        torch.testing.assert_close(args[0], batch.input_ids[indices])
        torch.testing.assert_close(args[1], hidden)
        self.assertEqual(args[1].data_ptr(), hidden.data_ptr())
        self.assertIs(args[3].extend_seq_lens, tail.extend_seq_lens)
        self.assertEqual(args[3].extend_seq_lens_cpu, [2])
        self.assertEqual(args[3].extend_logprob_start_lens_cpu, [2])
        torch.testing.assert_close(args[4][0], aux[0])
        self.assertIs(output.hidden_states_token_indices, indices)
        self.assertEqual(batch.extend_seq_lens_cpu, [6])

    def test_bounded_tail_requires_metadata_when_enabled(self):
        batch = make_batch()
        model = self._tail_model()
        backend = NS(tail_forward_metadata=NS(late_layer_tail=None))
        with patch(MODEL + ".get_attn_backend", return_value=backend):
            with self.assertRaisesRegex(RuntimeError, "prepared tail metadata"):
                model.prepare_cp_logits_inputs(batch.input_ids, batch)

    def test_undeclared_cp_output_hook_keeps_generic_logits(self):
        batch = make_batch()
        expected = NS()
        model = NS(
            capture_aux_hidden_states=False,
            pp_group=NS(is_last_rank=True),
            lm_head=object(),
            logits_processor=Mock(return_value=expected),
            postprocess_cp_output=Mock(side_effect=AssertionError("unowned hook")),
        )
        actual = self._replay(model, batch, torch.ones(6, 3))
        self.assertIs(actual, expected)
        self.assertIs(model.logits_processor.call_args.args[3], batch)
        model.postprocess_cp_output.assert_not_called()


if __name__ == "__main__":
    unittest.main()
