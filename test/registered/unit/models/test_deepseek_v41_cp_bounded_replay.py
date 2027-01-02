"""EAGLE NextN CP prefill preserves full rows with and without bounded replay."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.models import deepseek_v4, deepseek_v4_nextn
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class TestEagerCpOutputHook(CustomTestCase):
    def test_eagle_nextn_cp_prefill_with_and_without_bounded_replay(self):
        """EAGLE draft prefill must keep full rows through the inherited CP hook."""
        hidden, pre = (torch.arange(512 * n).view(512, n) for n in (3, 6))
        local = hidden[::4], pre[::4]

        @contextlib.contextmanager
        def shard(*_args):
            yield None, None, None

        def logits(input_ids, states, head, batch, aux, **kwargs):
            self.assertIsNone(aux)
            return SimpleNamespace(
                input_ids=input_ids,
                hidden_states=states,
                pre_hc_head=kwargs["hidden_states_before_norm"],
                forward_batch=batch,
            )

        for bounded in (False, True):
            with (
                self.subTest(bounded=bounded),
                get_context().override_server_args(
                    tp_size=4,
                    attn_cp_size=4,
                    enable_prefill_cp=True,
                    speculative_algorithm="EAGLE",
                    enable_decoder_swa_bounded_replay=bounded,
                ),
                get_parallel().override(pp_group=SimpleNamespace(is_last_rank=True)),
                mock.patch.object(
                    deepseek_v4_nextn,
                    "DeepseekV4ModelNextN",
                    return_value=mock.Mock(spec=[], return_value=local),
                ),
                mock.patch.object(deepseek_v4_nextn, "ParallelLMHead"),
                mock.patch.object(
                    deepseek_v4_nextn, "LogitsProcessor", return_value=logits
                ),
            ):
                model = deepseek_v4_nextn.DeepseekV4ForCausalLMNextN(
                    SimpleNamespace(vocab_size=16, hidden_size=3)
                )
                runner = SimpleNamespace(model_runner=SimpleNamespace(model=model))
                batch = SimpleNamespace(
                    input_ids=torch.arange(512),
                    positions=torch.arange(512),
                    forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=object(),
                )
                metadata = batch.attn_cp_metadata

                def gather(value, fb, stream, metadata=metadata):
                    self.assertIs(fb.attn_cp_metadata, metadata)
                    self.assertEqual(tuple(x.shape[0] for x in value), (128, 128))
                    return hidden, pre

                with (
                    mock.patch.object(eager_runner, "cp_shard_model_inputs", shard),
                    mock.patch.object(
                        deepseek_v4, "cp_gather_after_forward", side_effect=gather
                    ),
                    mock.patch.object(torch.cuda, "current_stream", return_value=None),
                ):
                    output = eager_runner.EagerRunner._execute_extend_cp(
                        runner, batch, {"input_embeds": torch.zeros(512, 3)}
                    )

                torch.testing.assert_close(output.input_ids, torch.arange(512))
                torch.testing.assert_close(output.hidden_states, hidden)
                torch.testing.assert_close(output.pre_hc_head, pre)
                self.assertIs(output.forward_batch, batch)
                self.assertIs(batch.attn_cp_metadata, metadata)

    def test_eager_runner_cp_skips_pre_norm_gather_when_aux_present(self):
        hidden = torch.arange(16 * 3, dtype=torch.float32).view(16, 3)
        pre = torch.arange(16 * 6, dtype=torch.float32).view(16, 6)
        aux = torch.arange(16 * 4, dtype=torch.float32).view(16, 4)
        local = ((hidden[::4], pre[::4]), aux[::4])

        @contextlib.contextmanager
        def shard(*_args):
            yield None, None, None

        seen = []

        def gather(val, _fb, _stream):
            seen.append(val)
            return hidden if val is local[0][0] else aux

        model = SimpleNamespace(
            capture_aux_hidden_states=True,
            pp_group=SimpleNamespace(is_last_rank=True),
            model=mock.Mock(spec=[], return_value=local),
            get_input_embeddings=lambda: lambda ids: torch.zeros((ids.numel(), 3)),
            lm_head=object(),
            logits_processor=mock.Mock(return_value=SimpleNamespace()),
        )
        runner = SimpleNamespace(model_runner=SimpleNamespace(model=model))
        batch = SimpleNamespace(
            input_ids=torch.arange(16),
            positions=torch.arange(16),
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=object(),
        )
        with (
            mock.patch.object(eager_runner, "cp_shard_model_inputs", shard),
            mock.patch.object(
                eager_runner,
                "prepare_language_model_inputs",
                side_effect=lambda _m, ids, _fb, emb: (ids, emb),
            ),
            mock.patch.object(
                eager_runner, "cp_gather_after_forward", side_effect=gather
            ),
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
        ):
            eager_runner.EagerRunner._execute_extend_cp(runner, batch, {})

        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], local[0][0])
        self.assertIs(seen[1], local[1])
        args, kwargs = model.logits_processor.call_args
        self.assertIs(args[1], hidden)
        self.assertIs(args[4], aux)
        self.assertNotIn("hidden_states_before_norm", kwargs)

    def test_dsv4_postprocess_cp_output_skips_pre_norm_gather_when_aux_present(self):
        model = deepseek_v4.DeepseekV4ForCausalLM.__new__(
            deepseek_v4.DeepseekV4ForCausalLM
        )
        torch.nn.Module.__init__(model)
        model.capture_aux_hidden_states = True
        model.model = SimpleNamespace(late_layer_start=3)
        model.lm_head = object()
        model.logits_processor = mock.Mock(return_value=SimpleNamespace())
        indices = torch.tensor([300, 301, 510, 511])
        tail = SimpleNamespace(
            token_indices=torch.tensor([75, 127]),
            positions=torch.arange(2),
            extend_seq_lens=torch.tensor([2, 2]),
            extend_seq_lens_cpu=[2, 2],
            swa_out_cache_loc=torch.arange(4),
            cp_metadata=object(),
            global_token_indices=indices,
            real_rows_count=3,
        )
        batch = SimpleNamespace(
            input_ids=torch.arange(512),
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=object(),
            return_logprob=False,
            extend_seq_lens_cpu=[302, 210],
            extend_logprob_start_lens_cpu=[302, 210],
        )
        local = (torch.zeros(2, 3), torch.zeros(2, 6))
        aux = torch.zeros(2, 9)
        hidden, global_aux = (torch.arange(4 * n).view(4, n) for n in (3, 9))
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        seen_values = []

        def gather(value, _fb, _stream):
            seen_values.append(value)
            return hidden if value is local[0] else global_aux

        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(
                deepseek_v4, "cp_gather_after_forward", side_effect=gather
            ),
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
            mock.patch.object(
                deepseek_v4.LogitsMetadata,
                "from_forward_batch",
                return_value=SimpleNamespace(),
            ),
        ):
            output = model.postprocess_cp_output((local, aux), batch)

        self.assertEqual(seen_values, [local[0], aux])
        args, kwargs = model.logits_processor.call_args
        torch.testing.assert_close(args[0], torch.tensor([300, 301, 510]))
        self.assertEqual(args[1].shape[0], 3)
        self.assertEqual(args[4].shape[0], 3)
        self.assertIsNone(kwargs["hidden_states_before_norm"])
        torch.testing.assert_close(output.hidden_states_token_indices, indices[:3])


if __name__ == "__main__":
    unittest.main()
