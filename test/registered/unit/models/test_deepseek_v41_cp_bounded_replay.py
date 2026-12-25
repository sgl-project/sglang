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


if __name__ == "__main__":
    unittest.main()
