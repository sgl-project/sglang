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


class TestCpBcgAttentionBreakLocalRows(CustomTestCase):
    def test_cp_bcg_mega_attention_mxfp8_and_bf16_use_local_rows(self):
        batch = make_batch()
        # Global live tokens = 100 across CP8, replaying a 128-token global bucket
        # (16 captured local rows per rank; rank 1 gets 13 live local rows).
        batch.global_num_token_non_padded_cpu = 100
        batch.extend_seq_lens_cpu = [100]
        query = torch.ones((16, 4, 8), dtype=torch.bfloat16)
        data, scale = deepseek_v4.mhc.empty_deepgemm_mxfp8_pair(16, 128, "cpu")
        data.fill_(1)
        scale.fill_(1)
        bf16_out = torch.ones((16, 4, 8), dtype=torch.bfloat16)
        seen = {}

        def fake_mega_core(q_live, sink, fb, backend, *, out):
            if isinstance(out, tuple):
                out_data, out_scale = out
                seen["q_rows"] = q_live.shape[0]
                seen["data_rows"] = out_data.shape[0]
                seen["scale_rows"] = out_scale.shape[0]
                out_data.fill_(2)
                out_scale.fill_(7)
            else:
                seen["bf16_rows"] = out.shape[0]
                out.fill_(3)

        layer = SimpleNamespace(_mega_core=fake_mega_core)
        ctx = SimpleNamespace(forward_batch=batch)
        with (
            mock.patch.object(
                deepseek_v4, "get_tc_piecewise_forward_context", return_value=ctx
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_rank=1, attn_cp_size=8),
            ),
        ):
            deepseek_v4.deepseek_v4_mega_attention_with_mxfp8_output(
                layer, query, data, scale, None
            )
            deepseek_v4.deepseek_v4_mega_attention_with_output(
                layer, query, bf16_out, None
            )

        self.assertEqual(
            seen,
            {"q_rows": 13, "data_rows": 13, "scale_rows": 13, "bf16_rows": 13},
        )
        self.assertEqual(int(data[13:].float().abs().sum().item()), 0)
        self.assertEqual(int(scale[13:].float().abs().sum().item()), 0)
        self.assertTrue(torch.all(scale[:13] == 7))
        self.assertEqual(int(bf16_out[13:].abs().sum().item()), 0)
        self.assertTrue(torch.all(bf16_out[:13] == 3))

    def test_cp_bcg_attention_with_output_preserves_global_kv_and_local_q(self):
        batch = make_batch()
        batch.global_num_token_non_padded_cpu = 100
        batch.extend_seq_lens_cpu = [100]
        batch.out_cache_loc = torch.arange(128, dtype=torch.int64)
        query = torch.ones((16, 4, 8), dtype=torch.bfloat16)
        global_kv = torch.ones((128, 1, 8), dtype=torch.bfloat16)
        output = torch.ones((16, 4, 8), dtype=torch.bfloat16)
        captured = {}

        class FakeBackend:
            def forward(self, *, q, k, v, forward_batch, **_kwargs):
                captured["q_rows"] = q.shape[0]
                captured["kv_rows"] = k.shape[0]
                captured["out_loc_rows"] = forward_batch.out_cache_loc.shape[0]
                return torch.full_like(q, 5.0)

        ctx = SimpleNamespace(forward_batch=batch, attention_layers=[object()])
        with (
            mock.patch.object(
                deepseek_v4, "get_tc_piecewise_forward_context", return_value=ctx
            ),
            mock.patch.object(
                deepseek_v4, "get_attn_backend", return_value=FakeBackend()
            ),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_rank=1, attn_cp_size=8),
            ),
        ):
            attn_fn = getattr(
                deepseek_v4.deepseek_v4_attention_with_output,
                "__wrapped__",
                deepseek_v4.deepseek_v4_attention_with_output,
            )
            attn_fn(query, global_kv, output, 0, 1, torch.zeros(4), True)

        self.assertEqual(captured, {"q_rows": 13, "kv_rows": 100, "out_loc_rows": 100})
        self.assertTrue(torch.all(output[:13] == 5))
        self.assertEqual(int(output[13:].abs().sum().item()), 0)
        self.assertEqual(batch.out_cache_loc.shape[0], 128)
        with mock.patch.object(deepseek_v4, "is_cp_active", return_value=False):
            self.assertEqual(deepseek_v4._bcg_local_real_num_tokens(batch), 100)
        with (
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
        ):
            self.assertEqual(deepseek_v4._bcg_local_real_num_tokens(batch), 100)

    def test_cp_bcg_low_ratio_sources_keeps_full_capture_buffer_for_short_prompt(self):
        # Bucket 512 on CP4 -> 128 local rows/rank, while global live tokens = 60 (< 128).
        batch = SimpleNamespace(
            global_num_token_non_padded_cpu=60,
            extend_seq_lens_cpu=[60],
        )
        x = torch.randn(128, 16)
        q_lora = torch.randn(128, 8)
        positions = torch.arange(128)
        seen = {}

        class FakeBackend:
            def forward_low_ratio_sources(
                self, *, layer, x, q_lora, positions, forward_batch
            ):
                seen["rows"] = (x.shape[0], q_lora.shape[0], positions.shape[0])

        ctx = SimpleNamespace(forward_batch=batch)
        with (
            mock.patch.object(
                deepseek_v4, "get_tc_piecewise_forward_context", return_value=ctx
            ),
            mock.patch.object(
                deepseek_v4, "get_attn_backend", return_value=FakeBackend()
            ),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=False),
        ):
            deepseek_v4.deepseek_v4_low_ratio_sources(object(), x, q_lora, positions)

        self.assertEqual(seen["rows"], (128, 128, 128))


if __name__ == "__main__":
    unittest.main()
