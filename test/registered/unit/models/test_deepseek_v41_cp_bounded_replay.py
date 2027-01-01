"""EAGLE NextN CP prefill preserves full rows with and without bounded replay."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsv4.late_layer_tail import LateLayerTail
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.models import deepseek_v4, deepseek_v4_nextn
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class TestCpBoundedReplayOutput(CustomTestCase):
    def test_tail_router_ids_follow_moe_compute_rows(self):
        class TailModel(torch.nn.Module):
            forward = deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev
            _hoist_engram_kv = deepseek_v4.DeepseekV4Model._hoist_engram_kv
            engram_kv_stream = None

        # A local tail index cannot select rank-major gathered routing IDs.
        # Exercise the real producer before its late-layer MoE reads the IDs.
        for size in (1, 2, 4):
            for rank in range(size):
                for local_rows in (1, 5):
                    for gathered in (False, True):
                        with self.subTest(
                            size=size, rank=rank, rows=local_rows, gathered=gathered
                        ):
                            cp = size > 1
                            raw = torch.arange(size * local_rows) + 1000
                            raw[-1] = 99999  # Distinguishable vision-token marker.
                            local = raw[rank::size].contiguous()
                            full = torch.cat([raw[r::size] for r in range(size)])
                            indices = torch.arange(max(0, local_rows - 2), local_rows)
                            expected = (
                                torch.cat([raw[r::size][indices] for r in range(size)])
                                if cp and gathered
                                else local[indices]
                            )
                            positions = torch.arange(local_rows) * size + rank
                            tail = LateLayerTail(
                                token_indices=indices,
                                positions=positions[indices],
                                extend_seq_lens=torch.tensor([indices.numel() * size]),
                                extend_seq_lens_cpu=[indices.numel() * size],
                                swa_out_cache_loc=torch.arange(indices.numel() * size),
                                cp_metadata=object() if cp else None,
                            )
                            seen = []

                            def layer(*, state, input_ids, input_ids_global, **kwargs):
                                seen.append(
                                    (state.residual.shape[0], input_ids_global.clone())
                                )
                                return state

                            body = TailModel()
                            body.pp_group = SimpleNamespace(world_size=1)
                            body.engram_hasher = None
                            body.late_layer_start = 1
                            body.start_layer, body.end_layer = 0, 2
                            body.tail_writes_source_kv = False
                            body.decoder_replay_tail = None
                            body.moe_a2a_backend = SimpleNamespace(
                                is_none=lambda: gathered
                            )
                            body._check_late_layer_tail_readers = mock.Mock()
                            body.layers = [
                                SimpleNamespace(
                                    engram=None,
                                    hc_cfg=None,
                                    forward_hc_pre_from_prev=layer,
                                )
                                for _ in range(2)
                            ]
                            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
                            backend = SimpleNamespace(
                                tail_forward_metadata=SimpleNamespace(
                                    late_layer_tail=tail
                                ),
                                enter_late_layer_tail=mock.Mock(return_value=object()),
                                exit_late_layer_tail=mock.Mock(),
                            )
                            recorder = SimpleNamespace(
                                with_current_layer=lambda _: contextlib.nullcontext()
                            )

                            def gather(ids):
                                torch.testing.assert_close(
                                    ids.squeeze(-1), local[indices]
                                )
                                return expected[:, None]

                            with (
                                mock.patch.object(deepseek_v4, "_is_cuda", False),
                                mock.patch.object(deepseek_v4, "_is_hip", False),
                                mock.patch.object(
                                    deepseek_v4, "is_cp_active", return_value=cp
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "get_attn_backend",
                                    return_value=backend,
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "get_parallel",
                                    return_value=SimpleNamespace(attn_dp_size=1),
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "get_forward",
                                    return_value=SimpleNamespace(sp_active=False),
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "is_in_breakable_cuda_graph",
                                    return_value=False,
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "get_global_expert_distribution_recorder",
                                    return_value=recorder,
                                ),
                                mock.patch.object(
                                    deepseek_v4,
                                    "attn_cp_interleave_gather",
                                    side_effect=gather,
                                    create=True,
                                ) as collective,
                            ):
                                body(
                                    positions,
                                    torch.zeros(local_rows, 1, 2),
                                    batch,
                                    local,
                                    full,
                                    False,
                                    None,
                                )
                            compute_rows = seen[-1][0] * (
                                size if cp and gathered else 1
                            )
                            self.assertEqual(seen[-1][1].numel(), compute_rows)
                            torch.testing.assert_close(seen[-1][1], expected)
                            self.assertEqual(
                                collective.call_count, int(cp and gathered)
                            )
                            backend.exit_late_layer_tail.assert_called_once()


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
