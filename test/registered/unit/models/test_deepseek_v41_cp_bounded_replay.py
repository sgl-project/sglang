"""CP bounded replay preserves compact global rows through logits and DSpark."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.models import deepseek_v4, deepseek_v4_nextn
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


def make_model(capture=True, bounded=True):
    model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(model)
    model.capture_aux_hidden_states = capture
    model.model = SimpleNamespace(late_layer_start=3 if bounded else None)
    model.lm_head = object()
    model.logits_processor = mock.Mock(return_value=SimpleNamespace())
    return model


def make_batch():
    return SimpleNamespace(
        input_ids=torch.arange(512),
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=object(),
        return_logprob=False,
        extend_seq_lens_cpu=[302, 210],
        extend_logprob_start_lens_cpu=[302, 210],
    )


def make_tail(*, cp=True, graph=False):
    indices = torch.tensor([300, 301, 510, 511])
    return LateLayerTail(
        token_indices=torch.tensor([75, 127]) if cp else indices,
        positions=torch.arange(2 if cp else 4),
        extend_seq_lens=torch.tensor([2, 2]),
        extend_seq_lens_cpu=[2, 2],
        swa_out_cache_loc=torch.arange(4),
        cp_metadata=object() if cp else None,
        global_token_indices=indices if cp else None,
        real_rows_count=3 if graph else None,
    )


class TestCpBoundedReplayOutput(CustomTestCase):
    def test_real_model_keeps_dspark_cp_tail_compact(self):
        # The actual model producer must satisfy the compact gather contract.
        for num_tokens in (64, 200, 16384):
            for capture in (False, True):
                with self.subTest(num_tokens=num_tokens, capture=capture):
                    local_tokens = num_tokens // 4
                    tail_tokens = min(num_tokens, 128) // 4
                    local_indices = torch.arange(
                        local_tokens - tail_tokens, local_tokens
                    )
                    markers = torch.arange(
                        1, tail_tokens * 2 + 1, dtype=torch.float32
                    ).view(tail_tokens, 2)
                    tail = LateLayerTail(
                        token_indices=local_indices,
                        positions=local_indices * 4,
                        extend_seq_lens=torch.tensor([tail_tokens * 4]),
                        extend_seq_lens_cpu=[tail_tokens * 4],
                        swa_out_cache_loc=torch.arange(tail_tokens * 4),
                        cp_metadata=object(),
                    )
                    body = deepseek_v4.DeepseekV4Model.__new__(
                        deepseek_v4.DeepseekV4Model
                    )
                    torch.nn.Module.__init__(body)
                    body.pp_group = SimpleNamespace(
                        is_first_rank=False, is_last_rank=True
                    )
                    body.hc_mult, body.hidden_size = 1, 2
                    body.dspark_layers_to_capture = [0] if capture else None
                    body.hc_pre_from_prev_sublayer = True
                    body._can_run_tbo = mock.Mock(return_value=False)
                    body.norm = torch.nn.Identity()

                    def layers(*args, lora_scope=None):
                        packer = args[-1]
                        if packer is not None:
                            packer.slot(markers).copy_(markers + 5000)
                        return markers[:, None, :], None, tail

                    body._forward_layers_hc_pre_from_prev = layers
                    batch = SimpleNamespace()
                    ids = torch.arange(local_tokens)
                    with (
                        mock.patch.object(deepseek_v4, "_is_cuda", True),
                        mock.patch.object(deepseek_v4, "_is_npu", False),
                        mock.patch.object(
                            deepseek_v4,
                            "get_parallel",
                            return_value=SimpleNamespace(attn_dp_size=1),
                        ),
                        mock.patch.object(deepseek_v4, "get_attn_backend"),
                        mock.patch.object(
                            deepseek_v4, "is_cp_active", return_value=True
                        ),
                        mock.patch(
                            "sglang.kernels.ops.layernorm.mhc.mhc_combine",
                            side_effect=lambda pre, *args: pre,
                        ),
                    ):
                        output = body._forward_impl(
                            ids,
                            ids,
                            batch,
                            None,
                            pp_proxy_tensors={
                                "hidden_states": torch.zeros(local_tokens, 1, 2)
                            },
                        )
                    if capture:
                        (hidden, pre), aux = output
                        torch.testing.assert_close(aux, markers + 5000)
                        expected = markers
                    else:
                        hidden, pre = output
                        expected = markers.new_zeros((local_tokens, 2))
                        expected[local_indices] = markers
                    torch.testing.assert_close(hidden, expected)
                    torch.testing.assert_close(pre, expected)

    def test_tail_router_ids_follow_moe_compute_rows(self):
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

                            body = deepseek_v4.DeepseekV4Model.__new__(
                                deepseek_v4.DeepseekV4Model
                            )
                            torch.nn.Module.__init__(body)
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
                                body._forward_layers_hc_pre_from_prev(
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

    def test_compact_global_rows_reach_logits_and_dspark(self):
        model, batch, tail = make_model(), make_batch(), make_tail()
        original_metadata = batch.attn_cp_metadata
        local = (torch.zeros(2, 3), torch.zeros(2, 6))
        aux = torch.zeros(2, 9)
        hidden, pre, global_aux = (torch.arange(4 * n).view(4, n) for n in (3, 6, 9))
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        seen_metadata = []

        def gather(value, fb, stream):
            seen_metadata.append(fb.attn_cp_metadata)
            return (hidden, pre) if isinstance(value, tuple) else global_aux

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

        args, kwargs = model.logits_processor.call_args
        torch.testing.assert_close(args[0], torch.tensor([300, 301, 510, 511]))
        self.assertIs(args[1], hidden)
        self.assertIs(args[4], global_aux)
        self.assertEqual(args[3].extend_seq_lens_cpu, [2, 2])
        self.assertEqual(args[3].extend_logprob_start_lens_cpu, [2, 2])
        self.assertIsNone(kwargs["hidden_states_before_norm"])
        torch.testing.assert_close(
            output.hidden_states_token_indices, tail.global_token_indices
        )
        self.assertEqual(seen_metadata, [tail.cp_metadata] * 2)
        self.assertIs(batch.attn_cp_metadata, original_metadata)

    def test_collective_failure_restores_full_metadata(self):
        model, batch, tail = make_model(), make_batch(), make_tail()
        original_metadata = batch.attn_cp_metadata
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(
                deepseek_v4,
                "cp_gather_after_forward",
                side_effect=RuntimeError("collective failed"),
            ),
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
            self.assertRaisesRegex(RuntimeError, "collective failed"),
        ):
            model.postprocess_cp_output(((torch.zeros(2, 3), None), None), batch)
        self.assertIs(batch.attn_cp_metadata, original_metadata)
        model.logits_processor.assert_not_called()

    def test_missing_cp_layout_fails_before_collective(self):
        model, batch, tail = make_model(), make_batch(), make_tail(cp=False)
        original_metadata = batch.attn_cp_metadata
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(deepseek_v4, "cp_gather_after_forward") as gather,
            self.assertRaisesRegex(RuntimeError, "missing its tail layout"),
        ):
            model.postprocess_cp_output(((torch.zeros(2, 3), None), None), batch)
        gather.assert_not_called()
        self.assertIs(batch.attn_cp_metadata, original_metadata)

    def test_non_cp_graph_tail_still_trims_padding(self):
        model, batch, tail = make_model(), make_batch(), make_tail(cp=False, graph=True)
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        raw = ((torch.ones(4, 3), torch.ones(4, 6)), torch.ones(4, 9))
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(
                deepseek_v4.LogitsMetadata,
                "from_forward_batch",
                return_value=SimpleNamespace(),
            ),
        ):
            output = model._postprocess_output(raw, batch.input_ids, batch)
        args, _ = model.logits_processor.call_args
        torch.testing.assert_close(args[0], torch.tensor([300, 301, 510]))
        self.assertEqual(args[1].shape[0], 3)
        self.assertEqual(args[4].shape[0], 3)
        torch.testing.assert_close(
            output.hidden_states_token_indices, tail.token_indices[:3]
        )

    def test_prompt_logprob_offsets_use_compact_lengths(self):
        model, batch, tail = make_model(), make_batch(), make_tail(cp=False)
        batch.return_logprob = True
        batch.extend_logprob_start_lens_cpu = [0, 210]
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail)
        )
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(
                deepseek_v4.LogitsMetadata,
                "from_forward_batch",
                return_value=SimpleNamespace(),
            ),
        ):
            model._postprocess_output(
                ((torch.ones(4, 3), torch.ones(4, 6)), torch.ones(4, 9)),
                batch.input_ids,
                batch,
            )
        metadata = model.logits_processor.call_args.args[3]
        self.assertEqual(metadata.extend_logprob_start_lens_cpu, [0, 2])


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
                batch = make_batch()
                batch.positions = torch.arange(512)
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
