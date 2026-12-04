"""Numerical and interface coverage for boundary/graph integration regressions."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary import (
    PLAIN_ADD,
    declare_attn,
    declare_ffn,
)
from sglang.srt.layers.layer_boundary import exit as exits
from sglang.srt.layers.layer_boundary import prepare as prepares
from sglang.srt.layers.layer_boundary import stage as stages
from sglang.srt.layers.layer_boundary.contracts import (
    BatchVariant,
    StageKind,
)
from sglang.srt.layers.layer_boundary.fusions import allreduce as fused_ar
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    NORM_QUANT_READOUT,
    REPLACE_AT_EXIT,
)
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward
from sglang.test.boundary_fixtures import build_stages
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBoundaryIntegrations(unittest.TestCase):
    def test_dp_mixer_keeps_attention_group_reduction(self):
        parallel = fixture.parallel_of(attn_dp=2, attn_tp=2)
        rows = fixture.comm.Layout(frozenset())
        produced = fixture.comm.OutputContract(
            rows, group=SumGroup.ATTN_TP, may_defer_to_next=True, update=PLAIN_ADD
        )
        path = SimpleNamespace(output=produced)
        plan = SimpleNamespace(finishes_directly=False, path_for=lambda _: path)
        boundary = exits.ExitPolicy(plan)
        summed = Mock(side_effect=lambda value, *args, **kwargs: value * 2)
        with (
            fixture.planning(parallel),
            patch.object(exits, "is_dp_attention_enabled", return_value=True),
            patch.object(exits, "sum_output", summed),
        ):
            # Under attention DP a mixer completes its sum even where it could
            # otherwise carry it to the next attention.
            with patch.object(exits, "_sum_deferral_allowed", return_value=True):
                path.exit = exits.exit_facts(
                    StageKind.ATTENTION, plan, BatchVariant.ORDINARY, path
                )
            stream = ResidualStream(torch.zeros(3, 4))
            result = exits.MixerExit(boundary, None, stream=stream)
            value = torch.ones(3, 4)
            torch.testing.assert_close(result.finish(value), value * 2)
            self.assertEqual(summed.call_args.args[1], SumGroup.ATTN_TP)
            self.assertIsNone(stream.pending.owed)

    def test_a_pipeline_handoff_carries_its_sum_completed(self):
        # The pipeline sends each tensor as one slice per attention-TP rank and
        # gathers the slices back, so the sender completes a declared sum; the
        # next rank's entry takes the value as complete and only slices it.
        calls = []

        def all_reduce(value):
            calls.append("AR")
            return value * 2

        def reduce_scatter(value, residual):
            calls.append("RS")
            return value.chunk(2)[0] * 2, residual.chunk(2)[0]

        def slice_rows(value, residual):
            calls.append("slice")
            return value.chunk(2)[0], residual.chunk(2)[0]

        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=2,
            enable_attn_tp_input_scattered=True,
            tp_group=SimpleNamespace(name="tp", ranks=[0, 1], all_reduce=all_reduce),
        )
        with (
            fixture.planning(parallel),
            patch_communicator("tp_reduce_scatter", reduce_scatter),
            patch_communicator("tp_slice", slice_rows),
        ):
            attn, _ = build_stages(
                (declare_attn(), fixture.Norm()),
                (declare_ffn(), fixture.Norm()),
                previous=declare_ffn(),
            )
            attn.plan.path_for = lambda _: attn.plan.paths[BatchVariant.INPUT_SCATTERED]
            attn.plan.qkv_latent_func = None
            fb = SimpleNamespace(
                residual_stream=ResidualStream(torch.full((4, 4), 3.0))
            )
            hidden = fb.residual_stream.record(
                torch.ones(4, 4), PLAIN_ADD, declared_sum=SumGroup.TP
            )
            wire = batch.to_pp(hidden, fb)
            self.assertIsNone(fb.residual_stream)
            torch.testing.assert_close(wire["hidden_states"], torch.full((4, 4), 2.0))
            hidden = attn.from_pp(wire, fb)
            entry = attn.entry(fb)
            hidden, residual = fb.residual_stream.input(hidden)
            output, _ = entry.prepare(
                hidden,
                residual,
                fb,
                fixture.Norm(),
                pending=fb.residual_stream.pending,
                update=PLAIN_ADD,
            )
        self.assertEqual(calls, ["AR", "slice"])
        # Norm: 2 * (h + r) on the slice, with h the completed sum.
        torch.testing.assert_close(output, torch.full((2, 4), 10.0))

    def test_ffn_writing_the_next_stream_hands_on_a_complete_output(self):
        # It has each part's sum completed (sum_part) before building the
        # stream from the parts, so its exit owes no sum and never defers one.
        for attn_dp in (1, 2):
            with (
                self.subTest(attn_dp=attn_dp),
                fixture.planning(fixture.parallel_of(attn_dp=attn_dp, attn_tp=2)),
            ):
                for sparse in (False, True):
                    _, ffn = build_stages(
                        (declare_attn(), fixture.Norm()),
                        (
                            declare_ffn(sparse=sparse, update=REPLACE_AT_EXIT),
                            fixture.Norm(),
                        ),
                        previous=declare_ffn(sparse=sparse, update=REPLACE_AT_EXIT),
                    )
                    for variant, path in ffn.plan.paths.items():
                        self.assertIsNone(path.output.group, (sparse, variant))
                        self.assertFalse(path.output.may_defer_to_next)

    def test_an_ffn_that_completes_its_own_sum_owes_none(self):
        # Its compute completes the sum, so the exit neither sums nor defers it,
        # under DP and on an input-scattered batch too.
        for attn_dp, scattered in ((1, False), (2, False), (1, True)):
            parallel = fixture.parallel_of(
                attn_dp=attn_dp,
                attn_tp=2,
                enable_attn_tp_input_scattered=scattered,
            )
            with (
                self.subTest(attn_dp=attn_dp, input_scattered=scattered),
                fixture.planning(parallel),
            ):
                for sparse in (False, True):
                    stages = {
                        complete: build_stages(
                            (declare_attn(), fixture.Norm()),
                            (
                                declare_ffn(sparse=sparse, output_complete=complete),
                                fixture.Norm(),
                            ),
                            previous=declare_ffn(sparse=sparse),
                        )[1]
                        for complete in (False, True)
                    }
                    owed = stages[False].plan.paths[BatchVariant.ORDINARY].output
                    self.assertIsNotNone(owed.group, sparse)
                    if scattered:
                        self.assertIn(
                            BatchVariant.INPUT_SCATTERED, stages[True].plan.paths
                        )
                    for variant, path in stages[True].plan.paths.items():
                        self.assertIsNone(path.output.group, (sparse, variant))
                        self.assertFalse(path.output.may_defer_to_next)
                        self.assertFalse(path.output.may_reduce_scatter)

    def test_only_an_ffn_writing_the_next_stream_sums_its_parts(self):
        summed = Mock(side_effect=lambda value, *args, **kwargs: value * 2)
        fb = SimpleNamespace()
        with (
            fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=2)),
            patch.object(stages, "sum_output", summed),
        ):
            for update in (PLAIN_ADD, REPLACE_AT_EXIT):
                _, ffn = build_stages(
                    (declare_attn(), fixture.Norm()),
                    (declare_ffn(update=update), fixture.Norm()),
                )
                if update is PLAIN_ADD:
                    with self.assertRaises(RuntimeError):
                        ffn.sum_part(torch.ones(2, 4), fb, SumGroup.TP)
                    continue
                part = ffn.sum_part(torch.ones(2, 4), fb, SumGroup.MOE_OUTPUT)
        torch.testing.assert_close(part, torch.full((2, 4), 2.0))
        summed.assert_called_once()
        self.assertIs(summed.call_args.args[1], SumGroup.MOE_OUTPUT)
        self.assertFalse(summed.call_args.kwargs["may_quantize"])

    def test_qwen3_decoder_takes_the_previous_layers_owed_output(self):
        """Under attention TP the FFN hands its unfinished sum to the next
        layer's attention read as an opaque OwedOutput, so a Qwen3 layer must
        not read its input before the boundary does: a two-layer stack runs in
        prefill and in a decode that checks the fp8 quant fusion."""
        from sglang.srt.layers.layer_boundary import prepare as prepare_steps
        from sglang.srt.layers.layer_boundary.residual.stream import OwedOutput
        from sglang.srt.layers.quantization import fp8_activation
        from sglang.srt.models import qwen3
        from sglang.test.boundary_fixtures import Norm, make_test_stages

        class Module:
            def __init__(self, **attrs):
                self.__dict__.update(attrs)

            def __call__(self, *args, **kwargs):
                return kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

        exec_ = SimpleNamespace(
            deterministic=SimpleNamespace(
                rl_on_policy_target=None, enable_deterministic_inference=False
            )
        )
        rows_seen = []
        # One rank of two stands for both: every sum leaves its input as is.
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=2,
            tp_group=SimpleNamespace(name="tp", ranks=[0, 1], all_reduce=lambda x: x),
            attn_tp_group=SimpleNamespace(
                name="attn_tp", ranks=[0, 1], all_reduce=lambda x: x
            ),
        )
        with (
            fixture.planning(parallel),
            patch.object(
                prepare_steps, "attn_tp_all_reduce", lambda hidden, *a, **kw: hidden
            ),
            patch.object(
                prepare_steps, "tensor_model_parallel_all_reduce", lambda hidden: hidden
            ),
            patch.object(qwen3, "get_exec", lambda: exec_),
            patch.object(fp8_activation, "get_exec", lambda: exec_),
            patch.object(
                fp8_activation, "get_lora", lambda: SimpleNamespace(enable_lora=False)
            ),
            patch.object(qwen3, "_use_aiter", True),
            patch.object(qwen3, "_is_gfx95", True),
            patch.object(qwen3, "aiter_takes_fp8_group_input", lambda linear: True),
            # Keep the read in bf16 so the CPU stand-in norm can serve it.
            patch.object(
                qwen3,
                "aiter_prefers_bf16_input",
                lambda linear, num_tokens: rows_seen.append(num_tokens) or True,
            ),
        ):
            stages = [
                make_test_stages(first=i == 0, attention_norm=Norm(), ffn_norm=Norm())
                for i in range(2)
            ]
            linear = SimpleNamespace(params_dtype=torch.bfloat16)
            layers = []
            for stage in stages:
                layer = SimpleNamespace(
                    attn_boundary=stage.attn,
                    ffn_boundary=stage.ffn,
                    self_attn=Module(qkv_proj=linear),
                    mlp=Module(gate_up_proj=linear),
                    _decode_quant_formats=None,
                    _mlp_prefill_overlap_requested=False,
                )
                layer._quant_formats = partial(
                    qwen3.Qwen3DecoderLayer._quant_formats, layer
                )
                layers.append(layer)
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                with self.subTest(mode=mode):
                    rows_seen.clear()
                    fb = SimpleNamespace(
                        forward_mode=mode,
                        attn_cp_metadata=None,
                        residual_stream=ResidualStream(),
                        # The FFN exit defers its sum only for a batch with tokens.
                        input_ids=torch.zeros(3),
                    )
                    hidden = torch.ones(3, 4)
                    for layer in layers:
                        hidden = qwen3.Qwen3DecoderLayer.forward(
                            layer, torch.arange(3), hidden, fb
                        )
                        self.assertIsInstance(hidden, OwedOutput)
                    # The fusion check sees this forward's token rows.
                    self.assertEqual(
                        rows_seen, [3] * 4 if mode is ForwardMode.DECODE else []
                    )

    @staticmethod
    def _qwen3_decode_quant_formats(
        qkv_proj, gate_up_proj, num_tokens, compiling=False
    ):
        from sglang.srt import batch_invariant_ops
        from sglang.srt.layers.quantization import fp8_activation
        from sglang.srt.models import qwen3

        exec_ = SimpleNamespace(
            deterministic=SimpleNamespace(
                rl_on_policy_target=None, enable_deterministic_inference=False
            )
        )
        boundary = SimpleNamespace(reads_quantized=lambda fb: True)
        layer = SimpleNamespace(
            attn_boundary=boundary,
            ffn_boundary=boundary,
            self_attn=SimpleNamespace(qkv_proj=qkv_proj),
            mlp=SimpleNamespace(gate_up_proj=gate_up_proj),
            _decode_quant_formats=None,
        )
        with (
            patch.object(qwen3, "_use_aiter", True),
            patch.object(qwen3, "_is_gfx95", True),
            patch.object(qwen3, "aiter_takes_fp8_group_input", lambda linear: True),
            patch.object(qwen3, "get_exec", lambda: exec_),
            patch.object(fp8_activation, "get_exec", lambda: exec_),
            patch.object(
                fp8_activation, "get_lora", lambda: SimpleNamespace(enable_lora=False)
            ),
            patch.object(
                batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: False
            ),
            patch("torch.compiler.is_compiling", lambda: compiling),
        ):
            return qwen3.Qwen3DecoderLayer._quant_formats(
                layer,
                SimpleNamespace(forward_mode=ForwardMode.DECODE),
                torch.arange(num_tokens),
            )

    def test_completed_ffn_sum_defers_plain_add_to_next_or_final_norm(self):
        for terminal, completed in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            summed = Mock(side_effect=lambda value: value * 2)
            parallel = fixture.parallel_of(
                attn_dp=1,
                attn_tp=2,
                tp_group=SimpleNamespace(name="tp", ranks=[0, 1], all_reduce=summed),
            )
            with (
                self.subTest(terminal=terminal, completed=completed),
                fixture.planning(parallel),
                get_forward().scoped(sp_active=False),
                patch_communicator(
                    "get_attn_tp_context",
                    return_value=SimpleNamespace(input_scattered=False),
                ),
                patch_communicator("tensor_model_parallel_all_reduce", summed),
            ):
                attn, ffn = build_stages(
                    (declare_attn(), fixture.Norm()),
                    (declare_ffn(), fixture.Norm()),
                    previous=declare_ffn(),
                    terminal=terminal,
                )
                residual = torch.full((2, 4), 3.0)
                fb = SimpleNamespace(
                    input_ids=torch.zeros(2, dtype=torch.int32),
                    forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=None,
                    dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
                    residual_stream=ResidualStream(residual),
                )
                partial = torch.full((2, 4), 2.0)
                if completed:
                    # The producer already returned the two-rank SUM (4),
                    # while the native route still owes the SUM of partial (2).
                    hidden = ffn.complete_now(partial * 2, fb, already_reduced=True)
                    self.assertIsNone(fb.residual_stream.pending.owed)
                else:
                    hidden = ffn.finish(partial, fb)
                self.assertIs(fb.residual_stream.pending.update, PLAIN_ADD)
                self.assertIs(fb.residual_stream.residual, residual)
                torch.testing.assert_close(residual, torch.full((2, 4), 3.0))
                actual = (
                    batch.final_norm(hidden, fb, fixture.Norm())
                    if terminal
                    else attn.prepare(hidden, fb)
                )
                # The original add+norm consumes the same 4 + 3 exactly once.
                torch.testing.assert_close(actual, torch.full((2, 4), 14.0))
                self.assertEqual(summed.call_count, 0 if completed else 1)
                if terminal:
                    self.assertIsNone(fb.residual_stream)
                else:
                    self.assertIsNone(fb.residual_stream.pending)
                    torch.testing.assert_close(
                        fb.residual_stream.residual, torch.full((2, 4), 7.0)
                    )

    def test_chunked_attention_input_keeps_native_norm_and_single_stream_update(self):
        class InPlaceNorm:
            def __init__(self):
                self.rows = []

            def __call__(self, value, residual, post_residual_addition=None):
                # CPU protocol stand-in with the native dual-input alias contract.
                self.rows.append(value.shape[0])
                residual.add_(value)
                return residual * 2, residual

        for terminal, chunk_count in ((False, 2), (True, 2), (False, 4), (True, 4)):
            chunk_rows = 4 // chunk_count
            summed = Mock(side_effect=lambda value, *args, **kwargs: value * 2)
            with (
                self.subTest(terminal=terminal, chunk_count=chunk_count),
                fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=2)),
                get_forward().scoped(sp_active=False),
                patch_communicator(
                    "get_attn_tp_context",
                    return_value=SimpleNamespace(input_scattered=False),
                ),
                patch.object(prepares, "attn_tp_all_reduce", summed),
            ):
                norm = InPlaceNorm()
                attn, ffn = build_stages(
                    (declare_attn(), fixture.Norm()),
                    (declare_ffn(read=NORM_QUANT_READOUT), norm),
                    previous=declare_ffn(),
                    terminal=terminal,
                )

                def forward_batch():
                    return SimpleNamespace(
                        input_ids=torch.zeros(4, dtype=torch.int32),
                        forward_mode=ForwardMode.EXTEND,
                        attn_cp_metadata=None,
                        dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
                        residual_stream=ResidualStream(torch.full((4, 4), 3.0)),
                    )

                native = forward_batch()
                native_input = ffn.prepare(
                    attn.finish(torch.full((4, 4), 2.0), native), native
                )
                self.assertEqual(summed.call_count, 1)
                summed.reset_mock()
                fb = forward_batch()
                stream = fb.residual_stream
                residual = stream.residual
                preparation = ffn.begin_completed_attention_chunks(
                    attn,
                    fb,
                    group=SumGroup.ATTN_TP,
                    chunk_rows=chunk_rows,
                    chunk_count=chunk_count,
                )
                with self.assertRaises(RuntimeError):
                    stream.write(residual)
                with self.assertRaises(RuntimeError):
                    preparation.finish(torch.ones(4, 4))

                completed_sum = torch.full((chunk_rows, 4), 4.0)
                first = preparation.prepare_part(0, completed_sum)
                with self.assertRaises(RuntimeError):
                    preparation.prepare_part(0, completed_sum)
                parts = [first] + [
                    preparation.prepare_part(start, completed_sum)
                    for start in range(chunk_rows, 4, chunk_rows)
                ]
                torch.testing.assert_close(torch.cat(parts), native_input)
                self.assertEqual(norm.rows, [4] + [chunk_rows] * chunk_count)
                write = ResidualStream.write
                with patch.object(
                    ResidualStream, "write", autospec=True, side_effect=write
                ) as writes:
                    output = preparation.finish(torch.full((4, 4), 5.0))
                self.assertEqual(writes.call_count, 1)
                self.assertIs(stream.residual, residual)
                self.assertIs(stream.pending.update, PLAIN_ADD)
                self.assertIsNone(stream.pending.owed)
                self.assertIsNone(stream._input_preparation)
                with self.assertRaises(RuntimeError):
                    preparation.finish(output)
                actual = (
                    batch.final_norm(output, fb, fixture.Norm())
                    if terminal
                    else attn.prepare(output, fb)
                )
                torch.testing.assert_close(actual, torch.full((4, 4), 24.0))
                self.assertEqual(summed.call_count, 0)

    def test_chunk_prepare_only_skips_a_proven_declining_native_fusion(self):
        with (
            fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=2)),
            get_forward().scoped(sp_active=False),
            patch_communicator(
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch.object(fused_ar, "_use_aiter", False),
            patch.object(
                stages, "flashinfer_ar_fusion_applies", return_value=False
            ) as applies,
        ):
            attn, ffn = build_stages(
                (declare_attn(), fixture.Norm()),
                (declare_ffn(read=NORM_QUANT_READOUT), fixture.Norm()),
                previous=declare_ffn(),
            )
            fb = SimpleNamespace(
                input_ids=torch.zeros(4, dtype=torch.int32),
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
            )
            step = ffn.entry(fb).prepare.keywords["step"]
            # This is the same binding which real RMSNorm adds unconditionally.
            native = partial(fused_ar.fused_ffn_input, ffn.plan)
            with patch.dict(step.keywords, {"fusions": (native,)}):
                self.assertTrue(
                    ffn.can_prepare_completed_attention_chunks(
                        attn, fb, group=SumGroup.ATTN_TP
                    )
                )
                applies.assert_called_with(4)
                applies.return_value = True
                self.assertFalse(
                    ffn.can_prepare_completed_attention_chunks(
                        attn, fb, group=SumGroup.ATTN_TP
                    )
                )
                applies.return_value = False
            custom = Mock()
            with patch.dict(step.keywords, {"fusions": (custom,)}):
                self.assertFalse(
                    ffn.can_prepare_completed_attention_chunks(
                        attn, fb, group=SumGroup.ATTN_TP
                    )
                )
                custom.assert_not_called()

    def test_clear_abandons_a_partially_written_chunk_preparation(self):
        class InPlaceNorm:
            def __call__(self, value, residual, post_residual_addition=None):
                residual.add_(value)
                return residual * 2, residual

        with (
            fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=2)),
            get_forward().scoped(sp_active=False),
            patch_communicator(
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
        ):
            attn, ffn = build_stages(
                (declare_attn(), fixture.Norm()),
                (declare_ffn(read=NORM_QUANT_READOUT), InPlaceNorm()),
                previous=declare_ffn(),
            )
            fb = SimpleNamespace(
                input_ids=torch.zeros(4, dtype=torch.int32),
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
                residual_stream=ResidualStream(torch.ones(4, 4)),
            )
            stream = fb.residual_stream
            preparation = ffn.begin_completed_attention_chunks(
                attn, fb, group=SumGroup.ATTN_TP, chunk_rows=2
            )
            preparation.prepare_part(0, torch.ones(2, 4))
            batch.clear(fb)
            self.assertIsNone(fb.residual_stream)
            self.assertIsNone(stream._input_preparation)
            self.assertIsNone(stream.residual)
            self.assertIsNone(preparation.residual)
            self.assertIsNone(preparation.forward_batch)
            self.assertIsNone(preparation.stream)
            with self.assertRaises(RuntimeError):
                preparation.prepare_part(2, torch.ones(2, 4))


if __name__ == "__main__":
    unittest.main()
