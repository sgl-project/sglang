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
from sglang.srt.layers.layer_boundary import stage as stages
from sglang.srt.layers.layer_boundary.contracts import (
    BatchVariant,
    StageKind,
)
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    REPLACE_AT_EXIT,
)
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.boundary_fixtures import build_stages
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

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


class TestGemma4CpuBoundary(CustomTestCase):
    def _run_boundary(self, fused=True, capture=False, **options):
        from sglang.srt.models import gemma4_causal

        calls = []
        captures = []

        post_norm = RMSNorm(
            32,
            eps=1e-5,
            weight_dtype=torch.bfloat16,
            force_native=True,
        )
        pre_norm = RMSNorm(
            32,
            eps=1e-6,
            weight_dtype=torch.bfloat16,
            force_native=True,
        )

        torch.manual_seed(42)
        partial = torch.randn(3, 32, dtype=options.get("dtype", torch.bfloat16))
        residual = torch.randn_like(partial)
        saved_residual = residual.clone()

        expected_output, expected_residual = pre_norm.forward_native(
            post_norm.forward_native(partial * 2),
            saved_residual.clone(),
        )

        def all_reduce(value, *args, **kwargs):
            calls.append("all_reduce")
            return value * 2

        def fused_kernel(*, input, residual, **kwargs):
            calls.append("fused")
            output, updated = pre_norm.forward_native(
                post_norm.forward_native(input * 2), residual
            )
            input.copy_(output)
            residual.copy_(updated)

        parallel = fixture.parallel_of(attn_dp=1, attn_tp=2)
        parallel.attn_tp_group.world_size = 2
        parallel.attn_tp_group.local_size = 2
        parallel.attn_tp_group.all_reduce = all_reduce

        with (
            fixture.planning(parallel),
            patch.object(gemma4_causal, "get_parallel", return_value=parallel),
            patch.object(gemma4_causal, "is_shm_available", return_value=fused),
            patch.object(
                gemma4_causal,
                "shm_allreduce_gemma_norm",
                side_effect=fused_kernel,
            ),
            patch_communicator("attn_tp_all_reduce", all_reduce),
        ):
            attn, ffn, _ = build_stages(
                (declare_attn(), fixture.Norm()),
                (
                    declare_ffn(
                        read=gemma4_causal._Gemma4CpuReadout.create(post_norm),
                        update=REPLACE_AT_EXIT,
                    ),
                    pre_norm,
                ),
                (declare_attn(), fixture.Norm()),
            )

            fb = SimpleNamespace(
                residual_stream=ResidualStream(residual),
                forward_mode=ForwardMode.DECODE,
            )

            if capture:

                def capture_output(value, *, owned=False):
                    captures.append(value.clone())

                attn.prepare(residual, fb, capture=capture_output)

            hidden = attn.finish(partial, fb)
            output = ffn.prepare(hidden, fb)
            actual_residual = batch.written_residual(fb)

            torch.testing.assert_close(output, expected_output)
            torch.testing.assert_close(actual_residual, expected_residual)
            self.assertIsNone(fb.residual_stream.pending)

            if calls == ["fused"]:
                self.assertIs(output, partial)
                self.assertIs(actual_residual, residual)

            if capture:
                self.assertEqual(len(captures), 1)
                torch.testing.assert_close(captures[0], saved_residual)

        return calls

    def test_fusion(self):
        self.assertEqual(self._run_boundary(), ["fused"])

    def test_fallback(self):
        self.assertEqual(self._run_boundary(fused=False), ["all_reduce"])
        self.assertEqual(self._run_boundary(dtype=torch.float32), ["all_reduce"])

    def test_inplace_capture(self):
        self.assertEqual(self._run_boundary(capture=True), ["fused"])

    def test_read_residual(self):
        from sglang.srt.models.gemma4_causal import _Gemma4CpuReadout

        read = _Gemma4CpuReadout.create(
            Mock(side_effect=AssertionError("Unexpected post norm"))
        )
        residual = torch.randn(3, 32)
        expected = residual.clone()

        output, updated = read.read(residual, fixture.Norm())

        torch.testing.assert_close(output, expected * 2)
        torch.testing.assert_close(updated, expected)


if __name__ == "__main__":
    unittest.main()
