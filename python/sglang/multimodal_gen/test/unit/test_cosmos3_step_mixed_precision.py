# SPDX-License-Identifier: Apache-2.0
"""Unit tests for step-based W8A8/W8A16 mixed precision on ModelOpt FP8."""

import copy
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.multimodal_gen.runtime.distributed.device_communicators.async_tp import (
    AsyncTp,
    AsyncTpPlan,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8 import (
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8_step_precision import (
    GENERATION_PATH,
    REASONER_PATH,
    StepMixedPrecisionController,
    StepMixedPrecisionFp8LinearMethod,
    StepPolicy,
    dequantize_fp8_w8a16_weight,
    install_step_mixed_precision,
    read_checkpoint_step_policy,
    resolve_step_policy,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp8Config as HfModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import cosmos3_async_tp
from sglang.test.test_utils import CustomTestCase

# The published checkpoint schema (transformer/config.json,
# quantization_config.runtime.diffusion_step_policy), shared with vLLM-Omni.
CHECKPOINT_POLICY = {
    "schema_version": 1,
    "type": "first_last_n",
    "index_space": "denoising_loop_iteration",
    "scope": ["transformer"],
    "default_mode": "native",
    "first_steps": {"count": 3, "mode": "a16"},
    "last_steps": {"count": 3, "mode": "a16"},
    "overlap": "a16",
    "reasoner": "a16",
}


def _quant_config_with_policy(policy: dict) -> dict:
    return {"quant_algo": "FP8", "runtime": {"diffusion_step_policy": policy}}


def _make_loaded_fp8_linear(
    in_features: int = 32, out_features: int = 16
) -> tuple[ReplicatedLinear, torch.Tensor, torch.Tensor]:
    """Build a ReplicatedLinear as the loader would leave it post-load.

    Returns the layer plus the raw FP8 weight and per-tensor scale used to
    fill it, for computing the expected W8A16 output.
    """
    layer = ReplicatedLinear(
        in_features,
        out_features,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=ModelOptFp8Config(),
        prefix="gen_layers.0.self_attn.to_qkv",
    )
    w16 = torch.randn(out_features, in_features, dtype=torch.float32) / 8
    scale = (w16.abs().max() / 448.0).reshape(())
    w_fp8 = (w16 / scale).to(torch.float8_e4m3fn)
    layer.weight.data.copy_(w_fp8)
    layer.weight_scale.data.fill_(scale.item())
    layer.input_scale.data.fill_(1.0)
    layer.quant_method.process_weights_after_loading(layer)
    return layer, w_fp8, scale


class TestCheckpointPolicyParsing(unittest.TestCase):
    def test_valid_policy_parses(self):
        policy = read_checkpoint_step_policy(
            _quant_config_with_policy(CHECKPOINT_POLICY)
        )
        self.assertEqual(
            policy, StepPolicy(first_steps=3, last_steps=3, reasoner_a16=True)
        )

    def test_reasoner_native(self):
        raw = copy.deepcopy(CHECKPOINT_POLICY)
        raw["reasoner"] = "native"
        raw["first_steps"]["count"] = 1
        policy = read_checkpoint_step_policy(_quant_config_with_policy(raw))
        self.assertEqual(
            policy, StepPolicy(first_steps=1, last_steps=3, reasoner_a16=False)
        )

    def test_missing_metadata_returns_none(self):
        self.assertIsNone(read_checkpoint_step_policy(None))
        self.assertIsNone(read_checkpoint_step_policy({"quant_algo": "FP8"}))
        self.assertIsNone(
            read_checkpoint_step_policy({"quant_algo": "FP8", "runtime": {}})
        )

    def test_scope_without_transformer_returns_none(self):
        raw = copy.deepcopy(CHECKPOINT_POLICY)
        raw["scope"] = ["vae"]
        self.assertIsNone(read_checkpoint_step_policy(_quant_config_with_policy(raw)))

    def test_malformed_policy_fails_closed(self):
        cases = [
            ("schema_version", 2),
            ("type", "sigmoid"),
            ("index_space", "sigma"),
            ("default_mode", "a16"),
            ("overlap", "native"),
            ("reasoner", "a8"),
            ("first_steps", {"count": -1, "mode": "a16"}),
            ("first_steps", {"count": 3, "mode": "a8"}),
            ("first_steps", {"count": 3}),
            ("scope", []),
        ]
        for field, bad_value in cases:
            raw = copy.deepcopy(CHECKPOINT_POLICY)
            raw[field] = bad_value
            with self.subTest(field=field):
                with self.assertRaises((ValueError, TypeError)):
                    read_checkpoint_step_policy(_quant_config_with_policy(raw))
        raw = copy.deepcopy(CHECKPOINT_POLICY)
        raw["surprise"] = 1
        with self.assertRaises(ValueError):
            read_checkpoint_step_policy(_quant_config_with_policy(raw))
        raw = copy.deepcopy(CHECKPOINT_POLICY)
        del raw["reasoner"]
        with self.assertRaises(ValueError):
            read_checkpoint_step_policy(_quant_config_with_policy(raw))


class TestPolicyResolution(unittest.TestCase):
    def _clean_environ(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in (
            "SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION",
            "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS",
            "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS",
        ):
            os.environ.pop(name, None)

    def test_checkpoint_policy_enables(self):
        self._clean_environ()
        raw = copy.deepcopy(CHECKPOINT_POLICY)
        raw["first_steps"]["count"] = 1
        raw["last_steps"]["count"] = 2
        raw["reasoner"] = "native"
        policy, source = resolve_step_policy(_quant_config_with_policy(raw))
        self.assertEqual(
            policy, StepPolicy(first_steps=1, last_steps=2, reasoner_a16=False)
        )
        self.assertEqual(source, "checkpoint")

    def test_off_without_checkpoint_policy(self):
        # The checkpoint owns the behavior: no diffusion_step_policy means
        # mixed precision must not run.
        self._clean_environ()
        policy, source = resolve_step_policy({"quant_algo": "FP8"})
        self.assertIsNone(policy)
        self.assertEqual(source, "checkpoint carries no diffusion_step_policy")

    def test_explicit_env_force_enables_without_checkpoint_policy(self):
        self._clean_environ()
        os.environ["SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS"] = "2"
        policy, source = resolve_step_policy({"quant_algo": "FP8"})
        self.assertEqual(
            policy, StepPolicy(first_steps=2, last_steps=3, reasoner_a16=True)
        )
        self.assertIn("env vars", source)

    def test_explicit_env_overrides_checkpoint_policy(self):
        self._clean_environ()
        os.environ["SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS"] = "5"
        policy, source = resolve_step_policy(
            _quant_config_with_policy(CHECKPOINT_POLICY)
        )
        self.assertEqual(
            policy, StepPolicy(first_steps=5, last_steps=3, reasoner_a16=True)
        )
        self.assertIn("env override of first_steps", source)

    def test_kill_switch_disables(self):
        self._clean_environ()
        os.environ["SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION"] = "0"
        policy, source = resolve_step_policy(
            _quant_config_with_policy(CHECKPOINT_POLICY)
        )
        self.assertIsNone(policy)
        self.assertIn("disabled", source)


class TestStepPolicyDispatch(unittest.TestCase):
    def test_edge_steps_select_high_precision(self):
        controller = StepMixedPrecisionController(first_steps=3, last_steps=3)
        selected = []
        for step in range(10):
            controller.set_step(step_index=step, num_steps=10)
            selected.append(controller.high_precision)
        self.assertEqual(
            selected,
            [True, True, True, False, False, False, False, True, True, True],
        )

    def test_single_step_schedule_stays_base_precision(self):
        controller = StepMixedPrecisionController(first_steps=3, last_steps=3)
        controller.set_step(step_index=0, num_steps=1)
        self.assertFalse(controller.high_precision)

    def test_reasoner_path_is_static(self):
        controller = StepMixedPrecisionController(
            first_steps=1, last_steps=1, reasoner_a16=False
        )
        controller.set_step(step_index=0, num_steps=10)
        self.assertTrue(controller.use_high_precision(GENERATION_PATH))
        self.assertFalse(controller.use_high_precision(REASONER_PATH))
        controller = StepMixedPrecisionController(
            first_steps=0, last_steps=0, reasoner_a16=True
        )
        controller.set_step(step_index=5, num_steps=10)
        self.assertFalse(controller.use_high_precision(GENERATION_PATH))
        self.assertTrue(controller.use_high_precision(REASONER_PATH))

    def test_reset_returns_to_base_precision(self):
        controller = StepMixedPrecisionController(first_steps=1, last_steps=0)
        controller.set_step(step_index=0, num_steps=4)
        self.assertTrue(controller.high_precision)
        controller.reset()
        self.assertFalse(controller.high_precision)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            StepMixedPrecisionController(first_steps=-1, last_steps=0)
        controller = StepMixedPrecisionController(first_steps=1, last_steps=1)
        with self.assertRaises(ValueError):
            controller.set_step(step_index=0, num_steps=0)
        with self.assertRaises(IndexError):
            controller.set_step(step_index=5, num_steps=5)


class TestCosmos3AsyncTP(CustomTestCase):
    def test_async_tp_requires_a_step_policy_for_fp8(self):
        from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
            Cosmos3OmniTransformer,
        )

        model = object.__new__(Cosmos3OmniTransformer)
        model._gen_layers_torch_compiled = False
        model.modelopt_fp8_checkpoint = True
        model.step_precision_controller = None
        self.assertIsNone(model.async_tp_mode)
        model.step_precision_controller = StepMixedPrecisionController(
            first_steps=3, last_steps=3
        )
        self.assertEqual(model.async_tp_mode, "fp8")
        model.modelopt_fp8_checkpoint = False
        self.assertIsNone(model.async_tp_mode)
        model.modelopt_fp8_checkpoint = True
        model._gen_layers_torch_compiled = True
        self.assertIsNone(model.async_tp_mode)

    def test_async_tp_bf16_uses_native_weights_for_uneven_slices(self):
        from sglang.multimodal_gen.runtime.layers import linear
        from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
            Cosmos3GatedMLP,
            Cosmos3OmniTransformer,
        )

        group = SimpleNamespace(world_size=2, rank_in_group=0)
        with mock.patch.object(linear, "get_tp_group", return_value=group):
            mlp = Cosmos3GatedMLP(4, 8).bfloat16()
        model = object.__new__(Cosmos3OmniTransformer)
        model.modelopt_fp8_checkpoint = model._gen_layers_torch_compiled = False
        model.step_precision_controller = None
        attn = SimpleNamespace(to_qkv=mlp.gate_up_proj, to_out=mlp.down_proj)
        model.gen_layers = [SimpleNamespace(mlp=mlp, cross_attention=attn)]
        self.assertEqual(model.async_tp_mode, "bf16")

        hidden = torch.arange(28, dtype=torch.bfloat16).view(7, 4)
        row, column = mlp.down_proj, mlp.gate_up_proj
        row.weight.copy_(torch.eye(4))
        column.weight.fill_(0.5)
        plan = cosmos3_async_tp._band_plan(len(hidden))
        chunks = plan.producer_slices(len(hidden))
        write = cosmos3_async_tp._projector(row, hidden.dtype)
        output = torch.empty_like(hidden)
        for chunk in chunks:
            write(hidden[chunk], output[chunk])
        torch.testing.assert_close(
            output, row.apply_quant_method(hidden)[0], rtol=0, atol=0
        )

        expected, _ = column(hidden)
        output = torch.empty_like(expected)
        write = cosmos3_async_tp._projector(column, hidden.dtype)
        for chunk in chunks:
            write(hidden[chunk], output[chunk])
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        attn.to_out = torch.nn.Sequential(row)
        self.assertIsNone(model.async_tp_mode)
        attn.to_out = row
        column.float()
        self.assertIsNone(model.async_tp_mode)

    def test_w8a16_rounds_scale_before_multiplication(self):
        weight = torch.tensor([[3.0, 5.0, 7.0], [7.0, 5.0, 3.0]]).to(
            torch.float8_e4m3fn
        )
        # Halfway between adjacent BF16 values. Multiplying in FP32 and
        # casting afterwards would round the products differently.
        for scale in (torch.tensor(1.00390625), torch.tensor([1.00390625, 2.0078125])):
            with self.subTest(scale=scale):
                layer = SimpleNamespace(weight=weight.t(), weight_scale=scale)
                result = dequantize_fp8_w8a16_weight(layer, torch.bfloat16)
                expected = weight.bfloat16() * scale.bfloat16().reshape(-1, 1)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_tp2_fp8_out_layout(self):
        layer = SimpleNamespace(
            weight=torch.empty((32, 16), dtype=torch.float8_e4m3fn).t(),
            input_scale=torch.tensor(1.0),
            weight_scale=torch.ones(32, 1),
            input_size_per_partition=16,
            output_size_per_partition=32,
        )
        self.assertTrue(cosmos3_async_tp._supports_fp8_out(layer))
        # Reject offload placeholders and unsupported views before the TP vote.
        for weight in (
            layer.weight.new_empty(1),
            layer.weight.new_empty(32, 32)[:, :16].t(),
            layer.weight.new_empty(32 * 16 + 1)[1:].view(32, 16).t(),
        ):
            with self.subTest(shape=weight.shape, stride=weight.stride()):
                with mock.patch.object(layer, "weight", weight):
                    self.assertFalse(cosmos3_async_tp._supports_fp8_out(layer))
        with mock.patch.object(layer, "input_scale", None):
            self.assertFalse(cosmos3_async_tp._supports_fp8_out(layer))

    def test_tp2_prepares_each_projection_once_per_step(self):
        layer = RowParallelLinear(
            32,
            32,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=ModelOptFp8Config(),
            tp_group=SimpleNamespace(world_size=2, rank_in_group=0),
        )
        layer.weight.data.copy_(torch.ones_like(layer.weight, dtype=torch.float32))
        layer.weight_scale.data.fill_(0.5)
        layer.input_scale.data.fill_(1)
        layer.quant_method.process_weights_after_loading(layer)
        controller = StepMixedPrecisionController(first_steps=1, last_steps=1)
        install_step_mixed_precision([], [layer], controller)
        rows = torch.ones(7, 16, dtype=torch.bfloat16)
        output = torch.empty(7, 32, dtype=rows.dtype)
        quantized = rows.to(torch.float8_e4m3fn)

        def submit(layer, inputs, like, *, write_rows, plan):
            for region in plan.producer_slices(len(inputs)):
                write_rows(inputs[region], output[region])
            return PartialSum(output, torch.zeros_like(output))

        with (
            mock.patch.object(cosmos3_async_tp.ASYNC_TP, "submit", submit),
            mock.patch.object(
                cosmos3_async_tp, "static_quant_fp8", return_value=(quantized,)
            ) as quantize,
            mock.patch.object(cosmos3_async_tp, "fp8_scaled_mm_out") as gemm,
            mock.patch.object(
                cosmos3_async_tp,
                "dequantize_fp8_w8a16_weight",
                wraps=dequantize_fp8_w8a16_weight,
            ) as dequantize,
        ):
            for step in range(3):
                controller.set_step(step_index=step, num_steps=3)
                output.fill_(float("nan"))
                dequantize.reset_mock()
                result = cosmos3_async_tp.cosmos3_row_parallel(
                    layer, rows, output, plan=AsyncTpPlan(4)
                )
                if step == 1:
                    dequantize.assert_not_called()
                    quantize.assert_called_once()
                    self.assertTrue(torch.equal(quantize.call_args.args[0], rows))
                    self.assertIs(quantize.call_args.args[1], layer.input_scale)
                else:
                    dequantize.assert_called_once_with(layer, rows.dtype)
                    self.assertTrue(
                        torch.equal(result, layer.apply_quant_method(rows)[0])
                    )
        self.assertEqual(gemm.call_count, 4)
        for call, region in zip(gemm.call_args_list, AsyncTpPlan(4).producer_slices(7)):
            self.assertEqual(call.args[0].data_ptr(), quantized[region].data_ptr())
            self.assertEqual(
                call.args[1:], (layer.weight, layer.input_scale, layer.weight_scale)
            )
            self.assertEqual(call.kwargs["out"].data_ptr(), output[region].data_ptr())

    def test_publishes_each_actual_chunk(self):
        # Five rows split into 2 + 2 + 1, so chunk 3 is already the final one.
        for rows, expected in ((1, ()), (2, (1,)), (5, (1, 2)), (10560, (1, 2, 3))):
            with self.subTest(rows=rows):
                self.assertEqual(
                    cosmos3_async_tp._band_plan(rows).publish_after, expected
                )

    @torch.no_grad()
    def test_async_tp_plans_for_request_quality_and_step_precision(self):
        from sglang.multimodal_gen.runtime.models.dits import cosmos3video

        args = SimpleNamespace(
            enable_async_tp=True, allow_bf16_reduced_precision_reduction=False
        )
        hidden = mock.Mock(
            is_cuda=True, device="cpu", dtype=torch.bfloat16, shape=(10560, 4)
        )
        hidden.numel.return_value = 10560 * 4
        hidden.is_contiguous.return_value = True
        layers = [object(), object()]

        def plan(quality, controller=None):
            batch = SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))
            with set_forward_context(0, None, batch):
                return cosmos3video._plan_async_tp(layers, hidden, controller)

        def check_bands(push, controller=None):
            with mock.patch.object(cosmos3_async_tp.ASYNC_TP.comm, "copy_stream", None):
                pull = plan("lossless", controller)
            for plans, split in (
                (push, AsyncTpPlan(6, (1, 2, 3, 4, 5))),
                (pull, AsyncTpPlan(4, (1, 2, 3))),
            ):
                self.assertEqual(plans[0].attention, split)
                self.assertEqual(plans[0].down, split)
                self.assertEqual(plans[-1].down, AsyncTpPlan(split.chunks))

        with (
            mock.patch.multiple(
                cosmos3video,
                get_global_server_args=lambda: args,
                get_tp_world_size=lambda: 2,
            ),
            mock.patch.multiple(
                cosmos3_async_tp,
                get_tp_group=mock.Mock(),
                _standard_layer=lambda *_: True,
                use_triton_w8a8_fp8_kernel=False,
            ),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(torch.distributed, "all_reduce") as vote,
            mock.patch.object(cosmos3_async_tp.ASYNC_TP, "ready", return_value=True),
            mock.patch.object(cosmos3_async_tp.ASYNC_TP.comm, "copy_stream", object()),
        ):
            self.assertIsNone(cosmos3video._plan_async_tp(layers, hidden, None))
            self.assertIsNone(plan("exact"))
            args.enable_async_tp = False
            self.assertIsNone(plan("high"))
            vote.assert_not_called()
            args.enable_async_tp = True

            plans = plan("lossless")
            self.assertEqual(vote.call_args.args[0].tolist(), [1, 0, 0])
            check_bands(plans)
            args.allow_bf16_reduced_precision_reduction = True
            vote.reset_mock()
            self.assertIsNone(plan("lossless"))
            vote.assert_called_once()
            self.assertFalse(vote.call_args.args[0].any())
            self.assertEqual(plan("high"), plans)

            controller = StepMixedPrecisionController(first_steps=1, last_steps=1)
            for step, precision in enumerate(("w8a16", "w8a8", "w8a16")):
                controller.set_step(step_index=step, num_steps=3)
                with self.subTest(step=step):
                    args.allow_bf16_reduced_precision_reduction = False
                    plans = plan("lossless", controller)
                    self.assertEqual(
                        vote.call_args.args[0].tolist(),
                        [0, 1, 0] if precision == "w8a8" else [0, 0, 1],
                    )
                    if precision == "w8a8":
                        check_bands(plans, controller)
                    else:
                        self.assertEqual(plans[0].attention, AsyncTpPlan(5))
                        self.assertEqual(plans[0].down, AsyncTpPlan(4))
                        self.assertEqual(plans[-1].down, AsyncTpPlan(4))
                    args.allow_bf16_reduced_precision_reduction = True
                    self.assertEqual(plan("high", controller), plans)
                    self.assertEqual(
                        plan("lossless", controller),
                        plans if precision == "w8a8" else None,
                    )

    def test_tp2_fallback_preserves_wrapped_forward_and_hooks(self):
        class WrappedProjection(torch.nn.Module):
            def forward(self, x):
                return x + 1, None

        layer = WrappedProjection()
        layer.register_forward_hook(lambda _, args, result: (result[0] * 2, None))
        hidden = torch.ones(2, 3, dtype=torch.bfloat16)
        expected = torch.full_like(hidden, 4)
        output_plan = cosmos3_async_tp._band_plan(len(hidden))
        for plan in (None, output_plan):
            with self.subTest(plan=plan):
                actual = cosmos3_async_tp.cosmos3_row_parallel(
                    layer, hidden, hidden, plan=plan
                )
                self.assertTrue(torch.equal(actual, expected))

    def test_tp2_requires_a_common_precision_mode(self):
        group = SimpleNamespace(device_group=object())

        def peer_uses_w8a8(modes, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            modes[0] = modes[2] = 0

        with mock.patch.object(torch.distributed, "all_reduce", peer_uses_w8a8):
            for mode in ("bf16", "w8a8", "w8a16"):
                self.assertEqual(
                    cosmos3_async_tp._agree_on_mode(group, "cpu", True, mode),
                    mode == "w8a8",
                )
            self.assertFalse(
                cosmos3_async_tp._agree_on_mode(group, "cpu", False, "w8a8")
            )

    def test_tp2_consumes_each_band_before_waiting_for_next(self):
        residual = torch.arange(24, dtype=torch.bfloat16).view(2, 4, 3)
        partial = torch.arange(24, dtype=torch.bfloat16).view(8, 3) + 1
        expected = residual + partial.view_as(residual)
        column = SimpleNamespace(output_size_per_partition=2)
        projected = []

        def consume(callback):
            for start in range(0, 8, 2):
                region = slice(start, start + 2)
                callback(
                    region,
                    PartialSum(partial[region] - 1, torch.ones_like(partial[region])),
                )
                self.assertEqual(sum(projected), region.stop)
                self.assertTrue(
                    torch.equal(
                        residual.view(8, 3)[region], expected.view(8, 3)[region]
                    )
                )

        def norm(rows, carry):
            carry.add_(rows)
            return carry * 2, carry

        def write_rows(rows, out):
            projected.append(len(rows))
            out.copy_(rows[:, :2])

        bands = SimpleNamespace(consume=consume)
        with mock.patch.object(cosmos3_async_tp, "_projector", return_value=write_rows):
            output = cosmos3_async_tp.project_ready_rows(bands, norm, column, residual)
        self.assertEqual(projected, [2, 2, 2, 2])
        torch.testing.assert_close(output, expected[..., :2] * 2, rtol=0, atol=0)

    def test_tp2_mlp_finishes_each_band_and_updates_residual_once(self):
        for precision in ("bf16", "w8a8"):
            with self.subTest(precision=precision):
                self._check_tp2_mlp_handoff(precision)

    def _check_tp2_mlp_handoff(self, precision):
        from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
            Cosmos3GenDecoderLayer,
        )

        x = torch.arange(22, dtype=torch.bfloat16).view(1, 11, 2)
        # Loop back the two IPC slots to simulate an identical peer.
        state = AsyncTp()
        comm = state.comm
        comm.memops, comm.copy_stream = mock.Mock(), mock.Mock()
        recv = x.new_zeros((2, x.numel()))
        comm.buffers[x.dtype] = recv, recv, torch.zeros_like(recv)
        group = SimpleNamespace(device_group=comm.group, world_size=2, rank_in_group=0)
        config = ModelOptFp8Config() if precision == "w8a8" else None
        down = RowParallelLinear(
            4, 2, bias=False, params_dtype=x.dtype, quant_config=config, tp_group=group
        )
        up = MergedColumnParallelLinear(
            2,
            [4, 4],
            bias=False,
            params_dtype=x.dtype,
            quant_config=config,
            tp_group=group,
        )
        if config is not None:
            controller = StepMixedPrecisionController(first_steps=0, last_steps=0)
            install_step_mixed_precision([], [up, down], controller)
        else:
            up.weight.copy_(torch.eye(2).repeat(2, 1))
            down.weight.copy_(torch.eye(2))

        attention = cosmos3_async_tp._band_plan(11, 6)
        final = AsyncTpPlan(6)
        projections = []
        mlp = SimpleNamespace(
            gate_up_proj=up, down_proj=down, act_fn=lambda t: t[:, :2] + 1
        )

        def project_fp8(layer, rows, dst):
            projections.append(("up" if layer is up else "down", len(rows)))
            dst.copy_(rows.repeat(1, 2) if layer is up else rows)

        with (
            mock.patch.object(state, "ready", return_value=True),
            mock.patch.object(torch.cuda, "current_stream"),
            mock.patch.object(torch.cuda, "stream"),
            mock.patch.object(
                cosmos3_async_tp, "_projector", wraps=cosmos3_async_tp._projector
            ) as prepare,
            mock.patch.object(
                cosmos3_async_tp, "static_quant_fp8", lambda t, scale: (t,)
            ),
            mock.patch.object(cosmos3_async_tp, "_write_fp8_rows", project_fp8),
        ):
            pending = state.submit(
                down,
                x,
                x,
                plan=attention,
                write_rows=lambda rows, dst: dst.copy_(rows),
            )
            layer = SimpleNamespace(
                input_layernorm=lambda t: t,
                cross_attention=lambda *args, **kwargs: pending,
                post_attention_layernorm=lambda t, r: (r.add_(t) * 2, r),
                mlp=mlp,
            )
            actual, carry = Cosmos3GenDecoderLayer.forward(
                layer,
                x.clone(),
                None,
                None,
                None,
                None,
                False,
                tp_plan=cosmos3_async_tp.LayerPlan(attention, final),
            )
        self.assertEqual(
            prepare.call_args_list, [mock.call(up, x.dtype), mock.call(down, x.dtype)]
        )
        if precision == "w8a8":
            self.assertEqual(
                projections, [("up", 2), ("down", 2)] * 5 + [("up", 1), ("down", 1)]
            )
        self.assertTrue(torch.equal(carry, x * 3))
        self.assertTrue(torch.equal(actual, (x * 6 + 1) * 2))


class TestInstallAndDispatch(unittest.TestCase):
    def test_install_wraps_only_modelopt_fp8_linears(self):
        fp8_layer, _, _ = _make_loaded_fp8_linear()
        bf16_layer = ReplicatedLinear(
            8, 8, bias=False, params_dtype=torch.bfloat16, prefix="norm_out"
        )
        root = torch.nn.ModuleList([fp8_layer, bf16_layer])
        controller = StepMixedPrecisionController(first_steps=3, last_steps=3)
        reasoner_wrapped, generation_wrapped = install_step_mixed_precision(
            reasoner_modules=[], generation_modules=[root], controller=controller
        )
        self.assertEqual((reasoner_wrapped, generation_wrapped), (0, 1))
        self.assertIsInstance(fp8_layer.quant_method, StepMixedPrecisionFp8LinearMethod)
        self.assertEqual(fp8_layer.quant_method.path, GENERATION_PATH)
        self.assertNotIsInstance(
            bf16_layer.quant_method, StepMixedPrecisionFp8LinearMethod
        )

    def test_w8a16_matches_dequantized_reference(self):
        layer, w_fp8, scale = _make_loaded_fp8_linear()
        controller = StepMixedPrecisionController(first_steps=1, last_steps=0)
        install_step_mixed_precision(
            reasoner_modules=[], generation_modules=[layer], controller=controller
        )
        controller.set_step(step_index=0, num_steps=4)
        self.assertTrue(controller.high_precision)

        x = torch.randn(5, layer.input_size, dtype=torch.bfloat16)
        out, _ = layer(x)
        expected = torch.nn.functional.linear(
            x, w_fp8.to(torch.bfloat16) * scale.to(torch.bfloat16)
        )
        torch.testing.assert_close(out, expected)

    def test_install_wraps_hf_quant_config_variant(self):
        # The `modelopt_fp8` hf_quant_config path uses a different
        # ModelOptFp8LinearMethod class (modelopt_quant.py); the installer
        # must wrap it too and the shared W8A16 dequant must hold.
        layer = ReplicatedLinear(
            32,
            16,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=HfModelOptFp8Config(is_checkpoint_fp8_serialized=True),
            prefix="gen_layers.0.self_attn.to_qkv",
        )
        w16 = torch.randn(16, 32, dtype=torch.float32) / 8
        scale = (w16.abs().max() / 448.0).reshape(())
        w_fp8 = (w16 / scale).to(torch.float8_e4m3fn)
        layer.weight.data.copy_(w_fp8)
        # Emulate this method's post-load state (its real pass needs CUDA
        # quant kernels): transposed FP8 view plus collapsed scalar scales.
        layer.weight.data = layer.weight.data.t()
        layer.weight_scale.data = scale.clone()
        layer.input_scale.data = torch.ones(())

        controller = StepMixedPrecisionController(first_steps=1, last_steps=0)
        _, generation_wrapped = install_step_mixed_precision(
            reasoner_modules=[], generation_modules=[layer], controller=controller
        )
        self.assertEqual(generation_wrapped, 1)
        controller.set_step(step_index=0, num_steps=4)

        x = torch.randn(5, 32, dtype=torch.bfloat16)
        out, _ = layer(x)
        expected = torch.nn.functional.linear(
            x, w_fp8.to(torch.bfloat16) * scale.to(torch.bfloat16)
        )
        torch.testing.assert_close(out, expected)

    def test_reasoner_native_dispatches_to_w8a8_on_edge_steps(self):
        layer, _, _ = _make_loaded_fp8_linear()
        controller = StepMixedPrecisionController(
            first_steps=1, last_steps=1, reasoner_a16=False
        )
        install_step_mixed_precision(
            reasoner_modules=[layer], generation_modules=[], controller=controller
        )
        self.assertEqual(layer.quant_method.path, REASONER_PATH)
        base = layer.quant_method.base_method

        x = torch.randn(2, layer.input_size, dtype=torch.bfloat16)
        with mock.patch.object(
            base, "apply", return_value=torch.zeros(2, layer.output_size)
        ) as base_apply:
            controller.set_step(step_index=0, num_steps=6)
            layer(x)
            base_apply.assert_called_once()

    def test_base_steps_dispatch_to_w8a8_method(self):
        layer, _, _ = _make_loaded_fp8_linear()
        controller = StepMixedPrecisionController(first_steps=1, last_steps=1)
        install_step_mixed_precision(
            reasoner_modules=[], generation_modules=[layer], controller=controller
        )
        base = layer.quant_method.base_method
        self.assertIsInstance(base, ModelOptFp8LinearMethod)

        x = torch.randn(2, layer.input_size, dtype=torch.bfloat16)
        with mock.patch.object(
            base, "apply", return_value=torch.zeros(2, layer.output_size)
        ) as base_apply:
            controller.set_step(step_index=2, num_steps=6)
            layer(x)
            base_apply.assert_called_once()
            base_apply.reset_mock()
            # Edge step: the W8A16 path runs and the base method is bypassed.
            controller.set_step(step_index=5, num_steps=6)
            layer(x)
            base_apply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
