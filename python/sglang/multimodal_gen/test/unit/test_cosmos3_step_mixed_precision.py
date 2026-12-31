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
    AsyncTpPlan,
    PendingPartials,
)
from sglang.multimodal_gen.runtime.layers import linear
from sglang.multimodal_gen.runtime.layers.linear import (
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp8Config as HfModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.step_precision import (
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
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import cosmos3_async_tp as tp
from sglang.multimodal_gen.runtime.models.dits import cosmos3video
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
    @staticmethod
    def _decoder(config=None, tp_size=2):
        group = SimpleNamespace(
            world_size=tp_size, rank_in_group=0, device_group=object()
        )
        with (
            mock.patch.object(linear, "get_tp_group", return_value=group),
            mock.patch.object(cosmos3video, "get_tp_world_size", return_value=tp_size),
            mock.patch.object(
                cosmos3video, "USPAttention", return_value=torch.nn.Identity()
            ),
        ):
            layer = cosmos3video.Cosmos3GenDecoderLayer(
                hidden_size=4,
                num_attention_heads=tp_size,
                num_key_value_heads=tp_size,
                head_dim=2,
                intermediate_size=8,
                rms_norm_eps=1e-6,
                hidden_act="silu",
                layer_idx=0,
                quant_config=config,
            )
        return layer.bfloat16() if config is None else layer

    def test_async_tp_model_admission(self):
        model = object.__new__(cosmos3video.Cosmos3OmniTransformer)
        model._gen_layers_torch_compiled = False
        model.modelopt_fp8_checkpoint = True
        model.step_precision_controller = None
        self.assertIsNone(model.async_tp_mode)
        model.step_precision_controller = StepMixedPrecisionController(3, 3)
        with mock.patch.object(cosmos3video, "_fp8_gemm", return_value="fp8_scaled_mm"):
            self.assertEqual(model.async_tp_mode, "fp8")
        with mock.patch.object(cosmos3video, "_fp8_gemm", return_value=None):
            self.assertIsNone(model.async_tp_mode)
        model._gen_layers_torch_compiled = True
        self.assertIsNone(model.async_tp_mode)

        model._gen_layers_torch_compiled = model.modelopt_fp8_checkpoint = False
        self.assertIsNone(model.async_tp_mode)
        model.step_precision_controller = None
        layer = self._decoder()
        model.gen_layers = [layer]
        self.assertEqual(model.async_tp_mode, "bf16")
        layer.mlp.gate_up_proj.float()
        self.assertIsNone(model.async_tp_mode)
        layer.bfloat16()
        layer.cross_attention.to_out = torch.nn.Sequential(layer.cross_attention.to_out)
        self.assertIsNone(model.async_tp_mode)

    def test_tp2_fallback_preserves_wrapped_forward_and_hooks(self):
        layer = self._decoder()
        for op in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.mlp.act_fn,
        ):
            op._forward_method = op.forward_cuda
        row = layer.mlp.down_proj
        args = (layer, None, "bf16", row.tp_group, 4)
        self.assertTrue(tp._standard_layer(*args))
        with row.register_forward_hook(lambda *_: None):
            self.assertFalse(tp._standard_layer(*args))

        layer.mlp.down_proj = torch.nn.Identity()
        self.assertFalse(tp._standard_layer(*args))
        layer.mlp.down_proj.register_forward_hook(lambda _, args, out: (out + 1, None))
        x = torch.ones(2, 4)
        actual = tp.cosmos3_row_parallel(layer.mlp.down_proj, x, x)
        self.assertTrue(torch.equal(actual, x + 1))

    def test_w8a16_rounds_scale_before_multiplication(self):
        weight = torch.tensor([[3.0, 5.0, 7.0], [7.0, 5.0, 3.0]]).to(
            torch.float8_e4m3fn
        )
        # Exactly halfway between BF16 values. A float32 multiply before
        # rounding would change the result for these odd weights.
        for scale in (torch.tensor(1.00390625), torch.tensor([1.00390625, 2.0078125])):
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
        self.assertTrue(tp._supports_fp8_out(layer))
        for weight in (
            layer.weight.new_empty(1),
            layer.weight.new_empty(32, 32)[:, :16].t(),
            layer.weight.new_empty(32 * 16 + 1)[1:].view(32, 16).t(),
        ):
            with mock.patch.object(layer, "weight", weight):
                self.assertFalse(tp._supports_fp8_out(layer))
        layer.input_scale = None
        self.assertFalse(tp._supports_fp8_out(layer))

    def test_tp2_prepares_each_projection_once_per_step(self):
        layer = RowParallelLinear(
            32,
            32,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=ModelOptFp8Config(),
            tp_group=SimpleNamespace(world_size=2, rank_in_group=0),
        )
        layer.weight.fill_(1)
        layer.weight_scale.fill_(0.5)
        layer.input_scale.fill_(2)
        layer.quant_method.process_weights_after_loading(layer)
        controller = StepMixedPrecisionController(1, 1)
        install_step_mixed_precision([], [layer], controller)
        rows = torch.arange(7, dtype=torch.bfloat16)[:, None].expand(7, 16).contiguous()
        output = rows.new_empty(7, 32)
        expected = (rows.sum(dim=1, keepdim=True) * 0.5).expand_as(output)
        plan = AsyncTpPlan(4)

        def submit(layer, inputs, like, *, write_rows, plan):
            for region in plan.producer_slices(len(inputs)):
                write_rows(inputs[region], output[region])
            return PartialSum(output, torch.zeros_like(output))

        def gemm(a, b, sa, sb, *, out):
            out.copy_((a.float() @ b.float()) * sa * sb.reshape(-1))

        with (
            mock.patch.object(tp.ASYNC_TP, "submit", submit),
            mock.patch.object(
                tp,
                "static_quant_fp8",
                side_effect=lambda x, scale: ((x / scale).to(torch.float8_e4m3fn),),
            ) as quantize,
            mock.patch.object(tp, "_fp8_gemm", return_value="fp8_scaled_mm_out"),
            mock.patch.object(tp, "fp8_scaled_mm_out", side_effect=gemm) as write,
            mock.patch.object(
                tp,
                "dequantize_fp8_w8a16_weight",
                wraps=dequantize_fp8_w8a16_weight,
            ) as dequantize,
        ):
            for step in (0, 1):
                controller.set_step(step, 3)
                output.fill_(float("nan"))
                result = tp.cosmos3_row_parallel(layer, rows, output, plan=plan)
                self.assertTrue(torch.equal(result, expected))
                dequantize.assert_called_once()
            quantize.assert_called_once()
            self.assertEqual(
                [c.kwargs["out"].data_ptr() for c in write.call_args_list],
                [output[r].data_ptr() for r in plan.producer_slices(len(rows))],
            )

    def test_publishes_each_actual_chunk(self):
        # Seven rows yield four chunks (2 + 2 + 2 + 1). The last is implicit.
        for rows, expected in ((1, ()), (2, (1,)), (7, (1, 2, 3))):
            self.assertEqual(tp._band_plan(rows, chunks=6).publish_after, expected)

    @torch.no_grad()
    def test_async_tp_plans_for_request_quality_and_step_precision(self):
        args = SimpleNamespace(
            enable_async_tp=True, allow_bf16_reduced_precision_reduction=False
        )
        hidden = mock.Mock(is_cuda=True, device="cpu", dtype=torch.bfloat16)
        hidden.is_contiguous.return_value = True
        layers = [object(), object()]
        group = SimpleNamespace(world_size=2, device_group=object())

        def set_shape(rows, width):
            hidden.shape = (1, rows, width)
            hidden.numel.return_value = rows * width

        def plan(quality, controller=None):
            batch = SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))
            with set_forward_context(0, None, batch):
                return cosmos3video._plan_async_tp(layers, hidden, controller)

        def expected_plans(chunks):
            bands = AsyncTpPlan(chunks, tuple(range(1, chunks)))
            return [
                tp.LayerPlan(bands, bands),
                tp.LayerPlan(bands, AsyncTpPlan(chunks)),
            ]

        set_shape(10560, 4096)
        plans = expected_plans(6)

        with (
            mock.patch.multiple(
                cosmos3video,
                get_global_server_args=lambda: args,
                get_tp_world_size=lambda: group.world_size,
            ),
            mock.patch.multiple(
                tp,
                get_tp_group=lambda: group,
                _standard_layer=lambda *_: True,
                use_triton_w8a8_fp8_kernel=False,
            ),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(torch.distributed, "all_reduce") as vote,
            mock.patch.object(tp.ASYNC_TP, "ready", return_value=True),
            mock.patch.object(tp.ASYNC_TP.comm, "copy_stream", object()),
        ):
            self.assertIsNone(cosmos3video._plan_async_tp(layers, hidden, None))
            self.assertIsNone(plan("exact"))
            args.enable_async_tp = False
            self.assertIsNone(plan("high"))
            vote.assert_not_called()
            args.enable_async_tp = True
            fp8 = StepMixedPrecisionController(1, 1)
            for mode, controller in (("bf16", None), ("w8a8", fp8)):
                with self.subTest(mode=mode):
                    fp8.set_step(1, 3)
                    args.allow_bf16_reduced_precision_reduction = False
                    self.assertEqual(plan("lossless", controller), plans)
                    with mock.patch.object(tp.ASYNC_TP.comm, "copy_stream", None):
                        self.assertIsNone(plan("high", controller))
                    args.allow_bf16_reduced_precision_reduction = True
                    self.assertEqual(plan("high", controller), plans)
                    vote.reset_mock()
                    if mode == "bf16":
                        self.assertIsNone(plan("lossless"))
                        vote.assert_not_called()
                    else:
                        self.assertEqual(plan("lossless", controller), plans)
                        vote.assert_called_once()

            for width, rows, bf16_chunks, fp8_chunks in (
                (4096, 511, None, None),
                (4096, 512, 1, None),
                (4096, 920, 2, None),
                (4096, 1280, 2, 2),
                (5120, 767, 1, None),
                (5120, 768, 2, 2),
                (5120, 3072, 3, 3),
            ):
                set_shape(rows, width)
                for controller, chunks in ((None, bf16_chunks), (fp8, fp8_chunks)):
                    if chunks is None:
                        vote.reset_mock()
                        self.assertIsNone(plan("high", controller))
                        vote.assert_not_called()
                        continue
                    band = AsyncTpPlan(chunks, tuple(range(1, chunks)))
                    first, last = plan("high", controller)
                    self.assertEqual(first, tp.LayerPlan(band, band))
                    self.assertEqual(last.down, AsyncTpPlan(chunks))

            fp8.set_step(0, 3)
            vote.reset_mock()
            self.assertIsNone(plan("lossless", fp8))
            vote.assert_called_once()  # Ineligible ranks must still vote.
            edge = tp.LayerPlan(AsyncTpPlan(5), AsyncTpPlan(4))
            self.assertEqual(plan("high", fp8), [edge, edge])
            args.allow_bf16_reduced_precision_reduction = False
            self.assertEqual(plan("lossless", fp8), [edge, edge])
            set_shape(920, 4096)
            self.assertIsNone(plan("high", fp8))

            # TP4 changes the order of additions even with BF16 reduction disabled.
            group.world_size = 4
            set_shape(10560, 5120)
            with mock.patch.object(tp, "_shared_input_scales", return_value=False):
                for controller, step in ((None, 0), (fp8, 0), (fp8, 1)):
                    fp8.set_step(step, 3)
                    self.assertIsNone(plan("lossless", controller))
                    self.assertEqual(plan("high", controller), expected_plans(4))

    @torch.no_grad()
    def test_tp4_sharded_residual_and_next_column_scales(self):
        def norm(x, carry):
            return carry.add_(x), carry

        layers = [
            mock.Mock(input_layernorm=norm, post_attention_layernorm=norm)
            for _ in range(2)
        ]
        for layer, qkv, gate in zip(layers, (8.0, 2.0), (1.0, 4.0)):
            layer.cross_attention.to_qkv.input_scale = torch.tensor(qkv)
            layer.mlp.gate_up_proj.input_scale = torch.tensor(gate)
        x = torch.arange(32, dtype=torch.bfloat16).view(1, 16, 2)
        expected = x + 3
        group = SimpleNamespace(world_size=4, rank_in_group=1, device_group=object())
        # Rank 1 owns the last row of each band. This permutation is not its inverse.
        owners = (0, 2, 3, 1)

        def gather(local):
            torch.testing.assert_close(local, expected[0, 3::4].unsqueeze(1))
            return expected.view(4, 4, 1, 2).transpose(0, 1)[[0, 3, 1, 2]]

        with (
            mock.patch.multiple(
                tp,
                get_tp_group=lambda: group,
                _standard_layer=lambda *_: True,
                static_quant_fp8=lambda t, scale: (
                    (t / scale).to(torch.float8_e4m3fn),
                ),
            ),
            mock.patch.object(torch.distributed, "all_reduce"),
            mock.patch.object(tp.ASYNC_TP, "ready", return_value=True),
            mock.patch.object(
                tp.ASYNC_TP,
                "comm",
                SimpleNamespace(shard_ranks=owners, copy_stream=object()),
            ),
        ):
            group.all_gather = lambda s: torch.stack([s, s, s, s + 1])
            fallback = tp.plan_projections(layers, x, None, "w8a8", allowed=True)
            self.assertIsNone(fallback[0].attention.transform_shard)
            group.all_gather = lambda s: s.repeat(4)
            first, last = tp.plan_projections(layers, x, None, "w8a8", allowed=True)
            self.assertIsNone(last.down.transform_shard)
            for row in range(3, 16, 4):
                region = slice(row, row + 1)
                ref = x[0, region].clone()
                for plan, scale in (
                    (first.attention, 1),
                    (first.down, 2),
                    (last.attention, 4),
                ):
                    data = plan.transform_shard(region, torch.ones_like(ref))
                    ref += 1
                    quantized = (ref / scale).to(torch.float8_e4m3fn)
                    torch.testing.assert_close(data, quantized.view(torch.uint8))

            group.all_gather = gather
            torch.testing.assert_close(tp.gather_residual(x, 4), expected)

    def test_tp4_splits_queries_with_full_keys_and_values(self):
        attn = self._decoder(tp_size=4).cross_attention
        attn.to_out.weight.copy_(torch.eye(2).repeat(2, 1))
        q = torch.arange(14, dtype=torch.bfloat16).view(1, 7, 1, 2)
        k, v = q[:, :3], q[:, 1:4]
        residual = q.new_empty(1, 7, 4)

        def attend(query, keys, values):
            self.assertIs(keys, k)
            self.assertIs(values, v)
            return query

        def submit(layer, hidden, like, *, write_rows, plan):
            out = torch.empty_like(like).view(7, 4)
            for rows in plan.producer_slices(7):
                write_rows(hidden[0, rows], out[rows])
            return out

        attn.attn.forward = attend
        with mock.patch.object(tp.ASYNC_TP, "submit", submit):
            out = tp.project_attention_rows(
                attn, q, k, v, residual, tp._band_plan(7, chunks=4)
            )
        torch.testing.assert_close(out, q.flatten(2).repeat(1, 1, 2))

    def test_tp2_requires_a_common_precision_mode(self):
        group = SimpleNamespace(device_group=object())

        def peer_uses_w8a8(modes, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            modes[0] = modes[2] = 0

        with mock.patch.object(torch.distributed, "all_reduce", peer_uses_w8a8):
            for mode in ("bf16", "w8a8", "w8a16"):
                self.assertEqual(
                    tp._agree_on_mode(group, "cpu", True, mode),
                    mode == "w8a8",
                )
            self.assertFalse(tp._agree_on_mode(group, "cpu", False, "w8a8"))

    def test_tp2_consumes_each_band_before_waiting_for_next(self):
        residual = torch.arange(32, dtype=torch.bfloat16).view(2, 4, 4)
        expected = residual + 2
        column = self._decoder().mlp.gate_up_proj
        column.weight.copy_(torch.eye(4).repeat(2, 1))
        # Poison each source range immediately after its callback. A deferred
        # projection would read NaNs instead of the normalized rows.
        normalized = residual.new_empty(2, 4)
        ones = torch.ones_like(normalized)

        def consume(callback):
            for start in range(0, 8, 2):
                region = slice(start, start + 2)
                callback(region, PartialSum(ones, ones))
                normalized.fill_(float("nan"))

        def norm(rows, carry):
            carry.add_(rows)
            normalized.copy_(carry * 2)
            return normalized, carry

        output = tp.project_ready_rows(
            SimpleNamespace(consume=consume), norm, column, residual
        )
        self.assertTrue(torch.equal(residual, expected))
        self.assertTrue(torch.equal(output, expected.repeat(1, 1, 2) * 2))

    def test_tp2_mlp_finishes_each_band_and_updates_residual_once(self):
        for config in (None, ModelOptFp8Config()):
            with self.subTest(fp8=config is not None):
                self._check_tp2_mlp_handoff(config)

    def _check_tp2_mlp_handoff(self, config):
        layer = self._decoder(config)
        up, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
        if config is None:
            up.weight.copy_(torch.eye(4).repeat(2, 1))
            down.weight.copy_(torch.eye(4).roll(1, dims=0))
        else:
            install_step_mixed_precision(
                [], [layer], StepMixedPrecisionController(0, 0)
            )

        x = torch.arange(44, dtype=torch.bfloat16).remainder(16).view(1, 11, 4)
        plan = tp.LayerPlan(tp._band_plan(11, 6), AsyncTpPlan(6))
        projections = []

        def consume_into(projection, like, *, plan, write_rows):
            self.assertIs(projection, down)
            self.assertEqual(plan, AsyncTpPlan(6))
            rows = x.flatten(0, 1)
            output = torch.empty_like(like).view_as(rows)
            for region in plan.producer_slices(len(rows)):
                parts = PartialSum(rows[region], rows[region])
                write_rows(region, parts, output[region])
            return PartialSum(output, output)

        def project_fp8(proj, rows, dst):
            projections.append(("up" if proj is up else "down", len(rows)))
            dst.copy_(rows.repeat(1, 2) if proj is up else rows.roll(1, dims=-1))

        pending = mock.Mock(spec=PendingPartials, can_chain=True)
        pending.consume_into.side_effect = consume_into
        layer.cross_attention.forward = mock.Mock(return_value=pending)
        layer.input_layernorm.forward = lambda t: t
        layer.post_attention_layernorm.forward = lambda t, r: (r.add_(t) * 2, r)
        layer.mlp.act_fn.forward = lambda t: t[:, :4] + 1
        with (
            mock.patch.object(tp, "static_quant_fp8", lambda t, scale: (t,)),
            mock.patch.object(tp, "_write_fp8_rows", project_fp8),
        ):
            actual, carry = layer(
                x.clone(), None, None, None, None, False, tp_plan=plan
            )
        if config is not None:
            self.assertEqual(
                projections, [("up", 2), ("down", 2)] * 5 + [("up", 1), ("down", 1)]
            )
        self.assertTrue(torch.equal(carry, x * 3))
        self.assertTrue(torch.equal(actual, (x.roll(1, dims=-1) * 6 + 1) * 2))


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
        # ModelOptFp8LinearMethod class (modelopt/config.py); the installer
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
