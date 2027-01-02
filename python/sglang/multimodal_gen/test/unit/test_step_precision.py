# SPDX-License-Identifier: Apache-2.0
"""Per-step precision (SamplingParams.step_precision): schedule, linears, stage."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.sampling_params import (
    SamplingParams,
    StepPrecision,
    resolve_step_precision,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel import (
    ulysses_fp8_exchange,
)
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.quantization import step_precision
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


class TestSchedule(unittest.TestCase):
    def test_forms(self):
        spec = resolve_step_precision(
            {
                "high_precision_steps": {"first": 2, "last": 1},
                "low_precision_attention": "sage_attn",
            }
        )
        self.assertEqual(
            [s for s in range(6) if spec.is_high_precision(s, 6)], [0, 1, 5]
        )
        for steps in ([0, 3], "0,3", "0-0,3-3"):
            spec = resolve_step_precision(
                {"high_precision_steps": steps, "high_precision_linear": True}
            )
            self.assertEqual(spec.steps, frozenset({0, 3}))
            self.assertTrue(spec.high_precision_linear)
        self.assertEqual(
            resolve_step_precision(
                {"high_precision_steps": "2-4", "high_precision_attention": "fa"}
            ).steps,
            frozenset({2, 3, 4}),
        )
        self.assertIsNone(resolve_step_precision(None))

    def test_one_step_request_is_all_high_precision(self):
        spec = StepPrecision(1, 1, frozenset(), "sage_attn", None, False)
        self.assertTrue(spec.is_high_precision(0, 1))

    def test_rejects(self):
        for params in (
            [],
            {"high_precision_steps": {"first": 1}},  # switches nothing
            {"high_precision_steps": {"first": -1}, "high_precision_linear": True},
            {"high_precision_steps": {"middle": 1}, "high_precision_linear": True},
            {"high_precision_steps": [0.5], "high_precision_linear": True},
            {"high_precision_steps": None, "high_precision_linear": True},
            {"high_precision_steps": [0], "high_precision_linear": "yes"},
            {"high_precision_steps": [0], "low_precision_attention": 3},
            {"high_precision_steps": [0], "surprise": 1},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                resolve_step_precision(params)

    def test_needs_quality_high(self):
        params = {
            "high_precision_steps": {"first": 1},
            "low_precision_attention": "sage_attn",
        }
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", step_precision=params, quality="lossless")
        SamplingParams(prompt="p", step_precision=params, quality="high")


def _fp8_linear(in_features=32, out_features=16):
    layer = ReplicatedLinear(
        in_features,
        out_features,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=ModelOptFp8Config(),
        prefix="blocks.0.attn.to_q",
    )
    weight = torch.randn(out_features, in_features) / 8
    scale = (weight.abs().max() / 448.0).reshape(())
    layer.weight.data.copy_((weight / scale).to(torch.float8_e4m3fn))
    layer.weight_scale.data.fill_(scale.item())
    layer.input_scale.data.fill_(1.0)
    layer.bias.data.normal_()
    layer.quant_method.process_weights_after_loading(layer)
    return layer


class TestLinears(unittest.TestCase):
    def tearDown(self):
        step_precision.set_high_precision_linear(False)

    def test_w8a16_on_high_precision_steps_only(self):
        layer = _fp8_linear()
        calls = []
        # the W8A8 path needs a GPU; record that it was taken instead
        layer.quant_method.apply = lambda *a, **k: calls.append(a) or "w8a8"
        root = torch.nn.ModuleList([layer, torch.nn.Linear(4, 4)])
        self.assertEqual(step_precision.install_step_precision_linears([root]), 1)
        self.assertEqual(step_precision.install_step_precision_linears([root]), 1)
        x = torch.randn(3, 32, dtype=torch.bfloat16)

        step_precision.set_high_precision_linear(True)
        expected = F.linear(
            x,
            (layer.weight.t().float() * layer.weight_scale.float()).to(x.dtype),
            layer.bias,
        )
        self.assertTrue(
            torch.equal(layer.quant_method.apply(layer, x, layer.bias), expected)
        )
        self.assertEqual(calls, [])

        step_precision.set_high_precision_linear(False)
        self.assertEqual(layer.quant_method.apply(layer, x, layer.bias), "w8a8")
        self.assertEqual(len(calls), 1)

    def test_block_scales(self):
        method = SimpleNamespace()
        weight = torch.randn(300, 200).to(torch.float8_e4m3fn)
        scale = torch.rand(3, 2) + 0.5
        layer = SimpleNamespace(weight=weight, weight_scale_inv=scale)
        method = step_precision.Fp8LinearMethod.__new__(step_precision.Fp8LinearMethod)
        method.block_quant = True
        method.quant_config = SimpleNamespace(weight_block_size=[128, 128])
        got = step_precision.dequantized_weight(method, layer, torch.float32)
        rows = torch.arange(300) // 128
        columns = torch.arange(200) // 128
        want = weight.float() * scale[rows][:, columns]
        self.assertTrue(torch.equal(got, want))

    def test_decoded_weights_are_not_wrapped(self):
        """A layer already running 16 bits on every step needs no override."""
        method = step_precision.Fp8LinearMethod.__new__(step_precision.Fp8LinearMethod)
        method.block_quant = True
        method.use_marlin = False
        method.use_gfx1250_triton_fp8 = False
        method.use_dequantized_weight = True
        layer = SimpleNamespace(weight_scale_inv=None)
        self.assertFalse(step_precision._covered(method, layer))


class _Layer:
    """The fields apply_attention_backend_override reads."""

    def __init__(self):
        self._required_attention_backend = None
        self._default_attn_backend = AttentionBackendEnum.FA
        self.backend = AttentionBackendEnum.FA
        self._attn_impl_by_backend = {
            AttentionBackendEnum.FA: "fa",
            AttentionBackendEnum.SAGE_ATTN: "sage",
        }
        self.attn_impl = "fa"


class TestStage(unittest.TestCase):
    def _stage(self, spec, targets):
        stage = DenoisingStage.__new__(DenoisingStage)
        stage._attention_backend_active_override = None
        stage.attn_backend = "fa-stage"
        layers = [_Layer(), _Layer()]
        stage._step_precision = (spec, targets, layers)
        return stage, layers

    def tearDown(self):
        step_precision.set_high_precision_linear(False)
        ulysses_fp8_exchange.set_high_precision_comm(False)

    def test_steps_switch_and_restore(self):
        spec = resolve_step_precision(
            {
                "high_precision_steps": {"first": 1, "last": 1},
                "low_precision_attention": "sage_attn",
                "high_precision_linear": True,
            }
        )
        targets = {"low": (AttentionBackendEnum.SAGE_ATTN, "sage-stage")}
        stage, layers = self._stage(spec, targets)
        seen = []
        with stage._step_precision_scope():
            for step in range(4):
                stage._apply_step_precision(step, 4)
                seen.append(
                    (
                        layers[0].attn_impl,
                        stage.attn_backend,
                        step_precision._HIGH_PRECISION,
                        ulysses_fp8_exchange._HIGH_PRECISION_COMM,
                    )
                )
        self.assertEqual(
            seen,
            [
                ("fa", "fa-stage", True, True),
                ("sage", "sage-stage", False, False),
                ("sage", "sage-stage", False, False),
                ("fa", "fa-stage", True, True),
            ],
        )

        with self.assertRaises(RuntimeError), stage._step_precision_scope():
            stage._apply_step_precision(1, 4)
            raise RuntimeError("interrupted")
        self.assertEqual([layer.attn_impl for layer in layers], ["fa", "fa"])
        self.assertEqual(stage.attn_backend, "fa-stage")
        self.assertFalse(step_precision._HIGH_PRECISION)

        stage, _ = self._stage(
            StepPrecision(1, 0, frozenset(), "sage_attn", None, False), targets
        )
        with self.assertRaises(RuntimeError), stage._step_precision_scope():
            stage._apply_step_precision(0, 4)
            self.assertFalse(step_precision._HIGH_PRECISION)
            self.assertTrue(ulysses_fp8_exchange._HIGH_PRECISION_COMM)
            raise RuntimeError("interrupted")
        self.assertFalse(ulysses_fp8_exchange._HIGH_PRECISION_COMM)

    def test_model_default_never_fails_a_request(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        default = {"high_precision_steps": [0], "low_precision_attention": "sage_attn"}
        stage.server_args = SimpleNamespace(
            pipeline_config=SimpleNamespace(high_quality_step_precision=default)
        )

        def reject(batch, spec):
            raise ValueError("breakable CUDA graphs bake the attention kernel in")

        stage._build_step_precision = reject
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(step_precision=None, quality="high")
        )
        stage._prepare_step_precision(batch)
        self.assertIsNone(stage._step_precision)
        batch.sampling_params.step_precision = default
        with self.assertRaises(ValueError):
            stage._prepare_step_precision(batch)
        batch.sampling_params = SimpleNamespace(step_precision=None, quality="lossless")
        stage._prepare_step_precision(batch)
        self.assertIsNone(stage._step_precision)

    def test_own_loop_rejects_a_schedule(self):
        class OwnLoop(DenoisingStage):
            def _run_denoising_loop(self, *args, **kwargs):
                raise AssertionError("unreachable")

        stage = OwnLoop.__new__(OwnLoop)
        spec = resolve_step_precision(
            {"high_precision_steps": [0], "low_precision_attention": "sage_attn"}
        )
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(skip_softmax_params=None)
        )
        with self.assertRaisesRegex(ValueError, "own denoising loop"):
            stage._build_step_precision(batch, spec)

    def test_no_schedule_is_a_no_op(self):
        stage, layers = self._stage(None, {})
        stage._step_precision = None
        with stage._step_precision_scope():
            stage._apply_step_precision(0, 4)
        self.assertEqual(stage.attn_backend, "fa-stage")


if __name__ == "__main__":
    unittest.main()
