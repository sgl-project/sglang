"""Unit tests for srt/layers/quantization/fp8.py MoE runner ownership and selection.

`--moe-runner-backend flashinfer_trtllm[_routed]` is a global setting, so
`Fp8MoEMethod.process_weights_after_loading` must also require that this
instance owns a MoeRunner before materializing the TRT-LLM SwiGLU params:
the MxFP4 wrapper methods borrow an `Fp8MoEMethod` for weight loading only
and never give it a `moe_runner_config` (issue #36264). The file also covers
platform-specific automatic runner selection.
"""

import sys
import types
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    TRITON_PADDING_SIZE,
    MoeA2ABackend,
    MoeRunnerBackend,
    get_moe_padding_size,
)
from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ACTIVATION_PARAMS = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")


class TestFp8MoERunnerOwnership(CustomTestCase):
    def setUp(self):
        moe = get_flags().moe
        self._saved_runner_backend = moe.runner_backend
        moe.runner_backend = MoeRunnerBackend.FLASHINFER_TRTLLM
        # _use_hip_int4 would divert this to the ROCm int4 branch, past the guard.
        hip_int4 = patch("sglang.srt.layers.quantization.fp8._use_hip_int4", False)
        hip_int4.start()
        self.addCleanup(hip_int4.stop)

    def tearDown(self):
        get_flags().moe.runner_backend = self._saved_runner_backend

    @staticmethod
    def _make_block_fp8_method() -> Fp8MoEMethod:
        # The real constructor's _owns_moe_runner default is what a delegate relies on.
        return Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )

    @staticmethod
    def _make_layer(num_local_experts: int = 2) -> SimpleNamespace:
        return SimpleNamespace(
            num_local_experts=num_local_experts,
            w13_weight=torch.empty(num_local_experts, 4),
        )

    def _run_post_load(self, method: Fp8MoEMethod, layer: SimpleNamespace) -> None:
        with patch.object(method, "process_weights_after_loading_block_quant") as work:
            method.process_weights_after_loading(layer)
        work.assert_called_once_with(layer)

    def _assert_activation_params_absent(self, layer: SimpleNamespace) -> None:
        for name in _ACTIVATION_PARAMS:
            self.assertFalse(hasattr(layer, f"_flashinfer_trtllm_{name}"))

    def test_borrowed_delegate_skips_trtllm_activation_params(self):
        """A method with no MoeRunner must not read moe_runner_config; doing so
        aborts weight loading whenever a TRT-LLM runner backend is selected."""
        method = self._make_block_fp8_method()
        layer = self._make_layer()

        self._run_post_load(method=method, layer=layer)

        self._assert_activation_params_absent(layer)

    def test_owning_method_prepares_trtllm_activation_params(self):
        """The owning method must still materialize the params it consumes;
        apply() dereferences layer._flashinfer_trtllm_* on the TRT-LLM branch."""
        method = self._make_block_fp8_method()
        layer = self._make_layer()
        method.create_moe_runner(
            layer=layer,
            moe_runner_config=MoeRunnerConfig(
                gemm1_alpha=1.5, gemm1_beta=0.25, gemm1_clamp_limit=None
            ),
        )

        self._run_post_load(method=method, layer=layer)

        self.assertTrue(
            torch.equal(
                layer._flashinfer_trtllm_gemm1_alpha,
                torch.full((2,), 1.5, dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(
                layer._flashinfer_trtllm_gemm1_beta,
                torch.full((2,), 0.25, dtype=torch.float32),
            )
        )
        # None stays None: a zero-filled tensor would not mean "no clamp".
        self.assertIsNone(layer._flashinfer_trtllm_gemm1_clamp_limit)


class TestGfx1151AutoBlockFp8Moe(CustomTestCase):
    def _resolve(
        self,
        *,
        auto=True,
        block_quant=True,
        fp4=False,
        mxfp8=False,
        gfx1151=True,
        int4=False,
        a2a_none=True,
    ):
        configured = MoeRunnerBackend.AUTO if auto else MoeRunnerBackend.AITER
        a2a = SimpleNamespace(
            is_none=lambda: a2a_none, supports_aiter=lambda: True, value="mori"
        )
        method = Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        method.block_quant = block_quant
        method.is_fp4_expert = fp4
        method.use_mxfp8 = mxfp8
        with ExitStack() as stack:
            for name, value in (
                ("_is_hip", True),
                ("_use_aiter", True),
                ("_is_gfx95_supported", False),
                ("_is_gfx1250_supported", False),
                ("_use_hip_int4", int4),
            ):
                stack.enter_context(patch.object(fp8_module, name, value))
            stack.enter_context(
                patch.object(fp8_module, "_is_gfx1151_supported", gfx1151)
            )
            stack.enter_context(
                patch.object(
                    fp8_module, "get_moe_runner_backend", return_value=configured
                )
            )
            stack.enter_context(
                patch.object(fp8_module, "get_moe_a2a_backend", return_value=a2a)
            )
            stack.enter_context(
                patch.object(
                    Fp8MoEMethod,
                    "is_deepgemm_moe_runner_backend_enabled",
                    return_value=False,
                )
            )
            return method._resolve_moe_runner_backend()

    def test_auto_block_fp8_uses_triton(self):
        self.assertEqual(self._resolve(), MoeRunnerBackend.TRITON)

    def test_explicit_aiter_is_respected(self):
        self.assertEqual(self._resolve(auto=False), MoeRunnerBackend.AITER)

    def test_other_expert_formats_and_dispatchers_keep_aiter(self):
        for kwargs in (
            {"block_quant": False},
            {"fp4": True},
            {"mxfp8": True},
            {"int4": True},
            {"gfx1151": False},
            {"a2a_none": False},
        ):
            with self.subTest(**kwargs):
                self.assertEqual(self._resolve(**kwargs), MoeRunnerBackend.AITER)


class TestMxfp4RoutedScale(CustomTestCase):
    def test_mxfp4_merge_applies_routed_scale_once(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.quantization.expert_pack import ExpertPackMoEMethod
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            maybe_fuse_routed_scale_and_shared_add,
        )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import Mxfp4MarlinMoEMethod

        marlin = Mxfp4MarlinMoEMethod(None, "")
        for method, backend, folded_in_topk, routed in (
            (marlin, MoeRunnerBackend.LORA_MARLIN, False, 5.0),
            (marlin, MoeRunnerBackend.LORA_CUTEDSL, False, 5.0),
            (marlin, MoeRunnerBackend.LORA_TRITON, False, 5.0),
            (marlin, MoeRunnerBackend.MARLIN, True, 5.0),
            (ExpertPackMoEMethod(None, ""), None, False, 2.0),
        ):
            self.assertEqual(
                _fuses_routed_scaling_factor_in_topk(method, backend), folded_in_topk
            )
            experts = SimpleNamespace(
                quant_method=method,
                moe_runner_config=MoeRunnerConfig(runner_backend=backend),
                should_fuse_routed_scaling_factor_in_topk=folded_in_topk,
            )
            for has_shared in (False, True):
                with self.subTest(backend=backend, has_shared=has_shared):
                    shared = torch.tensor([1.0]) if has_shared else None
                    actual = maybe_fuse_routed_scale_and_shared_add(
                        experts, torch.tensor([routed]), shared, 2.5
                    )
                    torch.testing.assert_close(
                        actual, torch.tensor([6.0 if has_shared else 5.0])
                    )


class TestFp8MoEMarlinFallback(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.MARLIN,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        # Exercise CUDA selection and layout with CPU tensors; no kernel runs.
        for name in (
            "_is_cpu",
            "_is_xpu",
            "_is_npu",
            "_is_hip",
            "_use_aiter",
            "_use_hip_int4",
        ):
            self.enterContext(patch.object(fp8_module, name, False))
        self.enterContext(
            patch.object(fp8_module, "use_intel_amx_backend", return_value=False)
        )

    def test_inherited_marlin_uses_fp8_runner_and_matching_weight_layout(self):
        # TP1 reproduces the unset runner. TP2 also requires the weight creator
        # to resolve Marlin to Triton before refining split checkpoint blocks.
        for block in (None, [128, 128]):
            for tp_size in (1, 2):
                with self.subTest(block=block, tp_size=tp_size):
                    config = Fp8Config(
                        is_checkpoint_fp8_serialized=True, weight_block_size=block
                    )
                    method = Fp8MoEMethod(config)
                    layer = torch.nn.Module()
                    layer.moe_runner_config = MoeRunnerConfig()
                    layer.moe_tp_size = tp_size
                    layer.use_presharded_weights = False
                    shard = 640 // tp_size
                    method.create_weights(
                        layer,
                        num_experts=2,
                        hidden_size=256,
                        intermediate_size_per_partition=shard,
                        params_dtype=torch.bfloat16,
                        weight_loader=lambda *args, **kwargs: None,
                    )
                    method.create_moe_runner(layer, layer.moe_runner_config)

                    self.assertIsNotNone(method.runner)
                    self.assertTrue(method._owns_moe_runner)
                    self.assertEqual(
                        method.get_moe_runner_backend(layer), MoeRunnerBackend.TRITON
                    )
                    self.assertEqual(
                        get_flags().moe.runner_backend, MoeRunnerBackend.MARLIN
                    )
                    self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)
                    self.assertEqual(layer.w13_weight.shape, (2, 2 * shard, 256))
                    self.assertEqual(layer.w2_weight.shape, (2, 256, shard))
                    self.assertEqual(config.weight_block_size, block)

                    # apply must reach the real Triton quant-info assembly. Only
                    # the final runner execution is mocked, not selection/layout.
                    dispatch = SimpleNamespace(hidden_states=torch.empty(1, 256))
                    output = object()
                    with patch.object(method.runner, "run", return_value=output) as run:
                        self.assertIs(method.apply(layer, dispatch), output)
                    quant_info = run.call_args.args[1]
                    self.assertIs(quant_info.w13_weight, layer.w13_weight)
                    self.assertTrue(quant_info.use_fp8_w8a8)
                    if block is not None:
                        n = 128 // tp_size
                        self.assertEqual(quant_info.block_shape, [n, 128])
                        self.assertEqual(
                            quant_info.w2_block_shape, [128, n] if tp_size > 1 else None
                        )
                        self.assertEqual(layer.w13_weight_scale_inv.shape, (2, 10, 2))
                        self.assertEqual(layer.w2_weight_scale_inv.shape, (2, 2, 5))

    def test_fp4_marlin_and_direct_cutlass_keep_their_backend(self):
        for backend, fp4 in (
            (MoeRunnerBackend.MARLIN, True),
            (MoeRunnerBackend.CUTLASS, False),
        ):
            with self.subTest(backend=backend, fp4=fp4):
                method = Fp8MoEMethod(
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        weight_block_size=[128, 128],
                        is_fp4_experts=fp4,
                    )
                )
                with get_flags().moe.override(runner_backend=backend):
                    method.create_moe_runner(None, MoeRunnerConfig())
                    self.assertIsNone(method.runner)
                    self.assertFalse(method._owns_moe_runner)
                    self.assertEqual(method.get_moe_runner_backend(None), backend)


class TestMoePaddingEnv(CustomTestCase):
    def test_moe_padding_accepts_bool_spellings(self):
        """`SGLANG_MOE_PADDING=true` crashed the import of the Triton MoE modules."""
        for value, expected in (
            ("true", TRITON_PADDING_SIZE),
            ("1", TRITON_PADDING_SIZE),
            ("false", 0),
            ("0", 0),
        ):
            with self.subTest(value=value), envs.SGLANG_MOE_PADDING.override(value):
                self.assertEqual(get_moe_padding_size(False), expected)


class TestFp8MoEAiterQuantInfo(CustomTestCase):
    def test_native_fp4_weight_layout_follows_interleave_env(self):
        for interleaved in (True, False):
            with self.subTest(interleaved=interleaved):
                method = Fp8MoEMethod(
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        weight_block_size=[128, 128],
                        is_fp4_experts=True,
                    )
                )
                layer = torch.nn.Module()
                for name, shape in (
                    ("w13_weight", (1, 256, 64)),
                    ("w2_weight", (1, 128, 64)),
                    ("w13_weight_scale_inv", (1, 256, 4)),
                    ("w2_weight_scale_inv", (1, 128, 4)),
                ):
                    layer.register_parameter(
                        name,
                        torch.nn.Parameter(
                            torch.ones(shape, dtype=torch.uint8),
                            requires_grad=False,
                        ),
                    )

                shuffle_modes = []

                def shuffle_scale(scale, num_experts, gu_intv, gate_up):
                    shuffle_modes.append(bool(gu_intv))
                    return scale

                def shuffle_weight(weight, *, is_guinterleave, gate_up):
                    shuffle_modes.append(bool(is_guinterleave))
                    return weight

                with (
                    envs.SGLANG_USE_AITER_MOE_GU_ITLV.override(interleaved),
                    patch.object(fp8_module, "_use_aiter", True),
                    patch.object(fp8_module, "_is_gfx1250_supported", False),
                    patch.object(fp8_module, "_is_shuffle_moe_mxfp4", True),
                    patch.object(
                        fp8_module, "_require_fp4_dtype", return_value=torch.uint8
                    ),
                    patch.object(
                        fp8_module, "shuffle_scale", shuffle_scale, create=True
                    ),
                    patch.object(
                        fp8_module, "shuffle_weight", shuffle_weight, create=True
                    ),
                    patch.object(
                        fp8_module,
                        "get_moe_a2a_backend",
                        return_value=SimpleNamespace(is_megamoe=lambda: False),
                    ),
                ):
                    method.process_weights_after_loading_block_quant(layer)

                self.assertEqual(shuffle_modes, [interleaved] * 4)
                self.assertIs(layer._aiter_gate_up_interleaved, interleaved)

    def test_block_fp8_forwards_separated_layout_and_clamp(self):
        method = Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        method.moe_runner_config = MoeRunnerConfig(swiglu_limit=10.0)
        layer = SimpleNamespace(
            w13_weight=torch.zeros((1, 4, 4), dtype=torch.float8_e4m3fn),
            w2_weight=torch.zeros((1, 4, 2), dtype=torch.float8_e4m3fn),
            w13_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            w2_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            hidden_pad=0,
            intermediate_pad=0,
            _aiter_gate_up_interleaved=False,
            dispatcher=SimpleNamespace(expert_mask_gpu=torch.tensor([True, False])),
        )
        fake_moe_common = types.ModuleType("aiter.ops.flydsl.moe_common")
        fake_moe_common.GateMode = SimpleNamespace(
            SEPARATED=SimpleNamespace(value="separated"),
            INTERLEAVE=SimpleNamespace(value="interleave"),
        )

        with (
            patch.dict(sys.modules, {"aiter.ops.flydsl.moe_common": fake_moe_common}),
            patch.object(fp8_module, "_use_aiter", True),
        ):
            quant_info = method.maybe_get_hip_aiter_quant_info(layer)

        self.assertIsNotNone(quant_info)
        self.assertEqual(quant_info.quant_type, AiterQuantType.PER_128X128)
        self.assertEqual(quant_info.swiglu_limit, 10.0)
        self.assertEqual(quant_info.fused_moe_kwargs, {"gate_mode": "separated"})
        self.assertIs(quant_info.expert_mask, layer.dispatcher.expert_mask_gpu)

    def test_unclamped_block_fp8_does_not_import_gate_mode(self):
        method = Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        method.moe_runner_config = MoeRunnerConfig(swiglu_limit=0.0)
        layer = SimpleNamespace(
            w13_weight=torch.zeros((1, 4, 4), dtype=torch.float8_e4m3fn),
            w2_weight=torch.zeros((1, 4, 2), dtype=torch.float8_e4m3fn),
            w13_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            w2_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            hidden_pad=0,
            intermediate_pad=0,
            _aiter_gate_up_interleaved=False,
            dispatcher=SimpleNamespace(expert_mask_gpu=torch.tensor([True, False])),
        )

        with (
            patch.dict(sys.modules, {"aiter.ops.flydsl.moe_common": None}),
            patch.object(fp8_module, "_use_aiter", True),
        ):
            quant_info = method.maybe_get_hip_aiter_quant_info(layer)

        self.assertIsNotNone(quant_info)
        self.assertEqual(quant_info.quant_type, AiterQuantType.PER_128X128)
        self.assertEqual(quant_info.swiglu_limit, 0.0)
        self.assertIsNone(quant_info.fused_moe_kwargs)

    def test_native_fp4_infers_fp8_activations_only_without_clamp(self):
        method = Fp8MoEMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[128, 128],
                is_fp4_experts=True,
            )
        )
        method.moe_runner_config = MoeRunnerConfig(swiglu_limit=0.0)
        layer = SimpleNamespace(
            w13_weight=torch.zeros((1, 4, 4), dtype=torch.uint8),
            w2_weight=torch.zeros((1, 4, 2), dtype=torch.uint8),
            w13_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            w2_weight_scale_inv=torch.ones((1, 4, 1), dtype=torch.float32),
            hidden_pad=0,
            intermediate_pad=0,
            _aiter_gate_up_interleaved=True,
            dispatcher=SimpleNamespace(expert_mask_gpu=torch.tensor([True, False])),
        )
        fake_moe_common = types.ModuleType("aiter.ops.flydsl.moe_common")
        fake_moe_common.GateMode = SimpleNamespace(
            SEPARATED=SimpleNamespace(value="separated"),
            INTERLEAVE=SimpleNamespace(value="interleave"),
        )

        with (
            patch.dict(sys.modules, {"aiter.ops.flydsl.moe_common": fake_moe_common}),
            patch.object(fp8_module, "_use_aiter", True),
            patch.object(fp8_module, "_is_shuffle_moe_mxfp4", True),
            patch.object(fp8_module, "_require_fp4_dtype", return_value=torch.uint8),
        ):
            method.moe_runner_config = MoeRunnerConfig(swiglu_limit=10.0)
            clamped_quant_info = method.maybe_get_hip_aiter_quant_info(layer)
            method.moe_runner_config = MoeRunnerConfig(swiglu_limit=0.0)
            quant_info = method.maybe_get_hip_aiter_quant_info(layer)
            layer.fp8_activations = False
            explicit_false_quant_info = method.maybe_get_hip_aiter_quant_info(layer)

        self.assertIsNotNone(clamped_quant_info)
        self.assertEqual(clamped_quant_info.swiglu_limit, 10.0)
        self.assertFalse(clamped_quant_info.fp8_activations)
        self.assertEqual(
            clamped_quant_info.fused_moe_kwargs, {"gate_mode": "interleave"}
        )
        self.assertIsNotNone(quant_info)
        self.assertEqual(quant_info.quant_type, AiterQuantType.PER_1X32)
        self.assertEqual(quant_info.swiglu_limit, 0.0)
        self.assertEqual(quant_info.fused_moe_kwargs, {"gate_mode": "interleave"})
        self.assertTrue(quant_info.fp8_activations)
        self.assertFalse(explicit_false_quant_info.fp8_activations)
        self.assertIs(quant_info.expert_mask, layer.dispatcher.expert_mask_gpu)


if __name__ == "__main__":
    unittest.main()
