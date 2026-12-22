"""CPU coverage for the XPU W4A16 MoE path of CompressedTensorsWNA16TritonMoE.

The int4 grouped GEMM itself needs an XPU, so CI cannot execute it. What is
checkable on CPU is when the scheme resolves to the XPU runner (and when it
keeps the Triton runner), the packed weight/scale encoding that runner
requires, and the arguments the runner hands to sgl_kernel.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import sys  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.hardware_backend.xpu.moe import wna16  # noqa: E402
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization.compressed_tensors.schemes import (  # noqa: E402
    CompressedTensorsWNA16TritonMoE,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (  # noqa: E402
    compressed_tensors_wNa16_moe as schemes_wna16,
)

HIDDEN = 256
INTERMEDIATE = 128
GROUP = 128
EXPERTS = 2
TOPK = 2


def _scheme(*, num_bits=4, sym=True, group_size=GROUP, actorder=None):
    scheme = CompressedTensorsWNA16TritonMoE.__new__(CompressedTensorsWNA16TritonMoE)
    scheme.num_bits = num_bits
    scheme.sym = sym
    scheme.group_size = group_size
    scheme.actorder = actorder
    scheme.strategy = "group"
    scheme.packed_factor = 8
    return scheme


def _runner_config(**overrides):
    kwargs = dict(
        activation="silu",
        is_gated=True,
        routed_scaling_factor=None,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        swiglu_limit=None,
        params_dtype=torch.bfloat16,
    )
    kwargs.update(overrides)
    return SimpleNamespace(**kwargs)


def _backend(name: str):
    return SimpleNamespace(
        is_auto=lambda: name == "auto",
        is_intel_xpu=lambda: name == "intel_xpu",
        is_triton=lambda: name == "triton",
    )


def _a2a(none: bool = True):
    return SimpleNamespace(is_none=lambda: none)


def _packed(shape, dtype):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype)
    if dtype == torch.int8:
        return torch.randint(-128, 128, shape, dtype=dtype)
    return torch.randint(0, 1 << 30, shape, dtype=dtype)


def _layer(params_dtype=torch.bfloat16, packed_dtype=torch.int32, scale_dtype=None):
    torch.manual_seed(0)
    scale_dtype = scale_dtype or params_dtype
    layer = SimpleNamespace(params_dtype=params_dtype)
    layer.w13_weight_packed = torch.nn.Parameter(
        _packed((EXPERTS, HIDDEN // 8, 2 * INTERMEDIATE), packed_dtype),
        requires_grad=False,
    )
    layer.w2_weight_packed = torch.nn.Parameter(
        _packed((EXPERTS, INTERMEDIATE // 8, HIDDEN), packed_dtype),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.rand(EXPERTS, HIDDEN // GROUP, 2 * INTERMEDIATE, dtype=scale_dtype) + 0.5,
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.rand(EXPERTS, INTERMEDIATE // GROUP, HIDDEN, dtype=scale_dtype) + 0.5,
        requires_grad=False,
    )
    return layer


def _resolved_backend(
    *,
    is_xpu=True,
    backend="auto",
    a2a_none=True,
    scheme=None,
    config=None,
    layer=None,
):
    scheme = scheme or _scheme()
    config = config or _runner_config()
    layer = layer or SimpleNamespace(params_dtype=torch.bfloat16)
    with (
        mock.patch.object(wna16, "_is_xpu", is_xpu),
        mock.patch.object(wna16, "get_moe_runner_backend", lambda: _backend(backend)),
        mock.patch.object(wna16, "get_moe_a2a_backend", lambda: _a2a(a2a_none)),
    ):
        return wna16.xpu_wna16_moe_runner_backend(scheme, layer, config)


class TestXPUWNA16MoeRunnerSelection(CustomTestCase):
    def test_supported_layout_selects_xpu_runner(self):
        for backend in ("auto", "intel_xpu"):
            with self.subTest(backend=backend):
                self.assertEqual(
                    _resolved_backend(backend=backend),
                    MoeRunnerBackend.INTEL_XPU,
                )

    def test_unsupported_environments_keep_triton(self):
        cases = [
            ("not_xpu", dict(is_xpu=False)),
            ("triton_backend", dict(backend="triton")),
            ("explicit_marlin_backend", dict(backend="marlin")),
            ("a2a_dispatcher", dict(a2a_none=False)),
        ]
        for name, kwargs in cases:
            with self.subTest(case=name):
                self.assertIsNone(_resolved_backend(**kwargs))

    def test_unsupported_quant_activation_and_dtype_keep_triton(self):
        cases = [
            ("num_bits", dict(scheme=_scheme(num_bits=8))),
            ("asymmetric", dict(scheme=_scheme(sym=False))),
            ("group_size", dict(scheme=_scheme(group_size=64))),
            ("no_group", dict(scheme=_scheme(group_size=-1))),
            ("actorder", dict(scheme=_scheme(actorder="group"))),
            ("gelu_tanh", dict(config=_runner_config(activation="gelu_tanh"))),
            ("relu2", dict(config=_runner_config(activation="relu2"))),
            ("non_gated", dict(config=_runner_config(is_gated=False))),
            ("fp32_params", dict(layer=SimpleNamespace(params_dtype=torch.float32))),
        ]
        for name, kwargs in cases:
            with self.subTest(case=name):
                self.assertIsNone(_resolved_backend(**kwargs))

    def test_supported_group_sizes(self):
        for group_size in wna16._SUPPORTED_GROUP_SIZES:
            with self.subTest(group_size=group_size):
                self.assertEqual(
                    _resolved_backend(scheme=_scheme(group_size=group_size)),
                    MoeRunnerBackend.INTEL_XPU,
                )


class TestXPUWNA16MoeWeights(CustomTestCase):
    def test_converts_codes_and_casts_scales(self):
        layer = _layer(
            params_dtype=torch.bfloat16,
            packed_dtype=torch.uint8,
            scale_dtype=torch.float16,
        )
        w13 = layer.w13_weight_packed.detach().clone()
        w2 = layer.w2_weight_packed.detach().clone()
        s13 = layer.w13_weight_scale.detach().clone()
        wna16.prepare_xpu_wna16_moe_weights(layer)
        self.assertEqual(layer.w13_weight_packed.dtype, torch.uint8)
        self.assertTrue(torch.equal(layer.w13_weight_packed, w13 ^ 0x88))
        self.assertTrue(torch.equal(layer.w2_weight_packed, w2 ^ 0x88))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.bfloat16)
        self.assertEqual(layer.w2_weight_scale.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(layer.w13_weight_scale, s13.to(torch.bfloat16)))

    def test_flipped_codes_match_offset8_dequant(self):
        """sgl_kernel decodes signed two's complement; code ^ 8 == code - 8 mod 16."""
        codes = torch.arange(16, dtype=torch.int32)
        flipped = ((codes.to(torch.uint8) ^ 0x88) & 0x0F).to(torch.int32)
        signed = torch.where(flipped >= 8, flipped - 16, flipped)
        self.assertTrue(torch.equal(signed, codes - 8))

    def test_rejects_unsupported_dtypes(self):
        with self.assertRaisesRegex(ValueError, "w13_weight_packed"):
            wna16.prepare_xpu_wna16_moe_weights(_layer(packed_dtype=torch.int32))
        layer = _layer(packed_dtype=torch.uint8, scale_dtype=torch.float32)
        layer.params_dtype = torch.bfloat16
        with self.assertRaisesRegex(ValueError, "w13_weight_scale"):
            wna16.prepare_xpu_wna16_moe_weights(layer)


class TestXPUWNA16MoeRunnerCore(CustomTestCase):
    def _dispatch(self, hidden_dtype=torch.bfloat16):
        hidden = torch.zeros(3, HIDDEN, dtype=hidden_dtype)
        topk = (
            torch.ones(3, TOPK),
            torch.zeros(3, TOPK, dtype=torch.int32),
            None,
        )
        return SimpleNamespace(hidden_states=hidden, topk_output=topk)

    def _quant_info(self, dtype=torch.bfloat16):
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

        return TritonMoeQuantInfo(
            w13_weight=torch.zeros(
                EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8
            ),
            w2_weight=torch.zeros(
                EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8
            ),
            use_int4_w4a16=True,
            w13_scale=torch.ones(
                EXPERTS, 2 * INTERMEDIATE, HIDDEN // GROUP, dtype=dtype
            ),
            w2_scale=torch.ones(EXPERTS, HIDDEN, INTERMEDIATE // GROUP, dtype=dtype),
            block_shape=[0, GROUP],
        )

    def test_routes_to_sgl_kernel(self):
        class _CombineInput:
            def __init__(self, hidden_states):
                self.hidden_states = hidden_states

        fake_dispatcher = types.ModuleType("sglang.srt.layers.moe.token_dispatcher")
        fake_standard = types.ModuleType(
            "sglang.srt.layers.moe.token_dispatcher.standard"
        )
        fake_standard.StandardCombineInput = _CombineInput
        fake_dispatcher.standard = fake_standard
        fake_topk = types.ModuleType("sglang.srt.layers.moe.topk")

        class _TopKOutputChecker:
            @staticmethod
            def format_is_standard(_):
                return True

        fake_topk.TopKOutputChecker = _TopKOutputChecker
        sentinel = object()
        fused = mock.Mock(return_value=sentinel)
        fake_sgl_kernel = types.ModuleType("sgl_kernel")
        fake_sgl_kernel.fused_experts = fused
        config = MoeRunnerConfig(
            activation="silu",
            is_gated=True,
            routed_scaling_factor=None,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        )
        core = wna16.XPUW4A16MoeRunnerCore(config)
        self.assertTrue(core.runner_backend.is_intel_xpu())
        dispatch = self._dispatch()
        quant_info = self._quant_info()
        with (
            mock.patch.dict(
                sys.modules,
                {
                    "sgl_kernel": fake_sgl_kernel,
                    "sglang.srt.layers.moe.token_dispatcher": fake_dispatcher,
                    "sglang.srt.layers.moe.token_dispatcher.standard": fake_standard,
                    "sglang.srt.layers.moe.topk": fake_topk,
                },
            ),
            mock.patch.object(
                wna16,
                "route_dropped_experts_to_local",
                side_effect=lambda topk_weights, topk_ids, **_kwargs: (
                    topk_weights,
                    topk_ids,
                ),
            ),
        ):
            out = core.run_from_dispatch(dispatch, quant_info, config)

        self.assertIs(out.hidden_states, sentinel)
        args = fused.call_args.args
        kwargs = fused.call_args.kwargs
        self.assertIs(args[0], dispatch.hidden_states)
        self.assertIs(args[1], quant_info.w13_weight)
        self.assertIs(args[2], quant_info.w2_weight)
        self.assertTrue(kwargs["use_int4_w4a16"])
        self.assertIs(kwargs["w1_scale"], quant_info.w13_scale)
        self.assertIs(kwargs["w2_scale"], quant_info.w2_scale)
        self.assertEqual(kwargs["activation"], "silu")

    def test_runner_requires_int4_w4a16_quant_info(self):
        config = MoeRunnerConfig()
        core = wna16.XPUW4A16MoeRunnerCore(config)
        quant_info = self._quant_info()
        quant_info.use_int4_w4a16 = False
        with self.assertRaises(NotImplementedError):
            core.run_from_dispatch(self._dispatch(), quant_info, config)

    def test_runner_rejects_unsupported_dtypes(self):
        config = MoeRunnerConfig()
        core = wna16.XPUW4A16MoeRunnerCore(config)
        with self.assertRaisesRegex(ValueError, "activations"):
            core.run_from_dispatch(
                self._dispatch(torch.float32), self._quant_info(), config
            )
        with self.assertRaisesRegex(ValueError, "w13_scale"):
            core.run_from_dispatch(
                self._dispatch(), self._quant_info(dtype=torch.float16), config
            )


class TestXpuRunnerBackend(CustomTestCase):
    def test_moe_runner_builds_xpu_runner_core(self):
        from sglang.srt.layers.moe.moe_runner import runner as runner_mod
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner

        backend = SimpleNamespace(
            is_hpc_ops=lambda: False,
            value="intel_xpu",
        )
        a2a = SimpleNamespace(
            value="none",
            is_deepep_v2=lambda: False,
            is_ascend_fuseep=lambda: False,
            is_ascend_ops=lambda: False,
        )
        with (
            mock.patch.object(runner_mod, "get_moe_runner_backend", lambda: backend),
            mock.patch.object(runner_mod, "get_moe_a2a_backend", lambda: a2a),
        ):
            runner = MoeRunner(MoeRunnerBackend.INTEL_XPU, MoeRunnerConfig())
        self.assertIsInstance(runner.runner_core, wna16.XPUW4A16MoeRunnerCore)


class TestWNA16MoeSchemeRunner(CustomTestCase):
    def test_create_moe_runner_uses_xpu_backend_when_supported(self):
        scheme = _scheme()
        with (
            mock.patch.object(
                schemes_wna16,
                "xpu_wna16_moe_runner_backend",
                return_value=MoeRunnerBackend.INTEL_XPU,
            ),
            mock.patch.object(schemes_wna16, "MoeRunner") as runner_cls,
        ):
            scheme.create_moe_runner(_layer(), _runner_config())
        runner_cls.assert_called_once()
        self.assertIs(runner_cls.call_args.args[0], MoeRunnerBackend.INTEL_XPU)
        self.assertTrue(scheme._xpu_w4a16_moe)

    def test_create_moe_runner_keeps_triton_when_unsupported(self):
        scheme = _scheme()
        with (
            mock.patch.object(
                schemes_wna16,
                "xpu_wna16_moe_runner_backend",
                return_value=None,
            ),
            mock.patch.object(schemes_wna16, "MoeRunner") as runner_cls,
        ):
            scheme.create_moe_runner(_layer(), _runner_config())
        runner_cls.assert_called_once()
        self.assertIs(runner_cls.call_args.args[0], MoeRunnerBackend.TRITON)
        self.assertFalse(scheme._xpu_w4a16_moe)

    def test_process_weights_prepares_xpu_layout_only_when_enabled(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                scheme = _scheme()
                scheme._xpu_w4a16_moe = enabled
                layer = _layer()
                with mock.patch.object(
                    schemes_wna16, "prepare_xpu_wna16_moe_weights"
                ) as prep:
                    scheme.process_weights_after_loading(layer)
                if enabled:
                    prep.assert_called_once_with(layer)
                else:
                    prep.assert_not_called()
                self.assertEqual(layer.w13_weight_packed.dtype, torch.uint8)
                self.assertEqual(layer.w13_weight_scale.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
