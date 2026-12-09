"""Qwen3.8 off-by-default decode switches: their contract, the pre-quantized FP8 linear input and the routing."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.moe.topk import TopKOutputFormat
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8_utils import (
    PerTokenFp8Activation,
    supports_prequantized_per_token_fp8_linear,
)
from sglang.srt.layers.quantization.quark import quark
from sglang.srt.layers.quantization.quark.schemes import quark_w8a8_fp8
from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import QuarkW8A8Fp8
from sglang.srt.models import qwen2_moe, qwen3_5
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SWITCHES = (
    "SGLANG_OPT_QWEN4_FUSED_GDN_NORM_QUANT",
    "SGLANG_OPT_QWEN_MOE_FUSED_SHARED_TOPK",
    "SGLANG_OPT_AITER_LM_HEAD_GEMM",
)
_PER_TOKEN = (
    {"qscheme": "per_channel"},
    {"qscheme": "per_channel", "is_dynamic": True},
)


@contextmanager
def _unset(field):
    # override() restores the caller's value on exit; clear() unsets it meanwhile.
    with field.override(None):
        field.clear()
        yield


@contextmanager
def _rowwise_gemm_available(available: bool):
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(fp8_utils, "USE_ROWWISE_TORCH_SCALED_MM", available)
        )
        stack.enter_context(patch.object(fp8_utils, "_use_aiter_ck", False))
        stack.enter_context(
            patch.object(quark_w8a8_fp8, "cutlass_fp8_supported", lambda: False)
        )
        yield


def _fp8_per_token(x: torch.Tensor) -> PerTokenFp8Activation:
    scale = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 448.0
    data = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return PerTokenFp8Activation(data=data, scale=scale.float())


class TestSwitchContract(CustomTestCase):
    def test_switches_default_off(self):
        for name in _SWITCHES:
            with self.subTest(name=name), _unset(getattr(envs, name)):
                self.assertIs(getattr(envs, name).get(), False)

    def test_switches_parse(self):
        for name in _SWITCHES:
            field = getattr(envs, name)
            for raw, value in (("1", True), ("true", True), ("0", False)):
                with self.subTest(name=name, raw=raw), field.override(raw):
                    self.assertIs(field.get(), value)
            with self.subTest(name=name, raw="maybe"), field.override("maybe"):
                with self.assertRaises(ValueError):
                    field.get()


class TestPerTokenFp8Activation(CustomTestCase):
    def test_carries_data_and_row_scales(self):
        act = _fp8_per_token(torch.randn(5, 32))
        self.assertEqual(act.num_tokens, 5)
        self.assertEqual(tuple(act.scale.shape), (5, 1))
        with self.assertRaises(AttributeError):
            act.data = act.data.clone()

    def test_supported_only_on_the_rowwise_gemm(self):
        with patch.object(fp8_utils, "USE_ROWWISE_TORCH_SCALED_MM", False):
            with patch.object(fp8_utils, "_use_aiter_ck", False):
                self.assertFalse(supports_prequantized_per_token_fp8_linear(False))
            with patch.object(fp8_utils, "_use_aiter_ck", True):
                self.assertTrue(supports_prequantized_per_token_fp8_linear(False))
                self.assertFalse(supports_prequantized_per_token_fp8_linear(True))
        with patch.object(fp8_utils, "USE_ROWWISE_TORCH_SCALED_MM", True):
            self.assertTrue(supports_prequantized_per_token_fp8_linear(False))

    def test_quark_scheme_accepts_only_dynamic_per_token_per_channel(self):
        static_input = {"qscheme": "per_tensor", "is_dynamic": False}
        cases = (
            ({"qscheme": "per_channel"}, _PER_TOKEN[1], True, True),
            ({"qscheme": "per_tensor"}, _PER_TOKEN[1], True, False),
            ({"qscheme": "per_channel"}, static_input, True, False),
            ({"qscheme": "per_channel"}, _PER_TOKEN[1], False, False),
        )
        for weight_config, input_config, rowwise, expected in cases:
            with self.subTest(w=weight_config, x=input_config, rowwise=rowwise):
                with _rowwise_gemm_available(rowwise):
                    scheme = QuarkW8A8Fp8(weight_config, input_config)
                self.assertIs(scheme.accepts_prequantized_input, expected)

    def test_quark_linear_takes_the_quantized_input(self):
        torch.manual_seed(0)
        k, n = 64, 48
        act = _fp8_per_token(torch.randn(6, k))
        weight = (torch.randn(n, k) * 8).clamp(-448, 448).to(torch.float8_e4m3fn)
        weight_scale = torch.rand(n, 1) + 0.5
        layer = SimpleNamespace(weight=weight.t(), weight_scale=weight_scale)

        def dequant_gemm(qinput, x_scale, weight, weight_scale, bias, output_dtype):
            out = (qinput.float() * x_scale) @ (weight.float() * weight_scale.t())
            return out.to(output_dtype)

        with _rowwise_gemm_available(True):
            scheme = QuarkW8A8Fp8(*_PER_TOKEN)
        expected = (act.data.float() * act.scale) @ (weight.float() * weight_scale).t()
        with patch.object(fp8_utils, "_rowwise_per_token_fp8_gemm", dequant_gemm):
            out = scheme.apply_weights(layer, act)
        self.assertEqual(tuple(out.shape), (6, n))
        torch.testing.assert_close(out.float(), expected.to(out.dtype).float())

        with _rowwise_gemm_available(False):
            per_tensor = QuarkW8A8Fp8({"qscheme": "per_tensor"}, _PER_TOKEN[1])
        with self.assertRaises(AssertionError):
            per_tensor.apply_weights(layer, act)

    def test_quark_layer_predicate_respects_lora(self):
        with _rowwise_gemm_available(True):
            scheme = QuarkW8A8Fp8(*_PER_TOKEN)
        method = quark.QuarkLinearMethod.__new__(quark.QuarkLinearMethod)
        layer = SimpleNamespace(quant_method=method, scheme=scheme)
        for enable_lora, lora_paths, expected in (
            (False, None, True),
            (True, None, False),
            (False, ["adapter"], False),
        ):
            bag = SimpleNamespace(enable_lora=enable_lora, lora_paths=lora_paths)
            with self.subTest(enable_lora=enable_lora, lora_paths=lora_paths):
                with patch("sglang.srt.runtime_context.get_lora", return_value=bag):
                    self.assertIs(
                        quark.accepts_prequantized_per_token_input(layer), expected
                    )
        unquantized = SimpleNamespace(quant_method=object(), scheme=scheme)
        with patch(
            "sglang.srt.runtime_context.get_lora",
            return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
        ):
            self.assertFalse(quark.accepts_prequantized_per_token_input(unquantized))


class TestFusedGdnNormQuantRouting(CustomTestCase):
    def _norm(self, **overrides):
        values = dict(
            norm_before_gate=True,
            group_size=None,
            activation="swish",
            weight=torch.ones(128, dtype=torch.bfloat16),
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def _supported(self, norm, heads=32, head_dim=128, out_proj_ok=True):
        with patch.object(
            qwen3_5, "accepts_prequantized_per_token_input", return_value=out_proj_ok
        ):
            return qwen3_5._supports_fused_gated_norm_quant(
                norm=norm, out_proj=None, num_heads_per_rank=heads, head_dim=head_dim
            )

    def test_supported_shapes(self):
        for activation in ("swish", "silu", "sigmoid"):
            with self.subTest(activation=activation):
                self.assertTrue(self._supported(self._norm(activation=activation)))
        self.assertTrue(self._supported(self._norm(), heads=128))

    def test_unsupported_shapes_keep_the_unfused_norm(self):
        cases = {
            "gate before norm": (self._norm(norm_before_gate=False), {}),
            "grouped norm": (self._norm(group_size=64), {}),
            "other gate": (self._norm(activation="gelu"), {}),
            "fp32 weight": (self._norm(weight=torch.ones(128)), {}),
            "head_dim 64": (self._norm(), {"head_dim": 64}),
            "too many heads": (self._norm(), {"heads": 129}),
            "unfused out_proj": (self._norm(), {"out_proj_ok": False}),
        }
        for case, (norm, kwargs) in cases.items():
            with self.subTest(case=case):
                self.assertFalse(self._supported(norm, **kwargs))


class TestFusedSharedRouterRouting(CustomTestCase):
    def _block(self, router, compiling=False):
        return SimpleNamespace(
            _fused_shared_router=router,
            topk=SimpleNamespace(is_torch_compile=compiling),
        )

    def _router(self, max_rows=8, aliased=True):
        return SimpleNamespace(max_rows=max_rows, weights_aliased=lambda: aliased)

    def _uses(self, block, num_tokens):
        hidden = torch.zeros(num_tokens, 4)
        return Qwen2MoeSparseMoeBlock._use_fused_shared_router(block, hidden)

    def test_switch_off_builds_no_router(self):
        block = SimpleNamespace()
        with _unset(envs.SGLANG_OPT_QWEN_MOE_FUSED_SHARED_TOPK):
            self.assertIsNone(
                Qwen2MoeSparseMoeBlock._init_fused_shared_router(block, config=None)
            )

    def test_switch_on_without_aiter_builds_no_router(self):
        block = SimpleNamespace(enable_shared_expert_fusion=True)
        with envs.SGLANG_OPT_QWEN_MOE_FUSED_SHARED_TOPK.override(True):
            with patch.object(qwen2_moe, "_use_aiter", False):
                self.assertIsNone(
                    Qwen2MoeSparseMoeBlock._init_fused_shared_router(block, None)
                )

    def test_router_serves_captured_decode_rows_only(self):
        self.assertFalse(self._uses(self._block(None), 1))
        self.assertTrue(self._uses(self._block(self._router()), 8))
        self.assertFalse(self._uses(self._block(self._router()), 9))
        self.assertFalse(self._uses(self._block(self._router(aliased=False)), 1))
        self.assertFalse(self._uses(self._block(self._router(), compiling=True), 1))

    def test_forward_routes_through_the_fused_router(self):
        hidden = torch.randn(4, 8)
        fused_output = object()
        block = SimpleNamespace(
            _use_fused_shared_router=lambda h: True,
            _fused_shared_router=SimpleNamespace(route=lambda h: fused_output),
            experts=lambda h, topk_output: (h, topk_output),
        )
        out = Qwen2MoeSparseMoeBlock._forward_router_experts(block, hidden)
        self.assertIs(out[0], hidden)
        self.assertIs(out[1], fused_output)


class TestFusedSharedRouterExclusions(CustomTestCase):
    """Each feature that rewrites or observes the routed ids keeps the unfused router."""

    def _setup(self):
        moe = SimpleNamespace(
            enable_eplb=False,
            init_expert_location="trivial",
            ep_num_redundant_experts=0,
            expert_distribution_recorder_mode=None,
        )
        features = SimpleNamespace(
            enable_return_routed_experts=False, enable_memory_saver=False
        )
        block = SimpleNamespace(
            enable_shared_expert_fusion=True,
            num_fused_shared_experts=1,
            topk=SimpleNamespace(topk_config=SimpleNamespace(output_format=None)),
            gate=SimpleNamespace(weight=torch.empty(16, 8, dtype=torch.bfloat16)),
            shared_expert_gate=SimpleNamespace(
                weight=torch.empty(1, 8, dtype=torch.bfloat16)
            ),
        )
        return SimpleNamespace(
            block=block,
            exec=SimpleNamespace(moe=moe, features=features),
            parallel=SimpleNamespace(moe_ep_size=1),
            a2a=SimpleNamespace(is_none=lambda: True),
            runner=SimpleNamespace(is_auto=lambda: True, is_aiter=lambda: False),
            graph_rows=64,
        )

    def _build(self, s):
        config = SimpleNamespace(
            hidden_size=8, num_experts=16, num_experts_per_tok=2, norm_topk_prob=True
        )
        with ExitStack() as stack:
            for name, value in (
                ("_use_aiter", True),
                ("get_exec", lambda: s.exec),
                ("get_parallel", lambda: s.parallel),
                ("get_moe_a2a_backend", lambda: s.a2a),
                ("get_moe_runner_backend", lambda: s.runner),
                ("_fused_shared_router_max_rows", lambda: s.graph_rows),
                ("aiter_topk_gating_with_shared_max_rows", lambda **kw: 4096),
                # The router itself needs aiter; record what it would be built with.
                ("_QwenFusedSharedRouter", lambda **kw: SimpleNamespace(**kw)),
            ):
                stack.enter_context(patch.object(qwen2_moe, name, value))
            stack.enter_context(envs.SGLANG_OPT_QWEN_MOE_FUSED_SHARED_TOPK.override(1))
            return Qwen2MoeSparseMoeBlock._init_fused_shared_router(s.block, config)

    def test_compatible_setup_builds_the_router(self):
        router = self._build(self._setup())
        self.assertEqual(router.max_rows, 64)
        self.assertEqual(router.top_k, 2)

    def test_each_exclusion_keeps_the_unfused_router(self):
        def a2a(s):
            s.a2a = SimpleNamespace(is_none=lambda: False)

        def runner(s):
            s.runner = SimpleNamespace(is_auto=lambda: False, is_aiter=lambda: False)

        exclusions = {
            "no shared-expert fusion": lambda s: setattr(
                s.block, "enable_shared_expert_fusion", False
            ),
            "two fused shared experts": lambda s: setattr(
                s.block, "num_fused_shared_experts", 2
            ),
            "expert parallel": lambda s: setattr(s.parallel, "moe_ep_size", 2),
            "all-to-all backend": a2a,
            "non-aiter MoE runner": runner,
            "EPLB": lambda s: setattr(s.exec.moe, "enable_eplb", True),
            "expert location": lambda s: setattr(
                s.exec.moe, "init_expert_location", "random"
            ),
            "redundant experts": lambda s: setattr(
                s.exec.moe, "ep_num_redundant_experts", 1
            ),
            "distribution recorder": lambda s: setattr(
                s.exec.moe, "expert_distribution_recorder_mode", "stat"
            ),
            "return routed experts": lambda s: setattr(
                s.exec.features, "enable_return_routed_experts", True
            ),
            "memory saver": lambda s: setattr(
                s.exec.features, "enable_memory_saver", True
            ),
            "bypassed top-k output": lambda s: setattr(
                s.block.topk.topk_config,
                "output_format",
                TopKOutputFormat.BYPASSED,
            ),
            "fp32 shared gate": lambda s: setattr(
                s.block.shared_expert_gate, "weight", torch.empty(1, 8)
            ),
            "meta init": lambda s: setattr(
                s.block.gate,
                "weight",
                torch.empty(16, 8, dtype=torch.bfloat16, device="meta"),
            ),
            "no captured decode graph": lambda s: setattr(s, "graph_rows", 0),
        }
        for case, exclude in exclusions.items():
            with self.subTest(case=case):
                s = self._setup()
                exclude(s)
                self.assertIsNone(self._build(s))
        for name in (
            "SGLANG_SIMULATE_UNIFORM_EXPERTS",
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
        ):
            with self.subTest(case=name), getattr(envs, name).override(True):
                self.assertIsNone(self._build(self._setup()))


class TestHipZeroRowFusedDecode(CustomTestCase):
    def test_empty_fused_projection_input_returns_empty_output_and_gate(self):
        # An idle DP-attention rank decodes 0 rows; HIP must not launch the kernels.
        layer = SimpleNamespace(num_v_heads=4, head_v_dim=8)
        mixed_qkv = (torch.empty(0, 96), torch.empty(0, 8))
        with patch.object(gdn_backend, "_is_hip", True):
            out, z = GDNAttnBackend.forward_decode(
                None, layer, None, mixed_qkv, a=None, b=None
            )
        self.assertEqual(tuple(out.shape), (1, 0, 4, 8))
        self.assertEqual(tuple(z.shape), (0, 4, 8))


if __name__ == "__main__":
    unittest.main()
