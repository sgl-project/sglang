"""MiniMax-M3 hands EPLB every per-expert tensor, NVFP4 MegaMoE alphas included,
and refuses --enable-eplb on the configurations where it cannot."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.arg_groups.model_overrides.minimax_m3 import _minimax_m3_overrides
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import filter_moe_weight_param_global_expert
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import (
    _check_eplb_moves_per_expert_params,
    _eplb_enabled,
    _set_mega_moe_alphas,
    _set_trtllm_swiglu_params,
)
from sglang.srt.models.minimax_m3 import (
    MiniMaxM3MoE,
    MiniMaxM3SparseForCausalLM,
    collect_routed_experts_weights,
)
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_LOCAL = 4


def _experts(num_local=NUM_LOCAL):
    experts = nn.Module()
    experts.num_local_experts = num_local
    for name, shape in (
        ("w13_weight_packed", (num_local, 8, 4)),
        ("w13_weight_global_scale", (num_local,)),
        ("w2_weight_global_scale", (num_local,)),
        ("w2_input_global_scale", (num_local,)),
    ):
        experts.register_parameter(
            name,
            nn.Parameter(torch.rand(shape) + 0.5, requires_grad=False),
        )
    # A layer-wide tensor EPLB must leave alone.
    experts.register_parameter(
        "layer_scale", nn.Parameter(torch.ones(1), requires_grad=False)
    )
    return experts


def _moe(experts, num_fused_shared=0):
    moe = MiniMaxM3MoE.__new__(MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.experts = experts
    moe.num_fused_shared_experts = num_fused_shared
    return moe


class TestMegaMoeAlphasMoveWithExperts(CustomTestCase):
    def test_alphas_are_per_expert_parameters(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        params = dict(experts.named_parameters())
        s13 = experts.w13_weight_global_scale.data
        s2 = experts.w2_weight_global_scale.data
        s2_in = experts.w2_input_global_scale.data
        expected = {
            "mega_l1_alphas": s13.float().reciprocal(),
            "mega_l2_act_scales": s2_in.float(),
            "mega_l2_alphas": s2.float().reciprocal() / s2_in,
        }
        for name, value in expected.items():
            self.assertIn(name, params)
            self.assertTrue(
                filter_moe_weight_param_global_expert(name, params[name], NUM_LOCAL)
            )
            torch.testing.assert_close(params[name].data, value)

    def test_act_scales_survive_in_place_source_update(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        before = experts.mega_l2_act_scales.data.clone()
        experts.w2_input_global_scale.data.fill_(1.0)
        torch.testing.assert_close(experts.mega_l2_act_scales.data, before)

    def test_reprocessing_keeps_parameter_identity(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        names = ("mega_l1_alphas", "mega_l2_act_scales", "mega_l2_alphas")
        before = {name: getattr(experts, name) for name in names}
        views = {name: param.data[:2] for name, param in before.items()}
        experts.w13_weight_global_scale.data.mul_(2.0)
        experts.w2_input_global_scale.data.mul_(4.0)
        _set_mega_moe_alphas(experts)
        for name in names:
            self.assertIs(getattr(experts, name), before[name])
            # A slice EPLB took before the second pass still reads the parameter.
            self.assertEqual(views[name].data_ptr(), before[name].data_ptr())
        torch.testing.assert_close(
            experts.mega_l1_alphas.data,
            experts.w13_weight_global_scale.data.reciprocal(),
        )


def _trtllm_experts(activation="swigluoai", clamp=7.0):
    experts = _experts()
    experts.register_parameter(
        "g1_alphas",
        nn.Parameter(torch.rand(NUM_LOCAL) + 0.5, requires_grad=False),
    )
    experts.moe_runner_config = SimpleNamespace(
        gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=clamp, swiglu_limit=None
    )
    experts._minimax_activation = activation
    return experts


class TestTrtllmSwigluParamsMoveWithExperts(CustomTestCase):
    def test_clamp_and_beta_are_per_expert_parameters(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        params = dict(experts.named_parameters())
        g1 = experts.g1_alphas.data
        expected = {
            "gemm1_clamp_limit": 7.0 / g1,
            "gemm1_beta": 1.0 / g1,
        }
        for name, value in expected.items():
            self.assertIn(name, params)
            self.assertTrue(
                filter_moe_weight_param_global_expert(name, params[name], NUM_LOCAL)
            )
            torch.testing.assert_close(params[name].data, value)

    def test_alpha_is_a_constant_eplb_does_not_move(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        self.assertNotIn("gemm1_alpha", dict(experts.named_parameters()))
        torch.testing.assert_close(
            experts.gemm1_alpha, torch.full_like(experts.g1_alphas.data, 1.702)
        )
        ptrs = {w.data_ptr() for w in _moe(experts).get_moe_weights()}
        self.assertNotIn(experts.gemm1_alpha.data_ptr(), ptrs)

    def test_eplb_moves_clamp_and_beta_with_g1(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        # A rebalance permutes every tensor it is handed, in place.
        perm = torch.tensor([2, 0, 3, 1])
        for weight in _moe(experts).get_moe_weights():
            weight.copy_(weight[perm].clone())
        g1 = experts.g1_alphas.data
        torch.testing.assert_close(experts.gemm1_clamp_limit.data, 7.0 / g1)
        torch.testing.assert_close(experts.gemm1_beta.data, 1.0 / g1)

    def test_plain_swiglu_without_a_clamp_registers_nothing(self):
        experts = _trtllm_experts(activation="swiglu", clamp=None)
        _set_trtllm_swiglu_params(experts)
        for name in ("gemm1_clamp_limit", "gemm1_alpha", "gemm1_beta"):
            self.assertIsNone(getattr(experts, name))
            self.assertNotIn(name, dict(experts.named_parameters()))

    def test_reprocessing_keeps_parameter_identity(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        clamp = experts.gemm1_clamp_limit
        experts.g1_alphas.data.mul_(2.0)
        _set_trtllm_swiglu_params(experts)
        self.assertIs(experts.gemm1_clamp_limit, clamp)
        torch.testing.assert_close(clamp.data, 7.0 / experts.g1_alphas.data)


class TestRoutedExpertsWeights(CustomTestCase):
    def test_get_moe_weights_includes_alphas_and_skips_layer_wide(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        weights = _moe(experts).get_moe_weights()
        ptrs = {w.data_ptr() for w in weights}
        for name in ("w13_weight_packed", "mega_l1_alphas", "mega_l2_alphas"):
            self.assertIn(getattr(experts, name).data_ptr(), ptrs)
        self.assertNotIn(experts.layer_scale.data_ptr(), ptrs)
        self.assertTrue(all(w.shape[0] == NUM_LOCAL for w in weights))

    def test_fused_shared_slots_are_excluded(self):
        experts = _experts(num_local=NUM_LOCAL + 1)
        weights = _moe(experts, num_fused_shared=1).get_moe_weights()
        self.assertTrue(all(w.shape[0] == NUM_LOCAL for w in weights))

    def test_collect_keeps_only_sparse_layers_in_range(self):
        sparse = _moe(_experts())
        layers = [
            SimpleNamespace(mlp=nn.Identity()),
            SimpleNamespace(mlp=sparse),
            SimpleNamespace(mlp=_moe(_experts())),
        ]
        model = SimpleNamespace(layers=layers, start_layer=0, end_layer=2)
        out = collect_routed_experts_weights(model)
        self.assertEqual(list(out), [1])
        self.assertEqual(len(out[1]), len(sparse.get_moe_weights()))

    def test_model_property_reads_the_live_expert_tensors(self):
        # The checkpoint loads the VL class; the text-only class serves the same hook.
        for model_cls in (
            MiniMaxM3SparseForConditionalGeneration,
            MiniMaxM3SparseForCausalLM,
        ):
            with self.subTest(model_cls=model_cls.__name__):
                experts = _experts()
                model = model_cls.__new__(model_cls)
                nn.Module.__init__(model)
                model.model = SimpleNamespace(
                    layers=[
                        SimpleNamespace(mlp=nn.Identity()),
                        SimpleNamespace(mlp=_moe(experts)),
                    ],
                    start_layer=0,
                    end_layer=2,
                )
                weights = model.routed_experts_weights_of_layer
                self.assertEqual(list(weights), [1])
                self.assertIn(
                    experts.w13_weight_packed.data_ptr(),
                    {w.data_ptr() for w in weights[1]},
                )
                # A post-load pass may swap a parameter's storage.
                experts.w13_weight_packed.data = torch.zeros(NUM_LOCAL, 8, 4)
                self.assertIn(
                    experts.w13_weight_packed.data_ptr(),
                    {w.data_ptr() for w in model.routed_experts_weights_of_layer[1]},
                )

    def test_layer_ids_are_read_without_collecting_any_layer(self):
        experts = _experts()
        sparse = _moe(experts)
        sparse.get_moe_weights = mock.Mock(wraps=sparse.get_moe_weights)
        model = SimpleNamespace(
            layers=[
                SimpleNamespace(mlp=nn.Identity()),
                SimpleNamespace(mlp=sparse),
            ],
            start_layer=0,
            end_layer=2,
        )
        weights = collect_routed_experts_weights(model)
        self.assertEqual(list(weights.keys()), [1])
        self.assertEqual(len(weights), 1)
        sparse.get_moe_weights.assert_not_called()
        self.assertIsNotNone(weights[1])
        sparse.get_moe_weights.assert_called_once()
        with self.assertRaises(KeyError):
            weights[0]


class TestPerExpertParamsAreExpertLeading(CustomTestCase):
    def _layer(self):
        experts = _trtllm_experts()
        _set_mega_moe_alphas(experts)
        _set_trtllm_swiglu_params(experts)
        experts.register_parameter(
            "w13_weight_scale",
            nn.Parameter(torch.ones(NUM_LOCAL, 8, 2), requires_grad=False),
        )
        return experts

    def test_check_is_off_without_a_published_exec_config(self):
        # Standalone kernel tests prepare weights with no server config.
        context = mock.Mock()
        context.is_config_namespace_published.return_value = False
        get_exec = mock.Mock(side_effect=AssertionError("exec read"))
        with mock.patch.multiple(
            "sglang.srt.layers.quantization.minimax_m3_nvfp4",
            get_context=mock.Mock(return_value=context),
            get_exec=get_exec,
        ):
            self.assertFalse(_eplb_enabled())
        get_exec.assert_not_called()

    def test_expert_leading_layout_passes(self):
        _check_eplb_moves_per_expert_params(self._layer())

    def test_flattened_block_scales_are_refused_by_name(self):
        experts = self._layer()
        experts.w13_weight_scale.data = torch.ones(NUM_LOCAL * 8, 2)
        experts.mega_l2_alphas.data = torch.ones(1, NUM_LOCAL)
        with self.assertRaisesRegex(
            ValueError, r"w13_weight_scale\(32, 2\), mega_l2_alphas\(1, 4\)"
        ):
            _check_eplb_moves_per_expert_params(experts)


_NVFP4_QUANT_CONFIG = {
    "quant_method": "mxfp8",
    "moe_quant_algo": "NVFP4",
    "moe_quant_format": "nvfp4-pack-quantized",
}


def _resolve(quant_config, platform, enable_eplb=True, **options):
    hf_config = SimpleNamespace(
        architectures=["MiniMaxM3SparseForConditionalGeneration"]
    )
    if quant_config is not None:
        hf_config.quantization_config = quant_config
    args = dict(
        quantization=None,
        _quantization_explicitly_unset=False,
        enable_eplb=enable_eplb,
        speculative_algorithm=None,
        page_size=None,
        moe_runner_backend="auto",
        moe_a2a_backend="none",
        fp8_gemm_runner_backend="auto",
        disaggregation_mode="null",
        kv_cache_dtype="auto",
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        tp_size=4,
        ep_size=4,
        enable_aiter_allreduce_fusion=False,
    )
    args.update(options)
    facts = dict(
        is_hip=False, is_gfx95=False, is_blackwell=False, is_sm100=False, is_sm90=False
    )
    facts.update(platform)
    with override_platform(**facts), envs.USE_ROCM_AITER_ROPE_BACKEND.override("0"):
        return _minimax_m3_overrides(SimpleNamespace(**args), hf_config)


_BLACKWELL = dict(is_blackwell=True, is_sm100=True)
_GFX950 = dict(is_hip=True, is_gfx95=True)


class TestEplbIsScopedToNvfp4MegaMoe(CustomTestCase):
    def test_nvfp4_megamoe_defaults_pass(self):
        # The default runner resolves the a2a backend to megamoe on its own.
        overrides = _resolve(_NVFP4_QUANT_CONFIG, _BLACKWELL)
        self.assertEqual(overrides["moe_a2a_backend"], "megamoe")

    def test_nvfp4_routed_runner_with_megamoe_passes(self):
        _resolve(
            _NVFP4_QUANT_CONFIG,
            _BLACKWELL,
            moe_runner_backend="flashinfer_trtllm_routed",
            moe_a2a_backend="megamoe",
        )

    def test_nvfp4_routed_runner_without_megamoe_is_refused(self):
        with self.assertRaisesRegex(ValueError, "moe_a2a_backend=none"):
            _resolve(
                _NVFP4_QUANT_CONFIG,
                _BLACKWELL,
                moe_runner_backend="flashinfer_trtllm_routed",
                ep_size=2,
            )

    def test_mxfp8_on_gfx950_is_refused(self):
        with self.assertRaisesRegex(ValueError, "quantization=mxfp8"):
            _resolve({"quant_method": "mxfp8"}, _GFX950, moe_runner_backend="aiter")

    def test_unquantized_is_refused(self):
        with self.assertRaisesRegex(ValueError, "quantization=None"):
            _resolve(None, _BLACKWELL)

    def test_nvfp4_off_blackwell_is_refused(self):
        with self.assertRaisesRegex(ValueError, "moe_runner_backend=marlin"):
            _resolve(_NVFP4_QUANT_CONFIG, dict(is_sm90=True))

    def test_nvfp4_megamoe_on_non_sm100_blackwell_is_refused(self):
        with self.assertRaisesRegex(ValueError, "SM100"):
            _resolve(
                _NVFP4_QUANT_CONFIG,
                dict(is_blackwell=True, is_sm100=False),
                moe_a2a_backend="megamoe",
            )

    def test_unsupported_configs_still_resolve_without_eplb(self):
        for quant_config, platform, options in (
            (
                _NVFP4_QUANT_CONFIG,
                _BLACKWELL,
                dict(moe_runner_backend="flashinfer_trtllm_routed"),
            ),
            ({"quant_method": "mxfp8"}, _GFX950, dict(moe_runner_backend="aiter")),
            (None, _BLACKWELL, {}),
        ):
            with self.subTest(quant_config=quant_config, platform=platform):
                self.assertIsInstance(
                    _resolve(quant_config, platform, enable_eplb=False, **options),
                    dict,
                )


if __name__ == "__main__":
    unittest.main()
