"""CPU regression tests for Quark MXFP4 MoE loading and runner plumbing."""

import dataclasses
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.kernels.ops.moe import smallm_moe_gfx950
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.quark.quark import QuarkFusedMoEMethod
from sglang.srt.layers.quantization.quark.schemes import (
    quark_w4a4_mxfp4_moe as quark_moe,
)
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=3, suite="base-b-test-1-gpu-small-amd-mi35x")


def _make_scheme() -> QuarkW4A4MXFp4MoE:
    # is_checkpoint_mxfp4_serialized=True skips the gfx95 hardware check.
    return QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )


def _fake_layer():
    # dtype uint8 so we never hit the float4_e2m1fn_x2 view branch (also guarded
    # by delattr in the apply_weights tests below).
    return SimpleNamespace(
        w13_weight=torch.zeros(1, dtype=torch.uint8),
        w2_weight=torch.zeros(1, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(1, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(1, dtype=torch.uint8),
        dispatcher=SimpleNamespace(expert_mask_gpu=torch.zeros(1)),
        # create_weights sets it; the preshuffle sets it to True.
        w13_gu_interleaved=False,
    )


def _capturing_runner(store):
    class _Runner:
        def run(self, dispatch_output, quant_info):
            store["quant_info"] = quant_info
            return "ran"

    return _Runner()


def test_apply_weights_forwards_swiglu_limit_when_clamped(monkeypatch):
    import sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe as mod

    monkeypatch.setattr(mod, "_use_triton_w4a16", False)
    monkeypatch.setattr(mod, "_is_gfx95", False)
    monkeypatch.setattr(mod, "_is_gfx1250", False)
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    scheme = _make_scheme()
    monkeypatch.setattr(
        "sglang.srt.layers.moe.moe_runner.aiter.is_gfx95_supported",
        lambda: True,
    )
    scheme.moe_runner_config = MoeRunnerConfig(
        activation="silu",
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
    )
    store = {}
    scheme.runner = _capturing_runner(store)

    result = scheme.apply_weights(_fake_layer(), dispatch_output=object())

    assert result == "ran"
    assert store["quant_info"].swiglu_limit == 7.0


def _deterministic_mode(monkeypatch, enabled):
    monkeypatch.setattr(
        "sglang.srt.layers.moe.moe_runner.aiter.deterministic_inference_enabled",
        lambda: enabled,
    )


_PRESHUFFLE_BASE = dict(
    deterministic=True,
    activation="swiglu_oai",
    supports_option=True,
    owns_runner=True,
    ep_size=1,
    expert_mask=None,
    params_dtype=torch.bfloat16,
    hidden=512,
    a2_scale=None,
    stage2_scatter=None,
)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, True),  # SwiGLU experts
        ({"activation": "silu"}, True),  # gated SiLU experts (GLM-5.3)
        ({"deterministic": False}, False),  # normal mode is unchanged
        ({"activation": "gelu"}, False),  # not covered
        ({"supports_option": False}, False),  # AITER without the option
        # the Gluon backend prepares its own weights from the default layout
        ({"owns_runner": False}, False),
        ({"expert_mask": torch.ones(2)}, False),  # expert parallel
        # EP on the standard dispatcher: its expert mask is built at the first dispatch
        ({"ep_size": 2}, False),
        ({"params_dtype": torch.float16}, False),  # AITER's option is bf16-only
        ({"hidden": 2880}, False),  # outside AITER's validated hidden sizes
        # the runtime check keeps these on the default path, so load must too
        ({"a2_scale": torch.ones(1)}, False),  # a stage-2 activation scale
        ({"stage2_scatter": torch.zeros(1)}, False),  # a scattered stage-2 output
    ],
)
def test_deterministic_mode_preshuffles_gate_up_interleaved(
    monkeypatch, change, expected
):
    """The gate/up-interleaved preshuffle is only for layers AITER's
    fused_moe(deterministic=True) then runs; every other layer keeps the layout
    its backend and the default AITER path read."""
    # Loaded before the aiter stubs below: with SGLANG_USE_AITER=1 it imports
    # AITER's fused_moe (through top-k), which needs the real modules they replace.
    import sglang.srt.layers.moe.token_dispatcher  # noqa: F401
    import sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe as mod

    case = {**_PRESHUFFLE_BASE, **change}
    deterministic, activation = case["deterministic"], case["activation"]
    supports_option = case["supports_option"]
    fake_contract = ModuleType("aiter.fhmoe_contract")
    fake_contract.FHMOE_BUFFER_MAX_BYTES = (1 << 32) - 1
    monkeypatch.setitem(sys.modules, "aiter.fhmoe_contract", fake_contract)
    # The load-time check builds the runner's quant info, which reads GateMode.
    fake_gate_mode = ModuleType("aiter.ops.flydsl.moe_common")
    fake_gate_mode.GateMode = SimpleNamespace(
        INTERLEAVE=SimpleNamespace(value="INTERLEAVE"),
        SEPARATED=SimpleNamespace(value="SEPARATED"),
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.moe_common", fake_gate_mode)
    monkeypatch.setattr(mod, "_is_gfx95", True)

    monkeypatch.setattr(mod, "_use_triton_w4a16", False)
    monkeypatch.setattr(mod, "_use_aiter_moe_layout", True)
    monkeypatch.setattr(mod, "_is_shuffle_moe_mxfp4", True)
    monkeypatch.setattr(mod, "_is_gfx1250", False)
    _deterministic_mode(monkeypatch, deterministic)
    scheme = _make_scheme()
    scheme._owns_moe_runner = case["owns_runner"]
    scheme._owns_moe_weight_layout = True
    calls = []
    monkeypatch.setattr(
        scheme, "_shuffle_gu_interleaved", lambda layer: calls.append(layer)
    )
    monkeypatch.setattr(mod, "e8m0_shuffle", lambda t: t, raising=False)
    monkeypatch.setattr(mod, "shuffle_weight", lambda t, _: t, raising=False)
    layer = _fake_layer()
    monkeypatch.setattr(
        "sglang.srt.layers.moe.moe_runner.aiter.is_gfx95_supported", lambda: True
    )
    monkeypatch.setattr(
        "sglang.srt.layers.moe.moe_runner.aiter._aiter_fused_moe_supports_deterministic",
        lambda: supports_option,
    )
    layer.moe_runner_config = (
        MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0
        )
        if activation == "swiglu_oai"
        else MoeRunnerConfig(activation=activation)
    )
    layer.moe_runner_config.params_dtype = case["params_dtype"]
    # create_moe_runner sets it before the weights load
    scheme.moe_runner_config = layer.moe_runner_config
    hidden, inter = case["hidden"], 512
    layer.w13_weight = torch.zeros((1, 2 * inter, hidden // 2), dtype=torch.uint8)
    layer.w2_weight = torch.zeros((1, hidden, inter // 2), dtype=torch.uint8)
    layer.dispatcher.expert_mask_gpu = case["expert_mask"]
    layer.moe_ep_size = case["ep_size"]
    layer.w13_weight_scale = torch.zeros((1, 2, 2), dtype=torch.uint8)
    layer.w2_weight_scale = torch.zeros((1, 2, 2), dtype=torch.uint8)
    layer.dispatcher.set_quant_config = lambda config: None
    quant_info = scheme._aiter_quant_info

    def _quant_info_with_stage2(layer):
        info = quant_info(layer)
        kwargs = dict(info.fused_moe_kwargs or {})
        if case["stage2_scatter"] is not None:
            kwargs["stage2_scatter"] = case["stage2_scatter"]
        return dataclasses.replace(
            info, a2_scale=case["a2_scale"], fused_moe_kwargs=kwargs
        )

    monkeypatch.setattr(scheme, "_aiter_quant_info", _quant_info_with_stage2)

    scheme.process_weights_after_loading(layer)

    assert (calls == [layer]) is expected
    assert layer.w13_gu_interleaved is expected


@pytest.mark.parametrize("interleaved", [False, True])
def test_apply_weights_gate_mode_follows_the_preshuffle(monkeypatch, interleaved):
    import sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe as mod

    fake = SimpleNamespace(
        GateMode=SimpleNamespace(
            INTERLEAVE=SimpleNamespace(value="INTERLEAVE"),
            SEPARATED=SimpleNamespace(value="SEPARATED"),
        )
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.moe_common", fake)
    monkeypatch.setattr(mod, "_use_triton_w4a16", False)
    monkeypatch.setattr(mod, "_is_gfx1250", False)
    monkeypatch.setattr(mod, "_is_gfx95", True)
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    scheme = _make_scheme()
    scheme.moe_runner_config = MoeRunnerConfig(activation="silu")
    store = {}
    scheme.runner = _capturing_runner(store)
    layer = _fake_layer()
    layer.w13_gu_interleaved = interleaved

    scheme.apply_weights(layer, dispatch_output=object())

    assert store["quant_info"].fused_moe_kwargs["gate_mode"] == (
        "INTERLEAVE" if interleaved else "SEPARATED"
    )


class TestQuarkMxfp4MoEFlydslPadding(CustomTestCase):
    """AITER's FlyDSL W4A4 MoE takes multiples of 128 intermediate columns: a
    320-column shard pads to 384, not to the generic 512."""

    def _create_weights(
        self,
        runner=None,
        monokernel=False,
        deterministic=False,
        env=None,
        serialized=True,
        gfx95=True,
        flydsl=True,
        hidden_size=64,
        intermediate_size=320,
        moe_ep_size=1,
        smallm=False,
        published=True,
        k3_opt=False,
    ):
        layer = torch.nn.Module()
        layer.moe_runner_config = MoeRunnerConfig(**(runner or {}))
        layer.use_presharded_weights = False
        layer.moe_tp_size = 2
        layer.moe_ep_size = moe_ep_size
        kernel = SimpleNamespace(enable_amd_monokernel=monokernel)
        context = SimpleNamespace(is_config_namespace_published=lambda _: published)
        # The caller's own setting must not decide the cases; None unsets a variable.
        env = {"AITER_FLYDSL_FORCE": "1", **(env or {})}
        kept = {k: v for k, v in os.environ.items() if k not in env}
        kept.update({k: v for k, v in env.items() if v is not None})
        with (
            patch.dict(os.environ, kept, clear=True),
            patch.object(quark_moe, "get_context", return_value=context),
            # The constructor checks gfx95 for online quantization.
            patch.object(quark_moe, "is_gfx95_supported", return_value=gfx95),
            patch.object(quark_moe, "_use_aiter_moe_layout", True),
            patch.object(quark_moe, "_is_gfx95", gfx95),
            patch.object(quark_moe, "_aiter_k3_opt", k3_opt),
            patch.object(quark_moe, "_use_triton_w4a16", False),
            patch.object(
                quark_moe,
                "get_exec",
                return_value=SimpleNamespace(kernel=kernel),
                side_effect=None if published else ValueError("not published"),
            ),
            patch(
                "sglang.srt.layers.moe.moe_runner.aiter.deterministic_inference_enabled",
                return_value=deterministic,
            ),
            patch.object(quark_moe, "_aiter_has_flydsl", return_value=flydsl),
            patch.object(smallm_moe_gfx950, "smallm_moe_enabled", return_value=smallm),
        ):
            scheme = QuarkW4A4MXFp4MoE(
                weight_config={"qscheme": "per_group"},
                input_config={"qscheme": "per_group", "is_dynamic": True},
                is_checkpoint_mxfp4_serialized=serialized,
            )
            scheme.create_weights(
                layer,
                num_experts=2,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size,
                params_dtype=torch.bfloat16,
            )
        layer.scheme = scheme
        return layer

    def test_flydsl_pads_to_a_multiple_of_128_columns(self):
        for force in ("1", None):
            with self.subTest(AITER_FLYDSL_FORCE=force):
                layer = self._create_weights(env={"AITER_FLYDSL_FORCE": force})

                self.assertEqual(layer.intermediate_pad, 64)
                self.assertEqual(tuple(layer.w13_weight.shape), (2, 768, 32))
                self.assertEqual(tuple(layer.w2_weight.shape), (2, 64, 192))
                self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 64, 12))

    def test_a_receiver_gets_the_shapes_and_flags_of_a_processed_seed(self):
        # A remote_instance receiver skips the preshuffle, which rounds W2's scale
        # columns up to a multiple of 8: 12 to 16 at 384 columns, 20 to 24 at 640.
        for intermediate_size, scale_columns in ((320, 16), (640, 24)):
            with self.subTest(intermediate_size=intermediate_size):
                seed, receiver = (
                    self._create_weights(
                        hidden_size=256, intermediate_size=intermediate_size
                    )
                    for _ in range(2)
                )
                with (
                    patch.object(quark_moe, "_use_aiter_moe_layout", True),
                    patch.object(quark_moe, "_use_triton_w4a16", False),
                    patch.object(quark_moe, "_is_shuffle_moe_mxfp4", True),
                    patch.object(
                        QuarkW4A4MXFp4MoE,
                        "_runs_aiter_deterministic_moe",
                        return_value=False,
                    ),
                ):
                    for layer in (seed, receiver):
                        layer.scheme._owns_moe_runner = True
                        layer.scheme._owns_moe_weight_layout = True
                    seed.scheme.process_weights_after_loading(seed)
                    QuarkFusedMoEMethod(None).prepare_weights_on_receiver(receiver)

                def layout(layer):
                    return {
                        name: (p.shape, p.dtype, getattr(p, "is_shuffled", False))
                        for name, p in layer.named_parameters()
                    }

                self.assertEqual(layout(receiver), layout(seed))
                self.assertEqual(seed.w2_weight_scale.shape[-1], scale_columns)

    def test_a_receiver_is_prepared_only_for_serialized_weights_on_aiter(self):
        for owns_runner, serialized in ((True, True), (False, True), (True, False)):
            with self.subTest(owns_runner=owns_runner, serialized=serialized):
                layer = self._create_weights(serialized=serialized)
                layer.scheme._owns_moe_runner = owns_runner
                processed = []
                with patch.object(
                    layer.scheme, "process_weights_after_loading", processed.append
                ):
                    QuarkFusedMoEMethod(None).prepare_weights_on_receiver(layer)
                expected = [layer] if owns_runner and serialized else []
                self.assertEqual(processed, expected)

    def test_no_flydsl_probe_without_aiter_padding(self):
        with patch.object(quark_moe, "_pads_for_flydsl_mxfp4") as probe:
            layer = self._create_weights(k3_opt=True)
        probe.assert_not_called()
        self.assertEqual(layer.intermediate_pad, 0)

    def test_other_paths_keep_the_generic_alignment(self):
        cases = {
            "amd_monokernel": {"monokernel": True},
            "deterministic_inference": {"deterministic": True},
            "situ": {"runner": {"activation": "situ"}},
            "swiglu_limit": {"runner": {"swiglu_limit": 10.0}},
            "swiglu_oai_clamp": {
                "runner": {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0}
            },
            "flydsl_not_forced": {"env": {"AITER_FLYDSL_FORCE": "0"}},
            "flydsl_not_importable": {"flydsl": False},
            "not_gfx95": {"gfx95": False},
            "online_quantization": {"serialized": False},
            "no_published_server_config": {"published": False},
        }
        for case, kwargs in cases.items():
            with self.subTest(case=case):
                layer = self._create_weights(**kwargs)
                self.assertEqual(layer.intermediate_pad, 192)
                self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 64, 16))

    # Qwen3.5-397B-A17B at TP8: 128 columns per rank, top-10 (11 with the shared expert fused).
    # _tp8 pins the small-M kernel's widths, so the result does not follow its table.
    _TP8 = {"hidden_size": 4096, "intermediate_size": 128, "smallm": True}

    def _tp8(self, top_k=10, smallm_widths=(256,), **kwargs):
        runner = {"top_k": top_k, "params_dtype": torch.bfloat16}
        caps = dict.fromkeys(smallm_widths, 40)
        with patch.dict(smallm_moe_gfx950.MAX_TOK_DISPATCH, caps, clear=True):
            return self._create_weights(runner=runner, **{**self._TP8, **kwargs})

    def test_keeps_the_generic_width_the_small_m_kernel_serves(self):
        # gfx950's small-M MoE kernel serves this shard's small batches only at
        # AITER's generic 256-column alignment.
        for top_k in (10, 11):
            with self.subTest(top_k=top_k):
                layer = self._tp8(top_k)
                self.assertEqual(layer.intermediate_pad, 128)
                self.assertEqual(tuple(layer.w2_weight.shape), (2, 4096, 128))

    def test_flydsl_width_where_the_small_m_kernel_does_not_decide(self):
        cases = {
            "small_m_kernel_off": {"smallm": False},
            "expert_parallel": {"moe_ep_size": 2},
            "top_8": {"top_k": 8},
            "small_m_kernel_at_128_columns": {"smallm_widths": (256, 128)},
        }
        for case, kwargs in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self._tp8(**kwargs).intermediate_pad, 0)


class TestOnlineWeightLoader(CustomTestCase):
    def test_nonlocal_w13_after_quantization(self):
        self._check_no_copy("w13")

    def test_nonlocal_w2_after_quantization(self):
        self._check_no_copy("w2")

    def test_invalid_weight_name(self):
        self._check_no_copy("invalid")

    def _check_no_copy(self, name):
        packed = torch.nn.Parameter(
            torch.ones(1, 2, 2, dtype=torch.uint8), requires_grad=False
        )
        layer = SimpleNamespace(
            w13_weight=packed,
            w2_weight=packed,
            _w13_loaded_numel=8,
            _w2_loaded_numel=8,
            _load_device=torch.device("cpu"),
        )
        original_loader = MagicMock()
        loader = _make_scheme().get_online_weight_loader(layer, original_loader)
        args = (
            packed,
            torch.ones(2, 4),
            f"{name}_weight",
            "w2" if name == "w2" else "w1",
            1,
        )
        with patch(
            "sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe.dynamic_mxfp4_quant"
        ) as quantize:
            if name == "invalid":
                with self.assertRaisesRegex(ValueError, "Expected w13 or w2"):
                    loader(*args)
            else:
                loader(*args)
            quantize.assert_not_called()
        original_loader.assert_called_once()
        self.assertIs(layer.w13_weight, packed)
        self.assertIs(layer.w2_weight, packed)
        self.assertEqual(layer._w13_loaded_numel, 8)
        self.assertEqual(layer._w2_loaded_numel, 8)
        torch.testing.assert_close(packed, torch.ones_like(packed))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
