"""CPU regression tests for Quark MXFP4 MoE loading and runner plumbing."""

import dataclasses
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.moe_runner import aiter as aiter_runner
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe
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


def _aiter_scheme(monkeypatch, *, is_draft, supports_stage2_fp8=True):
    """A gfx95 scheme whose create_moe_runner picked the AITER runner."""
    monkeypatch.setattr(quark_w4a4_mxfp4_moe, "_is_gfx95", True)
    monkeypatch.setattr(quark_w4a4_mxfp4_moe, "_is_gfx1250", False)
    monkeypatch.setattr(quark_w4a4_mxfp4_moe, "MoeRunner", lambda *args: None)
    monkeypatch.setattr(
        moe_utils, "get_moe_runner_backend", lambda: MoeRunnerBackend.AITER
    )
    monkeypatch.setattr(
        aiter_runner,
        "_aiter_fused_moe_supports_stage2_fp8",
        lambda: supports_stage2_fp8,
    )
    scheme = _make_scheme()
    layer = _fake_layer()
    layer.is_draft = is_draft
    scheme.create_moe_runner(layer, MoeRunnerConfig(activation="silu"))
    return scheme, layer


@pytest.mark.parametrize(
    "flag, is_draft, deterministic, expected",
    [
        (True, False, False, True),
        (True, True, False, None),
        (True, False, True, None),
        (False, False, False, None),
    ],
)
def test_stage2_fp8_target_layers_only(
    monkeypatch, flag, is_draft, deterministic, expected
):
    """Neither a draft's layers nor layers preshuffled for deterministic mode ask
    for the FP8 stage-2 output."""
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.moe_common",
        SimpleNamespace(
            GateMode=SimpleNamespace(
                SEPARATED=SimpleNamespace(value=1), INTERLEAVE=SimpleNamespace(value=2)
            )
        ),
    )
    with envs.SGLANG_AITER_MOE_STAGE2_FP8.override(flag):
        scheme, layer = _aiter_scheme(monkeypatch, is_draft=is_draft)
    layer.w13_gu_interleaved = deterministic
    store = {}
    scheme.runner = _capturing_runner(store)

    scheme.apply_weights(layer, dispatch_output=object())

    kwargs = store["quant_info"].fused_moe_kwargs
    assert kwargs["gate_mode"] == (2 if deterministic else 1)
    assert kwargs.get("stage2_fp8") is expected


def test_stage2_fp8_needs_aiter_support(monkeypatch):
    with envs.SGLANG_AITER_MOE_STAGE2_FP8.override(True):
        with pytest.raises(RuntimeError, match="stage2_fp8"):
            _aiter_scheme(monkeypatch, is_draft=False, supports_stage2_fp8=False)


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
