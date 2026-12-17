"""CPU regression tests for Quark MXFP4 MoE loading and runner plumbing."""

import enum
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
    )


def _capturing_runner(store):
    class _Runner:
        def run(self, dispatch_output, quant_info):
            store["quant_info"] = quant_info
            return "ran"

    return _Runner()


def test_apply_weights_forwards_swiglu_limit_when_clamped(monkeypatch):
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


# SiTU w13 at toy size: two 16-row blocks per gate/up half, so an interleave moves rows.
# _HIDDEN != 2 * _INTER keeps w13 and w2 apart by row count in _FakeShuffles.
_E, _INTER, _HIDDEN = 2, 32, 96


try:
    from aiter.ops.flydsl.moe_common import GateMode as _GateMode

    _moe_common_stub = None
except ImportError:

    class _GateMode(enum.Enum):
        SEPARATED = "separated"
        INTERLEAVE = "interleave"

    _moe_common_stub = SimpleNamespace(GateMode=_GateMode)


def _interleave_gate_up(t):
    """AITER's gate/up interleave of w13 rows in 16-row blocks: g0 u0 g1 u1 ..."""
    return t.reshape(_E, 2, _INTER // 16, 16, -1).transpose(1, 2).reshape(t.shape)


def _deinterleave_gate_up(t):
    return t.reshape(_E, _INTER // 16, 2, 16, -1).transpose(1, 2).reshape(t.shape)


class _FakeShuffles:
    """AITER's preshuffles reduced to the gate/up interleave, recording each call."""

    def __init__(self):
        self.calls = []

    def _record(self, fn, src, gate_up=None):
        rows = src.shape[0] if src.dim() == 2 else src.shape[1]
        is_w13 = rows in (2 * _INTER, _E * 2 * _INTER)
        self.calls.append((fn, "w13" if is_w13 else "w2", gate_up))

    def shuffle_weight_a16w4(self, src, nlane, gate_up):
        self._record("shuffle_weight_a16w4", src, gate_up)
        src = src.detach()
        return _interleave_gate_up(src) if gate_up else src.clone()

    def shuffle_scale_a16w4(self, src, experts_cnt, gate_up):
        self._record("shuffle_scale_a16w4", src, gate_up)
        return _interleave_gate_up(src) if gate_up else src.clone()

    def shuffle_weight(self, src, layout):
        self._record("shuffle_weight", src)
        return src.detach().clone()

    def e8m0_shuffle(self, src):
        self._record("e8m0_shuffle", src)
        return src.clone()

    def w13(self):
        return [(fn, gate_up) for fn, which, gate_up in self.calls if which == "w13"]


def _situ_layer():
    """Every w13 row has its own byte and scale, so the gate and up halves differ."""
    layer = torch.nn.Module()
    row = torch.arange(_E * 2 * _INTER, dtype=torch.uint8).view(_E, 2 * _INTER, 1)
    params = {
        "w13_weight": row.expand(-1, -1, _HIDDEN // 2),
        "w13_weight_scale": (row + 0x40).expand(-1, -1, _HIDDEN // 32),
        "w2_weight": torch.full((_E, _HIDDEN, _INTER // 2), 0xEE, dtype=torch.uint8),
        "w2_weight_scale": torch.full(
            (_E, _HIDDEN, _INTER // 32), 0x7F, dtype=torch.uint8
        ),
    }
    for name, tensor in params.items():
        layer.register_parameter(
            name, torch.nn.Parameter(tensor.contiguous(), requires_grad=False)
        )
    layer.moe_runner_config = MoeRunnerConfig(activation="situ")
    return layer


def _read_gate_up(tensor, gate_mode):
    """The w13 gate and up rows as a kernel given `gate_mode` reads them."""
    rows = tensor.view(torch.uint8).reshape(_E, 2 * _INTER, -1)
    if gate_mode == _GateMode.INTERLEAVE.value:
        rows = _deinterleave_gate_up(rows)
    return rows[:, :_INTER], rows[:, _INTER:]


def _configure_situ(monkeypatch, *, a8w4, a4w4, gfx95=True, triton_w4a16=False):
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    if _moe_common_stub is not None:
        monkeypatch.setitem(
            sys.modules, "aiter.ops.flydsl.moe_common", _moe_common_stub
        )
    monkeypatch.setattr(mxfp4, "is_gfx95_supported", lambda: gfx95)
    for name, value in (
        ("_use_triton_w4a16", triton_w4a16),
        ("_use_aiter_moe_layout", True),
        ("_is_gfx95", gfx95),
        ("_is_shuffle_moe_mxfp4", gfx95),
        ("_is_gfx1250", False),
    ):
        monkeypatch.setattr(quark_w4a4_mxfp4_moe, name, value)
    for name, value in (("AITER_SITUV2_A8W4", a8w4), ("AITER_SITUV2_A4W4", a4w4)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    shuffles = _FakeShuffles()
    for name in (
        "shuffle_weight_a16w4",
        "shuffle_scale_a16w4",
        "shuffle_weight",
        "e8m0_shuffle",
    ):
        monkeypatch.setattr(
            quark_w4a4_mxfp4_moe, name, getattr(shuffles, name), raising=False
        )
    return shuffles


@pytest.mark.parametrize(
    ("a8w4", "a4w4", "w13_shuffles", "scale_dim", "gate_mode"),
    [
        # A16W4, the default: separated, 2-D scales.
        (
            None,
            None,
            [("shuffle_weight_a16w4", False), ("shuffle_scale_a16w4", False)],
            2,
            _GateMode.SEPARATED,
        ),
        # A8W4 reads w13 gate/up-interleaved, alone or winning over A4W4.
        (
            "1",
            None,
            [("shuffle_weight_a16w4", True), ("shuffle_scale_a16w4", True)],
            2,
            _GateMode.INTERLEAVE,
        ),
        (
            "1",
            "1",
            [("shuffle_weight_a16w4", True), ("shuffle_scale_a16w4", True)],
            2,
            _GateMode.INTERLEAVE,
        ),
        # A4W4 takes the generic separated layout with 3-D scales.
        (
            None,
            "1",
            [("e8m0_shuffle", None), ("shuffle_weight", None)],
            3,
            _GateMode.SEPARATED,
        ),
    ],
)
def test_situ_w13_packing_matches_runner_gate_mode(
    monkeypatch, a8w4, a4w4, w13_shuffles, scale_dim, gate_mode
):
    shuffles = _configure_situ(monkeypatch, a8w4=a8w4, a4w4=a4w4)
    layer = _situ_layer()
    gate, up = _read_gate_up(layer.w13_weight.data.clone(), _GateMode.SEPARATED.value)
    gate_scale, up_scale = _read_gate_up(
        layer.w13_weight_scale.data.clone(), _GateMode.SEPARATED.value
    )
    scheme = _make_scheme()
    scheme._owns_moe_weight_layout = True
    scheme.process_weights_after_loading(layer)

    layer.dispatcher = SimpleNamespace(expert_mask_gpu=None)
    scheme.moe_runner_config = layer.moe_runner_config
    store = {}
    scheme.runner = _capturing_runner(store)
    scheme.apply_weights(layer, dispatch_output=object())

    quant_info = store["quant_info"]
    assert shuffles.w13() == w13_shuffles
    assert quant_info.fused_moe_kwargs == {"gate_mode": gate_mode.value}
    assert quant_info.w13_scale.dim() == scale_dim
    assert quant_info.w13_weight.is_shuffled
    read_gate, read_up = _read_gate_up(quant_info.w13_weight, gate_mode.value)
    read_gate_scale, read_up_scale = _read_gate_up(
        quant_info.w13_scale, gate_mode.value
    )
    assert torch.equal(read_gate, gate) and torch.equal(read_up, up)
    assert torch.equal(read_gate_scale, gate_scale)
    assert torch.equal(read_up_scale, up_scale)


@pytest.mark.parametrize("a8w4", [None, "1"])
def test_situ_is_refused_at_load_on_gfx942(monkeypatch, a8w4):
    # gfx942 runs Quark MXFP4 MoE as W4A16, whose activation is plain SwiGLU.
    _configure_situ(monkeypatch, a8w4=a8w4, a4w4=None, gfx95=False, triton_w4a16=True)
    monkeypatch.setitem(
        sys.modules,
        "triton_kernels.matmul",
        SimpleNamespace(FlexCtx=None, PrecisionConfig=None),
    )
    scheme = _make_scheme()
    scheme.moe_runner_config = MoeRunnerConfig(activation="situ")

    with pytest.raises(AssertionError, match="only supports silu, got situ"):
        scheme.process_weights_after_loading(_situ_layer())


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
