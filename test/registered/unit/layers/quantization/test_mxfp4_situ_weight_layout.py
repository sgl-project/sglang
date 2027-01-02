import inspect
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


def _set_situ_env(monkeypatch, a8w4, a4w4):
    monkeypatch.delenv("AITER_SITUV2_A8W4", raising=False)
    monkeypatch.delenv("AITER_SITUV2_A4W4", raising=False)
    if a8w4 is not None:
        monkeypatch.setenv("AITER_SITUV2_A8W4", a8w4)
    if a4w4 is not None:
        monkeypatch.setenv("AITER_SITUV2_A4W4", a4w4)


# AITER's A16W4 SiTUv2 kernel reads the separated w13 layout, so only A8W4
# (gfx95) may get the gate/up-interleaved one. Giving A16W4 that layout made
# the MoE output nearly orthogonal to the reference on gfx942.
@pytest.mark.parametrize(
    ("gfx95", "a8w4", "a4w4", "expected"),
    [
        (False, None, None, False),
        (False, "0", "1", False),
        (False, "1", "0", False),
        (True, None, None, False),
        (True, "0", "1", False),
        (True, "1", "0", True),
        (True, "1", "1", True),
        (True, "true", None, False),
    ],
)
def test_aiter_situ_weight_layout_is_gu_interleaved_only_for_a8w4(
    monkeypatch, gfx95, a8w4, a4w4, expected
):
    from sglang.srt.layers.quantization import mxfp4

    monkeypatch.setattr(mxfp4, "is_gfx95_supported", lambda: gfx95)
    _set_situ_env(monkeypatch, a8w4, a4w4)

    assert mxfp4._aiter_situ_uses_gu_interleaved_weights() is expected


@pytest.mark.parametrize(
    ("gfx95", "a8w4", "a4w4", "expected"),
    [
        (True, None, None, False),
        (True, "0", "1", False),
        (True, "1", "0", True),
        (True, "1", "1", True),
        (False, "1", "0", False),
        (True, "true", None, False),
    ],
)
def test_aiter_situ_a8w4_route_matches_activation_mode_precedence(
    monkeypatch, gfx95, a8w4, a4w4, expected
):
    from sglang.srt.layers.quantization import mxfp4

    monkeypatch.setattr(mxfp4, "is_gfx95_supported", lambda: gfx95)
    _set_situ_env(monkeypatch, a8w4, a4w4)

    assert mxfp4._aiter_situ_uses_a8w4() is expected


@pytest.mark.parametrize(
    ("a8w4", "a4w4", "expected"),
    [
        (None, None, False),
        ("0", "1", True),
        ("1", "0", False),
        ("1", "1", False),
        (None, "true", False),
        ("true", "1", True),
    ],
)
def test_aiter_situ_a4w4_route_yields_to_a8w4(monkeypatch, a8w4, a4w4, expected):
    from sglang.srt.layers.quantization import mxfp4

    _set_situ_env(monkeypatch, a8w4, a4w4)

    assert mxfp4._aiter_situ_uses_a4w4() is expected


# Sizes at AITER's 256 alignment: create_weights adds no padding, and AITER's generic
# preshuffle gives the same bytes as its a16w4 one with gate_up=False.
# _HIDDEN != 2 * _INTER tells w13 and w2 apart by row count.
_E, _INTER, _HIDDEN = 2, 256, 256
_SHUFFLES = (
    "shuffle_weight",
    "shuffle_scale",
    "shuffle_weight_a16w4",
    "shuffle_scale_a16w4",
)


class _ShuffleSpy:
    """Calls AITER's preshuffles and records, per call, the projection, the tensor
    and whether the call asks AITER to interleave gate/up."""

    def __init__(self, monkeypatch, module, functions):
        self.calls = []
        for name, fn in functions.items():
            monkeypatch.setattr(module, name, self._wrap(fn), raising=False)

    def _wrap(self, fn):
        signature = inspect.signature(fn)

        def spy(src, *args, **kwargs):
            call = signature.bind(src, *args, **kwargs)
            call.apply_defaults()
            # shuffle_weight and shuffle_scale honor gate_up only with is_guinterleave.
            interleave = bool(call.arguments.get("gate_up", False)) and bool(
                call.arguments.get("is_guinterleave", True)
            )
            rows = src.shape[1] if src.dim() == 3 else src.shape[0] // _E
            self.calls.append(
                (
                    "w13" if rows == 2 * _INTER else "w2",
                    "weight" if src.dim() == 3 else "scale",
                    interleave,
                )
            )
            return fn(src, *args, **kwargs)

        return spy

    def interleaved(self, projection, tensor):
        return [i for p, t, i in self.calls if (p, t) == (projection, tensor)]


def _checkpoint():
    generator = torch.Generator().manual_seed(0)

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    return {
        "w13_weight": packed(_E, 2 * _INTER, _HIDDEN // 2),
        "w13_weight_scale": packed(_E, 2 * _INTER, _HIDDEN // 32),
        "w2_weight": packed(_E, _HIDDEN, _INTER // 2),
        "w2_weight_scale": packed(_E, _HIDDEN, _INTER // 32),
    }


def _aiter_w13(w13, w13_scale, interleave):
    """w13 and its scale in the layout AITER's stage 1 reads for `interleave`."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    weight = shuffle_weight_a16w4(w13, 16, interleave).view(torch.uint8)
    scale = shuffle_scale_a16w4(w13_scale.view(-1, w13_scale.shape[-1]), _E, interleave)
    return weight, scale


def _native_layer(monkeypatch, config):
    import aiter.ops.shuffle as aiter_shuffle

    from sglang.srt.layers.quantization import mxfp4

    for name, value in (
        ("_use_aiter", True),
        ("_aiter_k3_opt", False),
        ("_is_cpu", False),
        ("_is_xpu", False),
    ):
        monkeypatch.setattr(mxfp4, name, value)
    spy = _ShuffleSpy(
        monkeypatch,
        mxfp4,
        {name: getattr(aiter_shuffle, name) for name in _SHUFFLES},
    )
    method = mxfp4.Mxfp4MoEMethod(prefix="model.layers.0.mlp.experts")
    layer = torch.nn.Module()
    layer.hidden_size = _HIDDEN
    layer.intermediate_size_per_partition = _INTER
    layer.num_local_experts = _E
    layer.moe_runner_config = config
    method.create_weights(
        layer,
        num_experts=_E,
        hidden_size=_HIDDEN,
        intermediate_size_per_partition=_INTER,
        params_dtype=torch.bfloat16,
    )
    return layer, method, method.apply, spy


def _quark_layer(monkeypatch, config, gfx95):
    import aiter.ops.shuffle as aiter_shuffle
    from aiter.utility.fp4_utils import e8m0_shuffle

    from sglang.srt.layers.quantization.quark.schemes import (
        quark_w4a4_mxfp4_moe as quark,
    )

    for name, value in (
        ("_use_triton_w4a16", False),
        ("_use_aiter_moe_layout", True),
        ("_is_gfx95", gfx95),
        ("_is_shuffle_moe_mxfp4", gfx95),
        ("_is_gfx1250", False),
    ):
        monkeypatch.setattr(quark, name, value)
    spy = _ShuffleSpy(
        monkeypatch,
        quark,
        {
            "shuffle_weight": aiter_shuffle.shuffle_weight,
            "shuffle_weight_a16w4": aiter_shuffle.shuffle_weight_a16w4,
            "shuffle_scale_a16w4": aiter_shuffle.shuffle_scale_a16w4,
            "e8m0_shuffle": e8m0_shuffle,
        },
    )
    scheme = quark.QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    scheme._owns_moe_weight_layout = True
    layer = torch.nn.Module()
    for name, tensor in _checkpoint().items():
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.empty(tensor.shape, dtype=tensor.dtype), requires_grad=False
            ),
        )
    layer.moe_runner_config = config
    # create_weights sets it; the A8W4 preshuffle sets it to True.
    layer.w13_gu_interleaved = False
    return layer, scheme, scheme.apply_weights, spy


def _load_checkpoint(layer, checkpoint):
    for name, tensor in checkpoint.items():
        getattr(layer, name).data.copy_(tensor)


def _situ_config():
    """Kimi-K3's: w13 loads as [gate; up] and the SiTU betas come from the config."""
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    return MoeRunnerConfig(
        activation="situ",
        gate_up_interleaved=False,
        gemm1_alpha=4.0,
        gemm1_clamp_limit=25.0,
    )


def _capture_fused_moe(monkeypatch, gfx95, config):
    """A runner that hands the layer's quant info to AiterRunnerCore.run and
    records the arguments it passes to aiter's fused_moe."""
    from sglang.srt.layers.moe.moe_runner import aiter as aiter_runner

    captured = {}

    def fake_fused_moe(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"]

    monkeypatch.setitem(
        sys.modules, "aiter.fused_moe", SimpleNamespace(fused_moe=fake_fused_moe)
    )
    for name, value in (
        ("is_gfx95_supported", lambda: gfx95),
        ("_SMALLM_MOE_ON", False),
        ("_aiter_fused_moe_supports_output", lambda: False),
    ):
        monkeypatch.setattr(aiter_runner, name, value)
    core = SimpleNamespace(config=config)

    class _Runner:
        def run(self, dispatch_output, quant_info):
            topk_weights, topk_ids, _ = dispatch_output.topk_output
            runner_input = aiter_runner.AiterRunnerInput(
                hidden_states=dispatch_output.hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                quant_type=quant_info.quant_type,
            )
            return aiter_runner.AiterRunnerCore.run(core, runner_input, quant_info, {})

    return _Runner(), captured


@pytest.mark.parametrize(
    ("path", "gfx95", "a8w4", "a4w4", "interleave", "scale_dim"),
    [
        # A16W4, the default.
        ("native", True, None, None, False, 2),
        ("quark", True, None, None, False, 2),
        # A8W4 reads w13 gate/up-interleaved, alone or winning over A4W4.
        ("native", True, "1", None, True, 2),
        ("native", True, "1", "1", True, 2),
        ("quark", True, "1", None, True, 2),
        ("quark", True, "1", "1", True, 2),
        # A4W4 reads separated gate/up; Quark gives it 3-D scales.
        ("native", True, None, "1", False, 2),
        ("quark", True, None, "1", False, 3),
        # gfx942's A8W4 also reads separated gate/up, but requires also a relayout
        # (shuffle_{weight,scale}_a8w4_gfx942) that SGLang doesn't apply.
        # Quark refuses SiTU on gfx942 (test_quark_w4a4_mxfp4_moe.py).
        ("native", False, "1", None, False, 2),
    ],
)
def test_situ_w13_packing_matches_gate_mode_aiter_receives(
    monkeypatch, path, gfx95, a8w4, a4w4, interleave, scale_dim
):
    pytest.importorskip("aiter.ops.shuffle")
    from aiter.ops.flydsl.moe_common import GateMode

    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization import mxfp4
    from sglang.srt.runtime_context import get_context, get_flags

    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    monkeypatch.setattr(mxfp4, "is_gfx95_supported", lambda: gfx95)
    _set_situ_env(monkeypatch, a8w4, a4w4)
    config = _situ_config()
    checkpoint = _checkpoint()
    runner, captured = _capture_fused_moe(monkeypatch, gfx95, config)

    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.AITER, a2a_backend=MoeA2ABackend.NONE
        ),
    ):
        if path == "native":
            layer, quant_method, apply, spy = _native_layer(monkeypatch, config)
        else:
            layer, quant_method, apply, spy = _quark_layer(monkeypatch, config, gfx95)
        _load_checkpoint(layer, checkpoint)
        quant_method.process_weights_after_loading(layer)
        quant_method.moe_runner_config = config
        quant_method.runner = runner
        layer.dispatcher = SimpleNamespace(expert_mask_gpu=None)
        topk_output = StandardTopKOutput(
            topk_weights=torch.ones(1, 1),
            topk_ids=torch.zeros(1, 1, dtype=torch.int32),
            router_logits=None,
        )
        apply(
            layer,
            StandardDispatchOutput(
                hidden_states=torch.zeros(1, _HIDDEN, dtype=torch.bfloat16),
                hidden_states_scale=None,
                topk_output=topk_output,
            ),
        )

    gate_mode = GateMode.INTERLEAVE if interleave else GateMode.SEPARATED
    assert captured["gate_mode"] == gate_mode.value
    assert spy.interleaved("w13", "weight") == [interleave]
    assert spy.interleaved("w13", "scale") == [interleave]
    assert spy.interleaved("w2", "weight") == [False]
    assert spy.interleaved("w2", "scale") == [False]
    assert captured["w1"].is_shuffled and captured["w2"].is_shuffled
    assert captured["w1_scale"].dim() == scale_dim
    # The bytes AITER receives against its own preshuffle for the gate_mode it
    # receives; the two gate_modes' layouts differ.
    w13, w13_scale = _aiter_w13(
        checkpoint["w13_weight"],
        checkpoint["w13_weight_scale"],
        captured["gate_mode"] == GateMode.INTERLEAVE.value,
    )
    misread, _ = _aiter_w13(
        checkpoint["w13_weight"],
        checkpoint["w13_weight_scale"],
        captured["gate_mode"] != GateMode.INTERLEAVE.value,
    )
    assert not torch.equal(w13, misread)
    assert torch.equal(captured["w1"].view(torch.uint8), w13)
    assert torch.equal(captured["w1_scale"].reshape(w13_scale.shape), w13_scale)


@pytest.mark.parametrize("path", ["native", "quark"])
def test_presharded_cache_is_reused_only_for_the_same_situ_layout(
    monkeypatch, tmp_path, path
):
    """A presharded cache packed for one SiTU mode must not load under another;
    the same mode must load from it without reading the checkpoint again."""
    pytest.importorskip("aiter.ops.shuffle")
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization import mxfp4
    from sglang.srt.model_loader import loader as loader_module
    from sglang.srt.runtime_context import get_context, get_flags

    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    monkeypatch.setattr(mxfp4, "is_gfx95_supported", lambda: True)
    checkpoint = _checkpoint()
    checkpoint_reads = []

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            build = (
                _native_layer
                if path == "native"
                else lambda *args: _quark_layer(*args, gfx95=True)
            )
            self.experts, self.experts.quant_method, _, _ = build(
                monkeypatch, _situ_config()
            )

        def load_weights(self, weights):
            checkpoint_reads.append(path)
            _load_checkpoint(self.experts, dict(weights))

    class _Loader(loader_module.PreshardedModelLoader):
        def model_quant_config(self, model_config):
            return None

        def _get_all_weights(self, model_config, model):
            return iter(checkpoint.items())

    monkeypatch.setattr(loader_module, "_initialize_model", lambda *args: _Model())
    model_config = SimpleNamespace(
        model_path=str(tmp_path),
        quantization="compressed-tensors" if path == "native" else "quark",
        dtype=torch.bfloat16,
        is_draft_model=False,
        hf_text_config=SimpleNamespace(hidden_act="situ"),
    )

    def load():
        loader = _Loader(LoadConfig(load_format="presharded"))
        return loader.load_model(
            model_config=model_config, device_config=DeviceConfig("cpu")
        ).experts

    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.AITER, a2a_backend=MoeA2ABackend.NONE
        ),
    ):
        # A8W4, then A16W4 and A4W4, all against the same cache root.
        for a8w4, a4w4, interleave in (
            ("1", None, True),
            (None, None, False),
            (None, "1", False),
        ):
            _set_situ_env(monkeypatch, a8w4, a4w4)
            w13, w13_scale = _aiter_w13(
                checkpoint["w13_weight"], checkpoint["w13_weight_scale"], interleave
            )
            for expected_reads in (1, 0):
                checkpoint_reads.clear()
                layer = load()
                assert len(checkpoint_reads) == expected_reads
                assert torch.equal(layer.w13_weight.view(torch.uint8), w13)
                assert torch.equal(
                    layer.w13_weight_scale.reshape(w13_scale.shape), w13_scale
                )


@pytest.mark.parametrize(
    ("value", "expected", "warns"),
    [
        (None, False, False),
        ("0", False, False),
        ("1", True, False),
        ("true", False, True),
    ],
)
def test_aiter_env_flag_warns_on_values_aiter_ignores(
    monkeypatch, value, expected, warns
):
    from sglang.srt.layers.quantization import mxfp4

    warnings = []
    monkeypatch.setattr(mxfp4, "print_warning_once", warnings.append)
    _set_situ_env(monkeypatch, value, None)

    assert mxfp4._aiter_env_flag("AITER_SITUV2_A8W4") is expected
    assert bool(warnings) is warns


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
