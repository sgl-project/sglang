"""Quark Inkling-2 support on CPU: export acceptance and refusal, loading of the packed
experts (EP sharding included), the model built from a config.json, and the gfx950
check of ROCm."""

import copy
import json
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load, save
from torch import nn

from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.srt.models.inkling_common import inkling2_quark as quark
from sglang.srt.models.inkling_common.inkling2_quark import Inkling2QuarkLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

VARIANTS = ("UINT4-AWQ", "MXFP4-RTN")
EXPERT_FORMAT = {v: "uint4_awq" if v.startswith("UINT4") else "mxfp4" for v in VARIANTS}
EXPERT_FORMAT["MXFP4-MXFP8"] = "mxfp4_a8"  # W4A8: MXFP4 weights, MXFP8 activations
# the native release's MXFP8 experts, which an export may keep (with_mxfp8_layers)
MXFP8_LAYERS = (20, 21, 22, 23)
HIP_EXPERTS = "sglang.kernels.ops.moe.inkling2_experts_hip"
BF16, F32, U8, I32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
E4M3 = torch.float8_e4m3fn


def _weight_spec(dtype, group_size, **extra):
    return dict(
        dtype=dtype, qscheme="per_group", group_size=group_size, ch_axis=-1, **extra
    )


def quantization_config(variant: str) -> dict:
    """The quantization_config of the config.json of an export, the keys the loader reads
    plus the exclude list."""
    uint4 = variant.startswith("UINT4")
    mxfp4 = _weight_spec("fp4", 32, scale_format="e8m0", is_dynamic=False)
    activations = dict(mxfp4, is_dynamic=True)
    if EXPERT_FORMAT[variant] == "mxfp4_a8":
        activations["dtype"] = "fp8_e4m3"
    exclude = [
        "model.llm.unembed",
        "model.llm.layers.*.mlp.gate",
        "model.llm.layers.*.attn.*",
        "model.visual*",
        "mtp*",
    ]
    return dict(
        exclude=exclude,
        export=dict(
            kv_cache_group=[], pack_method="reorder", weight_format="real_quantized"
        ),
        global_quant_config=dict(
            input_tensors=None if uint4 else activations,
            weight=_weight_spec("uint4", 128, symmetric=False) if uint4 else mxfp4,
        ),
        layer_quant_config={},
        quant_method="quark",
    )


def with_mxfp8_layers(config, layers=MXFP8_LAYERS):
    """``config`` with the experts of ``layers`` in MXFP8, as the native release has them,
    one layer_quant_config entry each."""
    mxfp8 = _weight_spec("fp8_e4m3", 32, scale_format="e8m0", is_dynamic=False)
    experts = {
        f"model.llm.layers.{n}.mlp.experts": dict(
            weight=dict(mxfp8), input_tensors=dict(mxfp8, is_dynamic=True)
        )
        for n in layers
    }
    return {**config, "layer_quant_config": {**config["layer_quant_config"], **experts}}


def _layout(config) -> Inkling2QuarkLayout:
    generic = QuarkConfig.from_config({**config, "packed_modules_mapping": {}})
    return Inkling2QuarkLayout(generic)


MINI_CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": {  # Inkling-2-Mini; every other field takes the config's default
        "model_type": "inkling2_loop_text",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "num_attention_heads": 24,
        "intermediate_size": 1152,
        "n_routed_experts": 128,
        "log_scaling_n_floor": 8192,
        "unpadded_vocab_size": 200058,
        "sliding_window_size": 1024,
        "local_layer_ids": [i for i in range(24) if i % 6 != 5],
        "loop_config": dict(
            core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False
        ),
    },
    "vision_config": {"model_type": "inkling2_vision", "text_hidden_size": 2304},
    "mtp_config": dict(
        hidden_size=2304,
        num_hidden_layers=3,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=9216,
        max_position_embeddings=1048576,
        q_bias=False,
        o_bias=False,
        rms_norm_eps=1e-06,
        rope_theta=1e6,
        local_layer_ids=[0, 2],
        sliding_window_size=1024,
        block_size=8,
        markov_rank=256,
        markov_head_type="rnn_hidden",
        target_layer_ids=[5, 23, 41, 48],
    ),  # fmt: skip
}


@pytest.fixture(scope="module", autouse=True)
def _published_context():
    from sglang.srt.runtime_context import reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()


def _set(*path_and_value):
    *path, value = path_and_value

    def edit(config):
        for key in path[:-1]:
            config = config[key]
        config[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    "variant,edit,error",
    [
        ("UINT4-AWQ", _set("global_quant_config", "weight", "dtype", "int8"), "uint4 .pack_method reorder. or fp4"),
        ("UINT4-AWQ", _set("export", "pack_method", "order"), "pack_method reorder"),
    ],
)  # fmt: skip
def test_unsupported_configs_are_refused_with_one_clear_error(variant, edit, error):
    config = copy.deepcopy(quantization_config(variant))
    edit(config)
    with pytest.raises(ValueError, match=error):
        _layout(config)


FP8_ACTIVATIONS = dict(dtype="fp8_e4m3", qscheme="per_tensor", is_dynamic=True)


@pytest.mark.parametrize(
    "variant,edit,error",
    [
        ("MXFP4-RTN", _set("global_quant_config", "input_tensors", FP8_ACTIVATIONS), "W4A4 MXFP4"),
        ("MXFP4-RTN", _set("global_quant_config", "input_tensors", None), "W4A4 MXFP4"),
        ("UINT4-AWQ", _set("global_quant_config", "input_tensors", FP8_ACTIVATIONS), "W4A16"),
        ("MXFP4-MXFP8", _set("global_quant_config", "input_tensors", "is_dynamic", False), "W4A8 MXFP4-MXFP8"),
        ("MXFP4-MXFP8", _set("global_quant_config", "input_tensors", "group_size", 16), "W4A8 MXFP4-MXFP8"),
        ("MXFP4-MXFP8", _set("global_quant_config", "input_tensors", "scale_format", None), "W4A8 MXFP4-MXFP8"),
        ("MXFP4-MXFP8", _set("global_quant_config", "input_tensors", "dtype", "fp8_e5m2"), "W4A8 MXFP4-MXFP8"),
        ("MXFP4-MXFP8", _set("global_quant_config", "input_tensors", "dtype", "fp6_e2m3"), "W4A8 MXFP4-MXFP8"),
    ],
)  # fmt: skip
def test_unsupported_activation_schemes_are_refused(variant, edit, error):
    config = copy.deepcopy(quantization_config(variant))
    edit(config)
    with pytest.raises(ValueError, match=error):
        _layout(config)


@pytest.mark.parametrize("variant", ("UINT4-AWQ", "MXFP4-RTN", "MXFP4-MXFP8"))
def test_supported_activation_schemes_are_accepted(variant):
    assert _layout_of(variant).expert_format == EXPERT_FORMAT[variant]


def test_deterministic_inference_is_refused_for_mxfp4_only(monkeypatch):
    monkeypatch.setattr(
        quark,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        ),
    )
    with pytest.raises(ValueError, match="enable-deterministic-inference"):
        _experts(monkeypatch, "MXFP4-RTN")
    with pytest.raises(ValueError, match="enable-deterministic-inference"):
        _experts(monkeypatch, "MXFP4-MXFP8")
    assert _experts(monkeypatch, "UINT4-AWQ").expert_format == "uint4_awq"


@pytest.mark.parametrize(
    "config,lines",
    [
        (quantization_config("UINT4-AWQ"), [f"format=uint4_awq kernel={HIP_EXPERTS}"]),
        (quantization_config("MXFP4-RTN"), ["format=mxfp4 kernel=aiter.fused_moe"]),
        (with_mxfp8_layers(quantization_config("MXFP4-RTN")), [
            "format=mxfp4 kernel=aiter.fused_moe",
            f"format=mxfp8 layers=20,21,22,23 kernel={HIP_EXPERTS}",
        ]),
        (with_mxfp8_layers(quantization_config("MXFP4-MXFP8")), [
            "format=mxfp4_a8 kernel=aiter.fused_moe(quant_dtype_a=fp8,gate_mode=interleave)",
            f"format=mxfp8 layers=20,21,22,23 kernel={HIP_EXPERTS}",
        ]),
    ],
    ids=["uint4", "mxfp4", "mxfp4-mxfp8-layers", "w4a8-mxfp8-layers"],
)  # fmt: skip
def test_the_log_names_each_expert_format_and_its_kernel(caplog, config, lines):
    with caplog.at_level(logging.INFO):
        _layout(config)
    prefix = "Inkling2 Quark experts: "
    assert [m.removeprefix(prefix) for m in caplog.messages if prefix in m] == lines


def test_mxfp8_expert_layers_are_read_from_layer_quant_config():
    layout = _layout(with_mxfp8_layers(quantization_config("MXFP4-RTN")))
    assert layout.expert_format == "mxfp4"
    assert layout.mxfp8_weights == {
        f"model.llm.layers.{n}.mlp.experts.{leaf}"
        for n in MXFP8_LAYERS
        for leaf in ("w13_weight", "w2_weight")
    }
    assert layout.quantizes_input("model.llm.layers.20.mlp.experts.w2_weight")
    assert not layout.quantizes_input("model.llm.layers.19.mlp.experts.w2_weight")


def _mxfp8_entry(*path_and_value):
    return _set(
        "layer_quant_config", "model.llm.layers.21.mlp.experts", *path_and_value
    )


@pytest.mark.parametrize(
    "variant,edit",
    [
        ("MXFP4-RTN", _mxfp8_entry("weight", "dtype", "fp4")),
        ("MXFP4-RTN", _mxfp8_entry("weight", "group_size", 16)),
        ("MXFP4-RTN", _mxfp8_entry("weight", "is_dynamic", True)),
        ("MXFP4-RTN", _mxfp8_entry("input_tensors", None)),
        ("MXFP4-RTN", _mxfp8_entry("input_tensors", "is_dynamic", False)),
        ("MXFP4-RTN", _mxfp8_entry("input_tensors", "dtype", "fp4")),
        # per-layer keys only, as Quark writes them
        ("MXFP4-RTN", lambda config: config["layer_quant_config"].update(
            {"model.llm.layers.2*.mlp.experts": config["layer_quant_config"].pop(
                "model.llm.layers.21.mlp.experts")})),
        # next to UINT4 experts
        ("UINT4-AWQ", lambda config: None),
    ],
)  # fmt: skip
def test_other_per_layer_expert_specs_are_refused(variant, edit):
    config = copy.deepcopy(with_mxfp8_layers(quantization_config(variant)))
    edit(config)
    with pytest.raises(ValueError, match="next to fp4 experts;"):
        _layout(config)


@pytest.mark.parametrize("variant", ("UINT4-AWQ", "MXFP4-RTN", "MXFP4-MXFP8"))
def test_quantized_non_expert_linears_are_refused(variant):
    """Only the routed experts are served quantized: an export that gives another
    linear (here the router) its own layer_quant_config spec is refused."""
    config = copy.deepcopy(quantization_config(variant))
    spec = copy.deepcopy(config["global_quant_config"])
    config["layer_quant_config"]["model.llm.layers.*.mlp.gate"] = spec
    with pytest.raises(ValueError, match="quantize the routed experts only"):
        _layout(config)


NATIVE_QUANTIZATION = {"quant_method": "modelopt", "quant_algo": "NVFP4"}


@pytest.mark.parametrize(
    "quantization,off_gfx950",
    [
        ({}, False),
        (NATIVE_QUANTIZATION, False),
        (quantization_config("UINT4-AWQ"), True),
        (quantization_config("MXFP4-RTN"), False),
        (with_mxfp8_layers(quantization_config("MXFP4-MXFP8")), False),
    ],
    ids=["bf16", "native", "uint4", "mxfp4", "w4a8"],
)
def test_rocm_needs_gfx950_unless_the_experts_are_uint4(
    monkeypatch, quantization, off_gfx950
):
    """MX dtypes (and the native kernels) need gfx950; UINT4 Quark experts run on any
    gfx. Runs the server-argument override with the checkpoint's quantization."""
    from sglang.srt.arg_groups.model_overrides import inkling
    from sglang.srt.runtime_context import override_platform
    from sglang.srt.server_args import ServerArgs

    model_config = SimpleNamespace(hf_quant_config=quantization)
    monkeypatch.setattr(inkling, "model_config_of", lambda server_args: model_config)
    args = ServerArgs(model_path="dummy", device="cpu")
    hf_config = SimpleNamespace(architectures=MINI_CONFIG["architectures"])
    for gfx95 in (True, False):
        facts = dict(is_cuda=False, is_hip=True, is_gfx95=gfx95, is_sm120=False)
        with override_platform(**facts):
            if gfx95 or off_gfx950:
                inkling._inkling_overrides(args, hf_config)
            else:
                with pytest.raises(ValueError, match="requires gfx950"):
                    inkling._inkling_overrides(args, hf_config)


EXPERTS, HIDDEN, INTERMEDIATE = 4, 256, 128
EXPERT_PREFIX = "model.llm.layers.0.mlp.experts."


def _config():
    return SimpleNamespace(
        intermediate_size=INTERMEDIATE,
        hidden_size=HIDDEN,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        num_experts_per_tok=2,
        route_scale=8.0,
        n_routed_experts=EXPERTS,
        use_gate_bias=True,
    )


def _parallel(tp_size=1, ep_size=1, ep_rank=0, group=None):
    return lambda: SimpleNamespace(
        moe_tp_rank=0,
        moe_tp_size=tp_size,
        moe_ep_rank=ep_rank,
        moe_ep_size=ep_size,
        moe_dp_size=1,
        moe_ep_group=group
        or SimpleNamespace(world_size=ep_size, rank_in_group=ep_rank),
    )


def _layout_of(variant):
    return _layout(quantization_config(variant))


def _experts(monkeypatch, variant="MXFP4-RTN", *, tp_size=1, ep_size=1, ep_rank=0):
    monkeypatch.setattr(quark, "get_parallel", _parallel(tp_size, ep_size, ep_rank))
    return quark.Inkling2QuarkExperts(
        _config(), EXPERTS, EXPERT_PREFIX, _layout_of(variant)
    )


def _target(monkeypatch, variant="MXFP4-RTN", *, ep_size=1, ep_rank=0):
    """The model, assembled with __new__ around one layer of experts (as test_inkling2.py)."""
    monkeypatch.setattr(quark, "get_parallel", _parallel(1, ep_size, ep_rank))
    layout = _layout_of(variant)
    target = Inkling2ForConditionalGeneration.__new__(Inkling2ForConditionalGeneration)
    nn.Module.__init__(target)
    target.visual, target.quant_config = None, layout
    target.llm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    target.llm.layers = nn.ModuleList([layer])
    layer.mlp.experts = quark.Inkling2QuarkExperts(
        _config(), EXPERTS, EXPERT_PREFIX, layout
    )
    return target


def _export(variant, scale_dtype=BF16):
    """The expert tensors of one layer of a tiny export: random packed bytes, with the
    names, shapes and dtypes of the checkpoint."""
    h, i, e = HIDDEN, INTERMEDIATE, EXPERTS
    if EXPERT_FORMAT[variant] != "uint4_awq":
        shapes = {
            "w13_weight": ((e, 2 * i, h // 2), U8),
            "w13_weight_scale": ((e, 2 * i, h // 32), U8),
            "w2_weight": ((e, h, i // 2), U8),
            "w2_weight_scale": ((e, h, i // 32), U8),
        }
    else:
        shapes = {
            "w13_weight": ((e, h, 2 * i // 8), I32),
            "w13_weight_scale": ((e, h // 128, 2 * i), scale_dtype),
            "w13_weight_zero_point": ((e, h // 128, 2 * i // 8), I32),
            "w2_weight": ((e, i, h // 8), I32),
            "w2_weight_scale": ((e, i // 128, h), scale_dtype),
            "w2_weight_zero_point": ((e, i // 128, h // 8), I32),
        }
    generator = torch.Generator().manual_seed(0)
    return {
        EXPERT_PREFIX + name: torch.randint(
            0, 120, shape, dtype=torch.int32, generator=generator
        ).to(dtype)
        for name, (shape, dtype) in shapes.items()
    }


def _leaf(checkpoint_name):
    return checkpoint_name.rsplit(".", 1)[1].replace("_weight_scale", "_scale")


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize(
    "variant,scale_dtype",
    [
        ("MXFP4-RTN", BF16),
        ("MXFP4-MXFP8", BF16),
        ("UINT4-AWQ", BF16),
        ("UINT4-AWQ", F32),
    ],
    ids=["mxfp4", "w4a8", "uint4-bf16-scales", "uint4-f32-scales"],
)
def test_packed_experts_load_bitwise_without_dequantizing(
    monkeypatch, variant, scale_dtype, ep_size
):
    # through safetensors, as the checkpoint reader hands them over
    weights = list(load(save(_export(variant, scale_dtype))).items())
    for rank in range(ep_size):
        target = _target(monkeypatch, variant, ep_size=ep_size, ep_rank=rank)
        assert target.load_weights(weights) == set(dict(target.named_parameters()))
        experts = target.llm.layers[0].mlp.experts
        for name, value in weights:
            actual = getattr(experts, _leaf(name))
            expected = value.chunk(ep_size, dim=0)[rank]
            if name.endswith("_weight_scale") and EXPERT_FORMAT[variant] == "uint4_awq":
                expected = expected.to(F32)  # the one lossless upcast
            assert actual.dtype == expected.dtype
            assert torch.equal(actual.view(U8), expected.contiguous().view(U8)), name
        assert experts._identity is not None  # finalize_load ran


def _drop(name):
    return lambda tensors: tensors.pop(EXPERT_PREFIX + name)


def _cast(name, dtype):
    return lambda tensors: tensors.update(
        {EXPERT_PREFIX + name: tensors[EXPERT_PREFIX + name].to(dtype)}
    )


@pytest.mark.parametrize(
    "variant,edit,error",
    [
        ("MXFP4-RTN", _cast("w13_weight_scale", BF16), "would change checkpoint precision"),
        ("UINT4-AWQ", _drop("w13_weight_zero_point"), "Missing checkpoint tensors"),
    ],
)  # fmt: skip
def test_unloadable_experts_are_refused(monkeypatch, variant, edit, error):
    tensors = _export(variant)
    edit(tensors)
    with pytest.raises(ValueError, match=error):
        _target(monkeypatch, variant).load_weights(list(tensors.items()))


def test_moe_tensor_parallelism_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="need expert parallelism"):
        _experts(monkeypatch, tp_size=2)


def test_expert_parallel_sums_are_reduced_over_the_expert_group(monkeypatch):
    reduced = []
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_reduce=lambda x: reduced.append(x) or x * 4,
    )
    monkeypatch.setattr(
        quark, "get_parallel", _parallel(ep_size=2, ep_rank=1, group=group)
    )
    experts = quark.Inkling2QuarkExperts(
        _config(), EXPERTS, EXPERT_PREFIX, _layout_of("MXFP4-RTN")
    )
    experts.finalize_load()
    sums = torch.randn(5, HIDDEN, dtype=F32)
    assert torch.equal(experts.finish_forward(sums, True, BF16), (sums * 4).to(BF16))
    routed = experts.finish_forward(sums, False, BF16)
    # one all-reduce of the FP32 sums per call
    assert len(reduced) == 2 and all(t is sums for t in reduced)
    assert isinstance(routed, moe.RoutedOutput) and routed.top_k == 1
    assert routed.rows.dtype == F32 and torch.equal(routed.rows, sums * 4)
    assert routed.src2dst.dtype == I32
    assert torch.equal(routed.src2dst, torch.arange(5, dtype=I32))


def _mxfp8_export(prefix):
    """The native MXFP8 expert tensors of one layer: E4M3 weights (no NaN codes) and
    E8M0 scale bytes."""
    generator = torch.Generator().manual_seed(1)
    tensors = {}
    for name, (n, k) in (
        ("w13", (2 * INTERMEDIATE, HIDDEN)),
        ("w2", (HIDDEN, INTERMEDIATE)),
    ):
        shape = (EXPERTS, n, k)
        tensors[f"{prefix}{name}_weight"] = torch.randint(
            0, 0x7F, shape, generator=generator, dtype=U8
        ).view(E4M3)
        tensors[f"{prefix}{name}_weight_scale"] = torch.randint(
            100, 140, (EXPERTS, n, k // 32), generator=generator, dtype=U8
        )
    return tensors


@pytest.mark.parametrize("variant", ("MXFP4-RTN", "MXFP4-MXFP8"))
def test_mxfp8_layers_load_bitwise_next_to_quark_experts(monkeypatch, variant):
    """Layer 0 holds Quark experts and layer 1 the native MXFP8 ones, built as
    Inkling2MoE builds them; each tensor lands bitwise in its layer, and 4-bit tensors
    under the MXFP8 layer's names are refused."""
    for module in (quark, moe):
        monkeypatch.setattr(module, "get_parallel", _parallel())
    layout = _layout(with_mxfp8_layers(quantization_config(variant), layers=(1,)))
    target = Inkling2ForConditionalGeneration.__new__(Inkling2ForConditionalGeneration)
    nn.Module.__init__(target)
    target.visual, target.quant_config = None, layout
    target.llm = nn.Module()
    target.llm.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for number, layer in enumerate(target.llm.layers):
        layer.mlp = nn.Module()
        layer.mlp.experts = layout.experts_class(
            _config(), EXPERTS, f"model.llm.layers.{number}.mlp.experts.", layout
        )
    native = target.llm.layers[1].mlp.experts
    assert type(target.llm.layers[0].mlp.experts) is quark.Inkling2QuarkExperts
    assert type(native) is moe.Inkling2Experts
    assert native.quantize_w13 and native.quantize_w2
    tensors = {**_export(variant), **_mxfp8_export("model.llm.layers.1.mlp.experts.")}
    weights = list(load(save(tensors)).items())  # through safetensors
    assert target.load_weights(weights) == set(dict(target.named_parameters()))
    for name, value in weights:
        layer = target.llm.layers[int(name.split(".")[3])]
        actual = getattr(layer.mlp.experts, _leaf(name))
        assert actual.dtype == value.dtype
        assert torch.equal(actual.view(U8), value.view(U8)), name
    four_bit = {k.replace(".0.", ".1."): v for k, v in _export(variant).items()}
    with pytest.raises(ValueError, match="would change checkpoint precision"):
        target.load_weights(list({**tensors, **four_bit}.items()))


@pytest.mark.parametrize(
    "variant,mxfp8_layers",
    [pytest.param(v, (), id=v) for v in VARIANTS]
    + [
        pytest.param(v, MXFP8_LAYERS, id=f"{v}+MXFP8")
        for v in ("MXFP4-RTN", "MXFP4-MXFP8")
    ],
)
def test_config_json_to_layout_to_the_real_model(tmp_path, variant, mxfp8_layers):
    """config.json of an export -> generic Quark config -> layout -> the model on the
    meta device, with the packed experts in every layer (the native ones in the MXFP8
    layers)."""
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader.weight_utils import get_quant_config
    from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration
    from sglang.test.parallel_groups import parallel_scope

    quantization = with_mxfp8_layers(quantization_config(variant), mxfp8_layers)
    config = {**MINI_CONFIG, "quantization_config": quantization}
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_config = ModelConfig(str(tmp_path), trust_remote_code=False)
    assert model_config.quantization == "quark"
    generic = get_quant_config(model_config, LoadConfig(), packed_modules_mapping={})
    pipeline = SimpleNamespace(world_size=1, rank_in_group=0)
    with parallel_scope(pp_group=pipeline), torch.device("meta"):
        with set_default_torch_dtype(BF16):
            model = Inkling2LoopForConditionalGeneration(
                model_config.hf_config, generic
            )
    layout = model.quant_config
    assert isinstance(layout, Inkling2QuarkLayout)
    assert layout.expert_format == EXPERT_FORMAT[variant]
    assert model.llm.logits_processor.use_fp32_lm_head
    assert len(model.llm.layers) == 24
    for number, layer in enumerate(model.llm.layers):
        # 128 experts, hidden 2304, intermediate 1152
        w13 = layer.mlp.experts.w13_weight
        if number in mxfp8_layers:
            assert type(layer.mlp.experts) is moe.Inkling2Experts
            assert (w13.shape, w13.dtype) == ((128, 2304, 2304), E4M3)
            assert layer.mlp.experts.w13_scale.shape == (128, 2304, 72)
            continue
        assert isinstance(layer.mlp.experts, quark.Inkling2QuarkExperts)
        assert (w13.shape, w13.dtype) == (
            ((128, 2304, 1152), U8)
            if EXPERT_FORMAT[variant] != "uint4_awq"
            else ((128, 2304, 288), I32)
        )
        assert layer.attn.kvqr.weight.dtype == BF16
        assert layer.attn.wo_ud.weight.dtype == BF16


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
