"""Quark Inkling-2 support on CPU: export acceptance and refusal, loading of the packed
experts (EP sharding included), FP8 attention, and the model built from a config.json."""

import copy
import functools
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load, save
from torch import nn

from sglang.srt.layers.quantization.quark.quark import QuarkConfig, QuarkLinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.srt.models.inkling_common import inkling2_quark as quark
from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources
from sglang.srt.models.inkling_common.inkling2_quark import Inkling2QuarkLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

VARIANTS = ("UINT4-AWQ", "MXFP4-RTN", "UINT4-AWQ-AttnFP8", "MXFP4-RTN-AttnFP8")
EXPERT_FORMAT = {v: "uint4_awq" if v.startswith("UINT4") else "mxfp4" for v in VARIANTS}
EXPERT_FORMAT["MXFP4-MXFP8"] = "mxfp4_a8"  # W4A8: MXFP4 weights, MXFP8 activations
# the native release's MXFP8 experts, which an export may keep (with_mxfp8_layers)
MXFP8_LAYERS = (20, 21, 22, 23)
HIP_EXPERTS = "sglang.kernels.ops.moe.inkling2_experts_hip"
ATTENTION_FP8_LINEARS = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn")
BF16, F32, U8, I32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
E4M3 = torch.float8_e4m3fn


def has_fp8_attention(variant):
    return variant.endswith("AttnFP8")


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
    fp8 = dict(
        weight=dict(dtype="fp8_e4m3", qscheme="per_channel", ch_axis=0, symmetric=True),
        input_tensors=dict(
            dtype="fp8_e4m3", qscheme="per_channel", per_token=True, is_dynamic=True
        ),
    )
    exclude = [
        "model.llm.unembed",
        "model.llm.layers.*.mlp.gate",
        "model.llm.layers.*.attn.attn_sink_proj",
        "model.llm.layers.*.attn.wr_du",
        "model.visual*",
        "mtp*",
    ]
    if not has_fp8_attention(variant):
        exclude.append("model.llm.layers.*.attn.*")
    return dict(
        exclude=exclude,
        export=dict(
            kv_cache_group=[], pack_method="reorder", weight_format="real_quantized"
        ),
        global_quant_config=dict(
            input_tensors=None if uint4 else activations,
            weight=_weight_spec("uint4", 128, symmetric=False) if uint4 else mxfp4,
        ),
        layer_quant_config=(
            {f"model.llm.layers.*.attn.{n}": fp8 for n in ATTENTION_FP8_LINEARS}
            if has_fp8_attention(variant)
            else {}
        ),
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


@functools.cache
def mini_text_config():
    from sglang.srt.configs.model_config import ModelConfig

    with tempfile.TemporaryDirectory() as path:
        Path(path, "config.json").write_text(json.dumps(MINI_CONFIG))
        return ModelConfig(path, trust_remote_code=False).hf_config.text_config


def mini_layout(variant: str):
    return _layout(quantization_config(variant))


def real_attention(config, quant_config, layer_id, tp=1, rank=0, device="cpu"):
    """Inkling2Attention of a layer on one attention-TP rank (needs a published context)."""
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common.inkling2_attn import Inkling2Attention
    from sglang.test.parallel_groups import parallel_scope

    ranks = dict(tp_rank=rank, attn_tp_rank=rank, moe_ep_rank=rank)
    sizes = dict(tp_size=tp, attn_tp_size=tp, moe_ep_size=tp)
    with parallel_scope(**ranks, **sizes), torch.device(device):
        with set_default_torch_dtype(torch.bfloat16):
            return Inkling2Attention(
                config,
                layer_id,
                layer_id in config.local_layer_ids,
                prefix=f"llm.layers.{layer_id}.attn",
                quant_config=quant_config,
            )


def real_attention_export(config, layout, layer_id, tp=1, rank=0, device="cpu"):
    """(attention, a model around it, the checkpoint tensors of its layer) of an AttnFP8
    export; the parameters other than the linears are zeros."""
    from torch import nn

    from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration

    attn = real_attention(config, layout, layer_id, tp, rank, device)
    base = f"model.llm.layers.{layer_id}.attn."
    order = ("wk_dv", "wv_dv", "wq_du", "wr_du", "gate_attn", "attn_sink_proj")
    sizes = dict(zip(order, attn.split_sizes), wo_ud=None)  # rows per rank
    generator = torch.Generator().manual_seed(layer_id)
    tensors = {}
    for name, rows in sizes.items():
        shape = (
            (config.hidden_size, config.num_attention_heads * config.head_dim)
            if rows is None
            else (rows * tp, config.hidden_size)
        )
        weight = (torch.randn(shape, generator=generator) * 0.02).to(BF16)
        if name in ATTENTION_FP8_LINEARS:
            weight = weight.to(E4M3)
            tensors[f"{base}{name}.weight_scale"] = (
                torch.rand(shape[0], generator=generator) * 1e-3 + 1e-4
            ).to(BF16)
        tensors[f"{base}{name}.weight"] = weight
    for name, p in attn.named_parameters():
        if not name.startswith(("kvqr", "wo_ud")):
            tensors[base + name] = torch.zeros(p.shape, dtype=p.dtype)
    target = Inkling2ForConditionalGeneration.__new__(Inkling2ForConditionalGeneration)
    nn.Module.__init__(target)
    target.visual, target.quant_config = None, layout
    target.llm = nn.Module()
    layers = [nn.Module() for _ in range(layer_id + 1)]
    layers[layer_id].attn = attn
    target.llm.layers = nn.ModuleList(layers)
    return attn, target, tensors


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
        (quantization_config("UINT4-AWQ-AttnFP8"), [f"format=uint4_awq kernel={HIP_EXPERTS} attention=fp8"]),
        (quantization_config("MXFP4-RTN"), ["format=mxfp4 kernel=aiter.fused_moe attention=bf16"]),
        (with_mxfp8_layers(quantization_config("MXFP4-RTN")), [
            "format=mxfp4 kernel=aiter.fused_moe attention=bf16",
            f"format=mxfp8 layers=20,21,22,23 kernel={HIP_EXPERTS}",
        ]),
        (with_mxfp8_layers(quantization_config("MXFP4-MXFP8")), [
            "format=mxfp4_a8 kernel=aiter.fused_moe(quant_dtype_a=fp8,gate_mode=interleave) attention=bf16",
            f"format=mxfp8 layers=20,21,22,23 kernel={HIP_EXPERTS}",
        ]),
    ],
    ids=["uint4-attnfp8", "mxfp4", "mxfp4-mxfp8-layers", "w4a8-mxfp8-layers"],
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
    with pytest.raises(ValueError, match="next to fp4 experts only"):
        _layout(config)


FP8_PROJECTIONS = ("wk_dv", "wv_dv", "wq_du", "gate_attn")  # kvqr.fp8, in shard order
BF16_PROJECTIONS = ("wr_du", "attn_sink_proj")  # kvqr.bf16, in shard order


@pytest.fixture(scope="module")
def text_config():
    return mini_text_config()


@pytest.fixture(scope="module", autouse=True)
def _published_context():
    from sglang.srt.runtime_context import reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()


@pytest.mark.parametrize("tp,rank", [(1, 0), (8, 7)])
def test_fp8_attention_tp_slices(text_config, tp, rank):
    layer_id = 5
    attn, target, tensors = real_attention_export(
        text_config, mini_layout("MXFP4-RTN-AttnFP8"), layer_id, tp, rank
    )
    loaded = target.load_weights(list(tensors.items()))
    assert loaded == set(dict(target.named_parameters()))
    prefix = f"model.llm.layers.{layer_id}.attn."

    def rows(names, suffix="weight"):  # this rank's rows of each column-parallel shard
        return torch.cat(
            [tensors[f"{prefix}{n}.{suffix}"].chunk(tp)[rank] for n in names]
        )

    fp8, bf16 = attn.kvqr["fp8"], attn.kvqr["bf16"]
    for module in (fp8, attn.wo_ud):  # the weight loaders match it by class name
        assert type(module.quant_method) is QuarkLinearMethod
    assert isinstance(bf16.quant_method, UnquantizedLinearMethod)
    assert torch.equal(fp8.weight.view(U8), rows(FP8_PROJECTIONS).view(U8))
    assert torch.equal(fp8.weight_scale, rows(FP8_PROJECTIONS, "weight_scale").to(F32))
    used = sum(tensors[f"{prefix}{n}.weight"].shape[0] // tp for n in BF16_PROJECTIONS)
    assert torch.equal(bf16.weight[:used].view(U8), rows(BF16_PROJECTIONS).view(U8))
    assert not bf16.weight[used:].any()  # the alignment rows after the sinks
    wo = tensors[f"{prefix}wo_ud.weight"].chunk(tp, dim=1)[rank]  # row-parallel
    assert torch.equal(attn.wo_ud.weight.view(U8), wo.view(U8))
    scale = tensors[f"{prefix}wo_ud.weight_scale"].to(F32)
    assert torch.equal(attn.wo_ud.weight_scale, scale)


@pytest.mark.parametrize(
    "dropped,message",
    [
        ("gate_attn.weight_scale", r"attn\.kvqr\.fp8\.weight_scale shards \[3\]"),
        ("attn_sink_proj.weight", r"attn\.kvqr\.bf16\.weight shards \[1\]"),
        ("wo_ud.weight_scale", r"attn\.wo_ud\.weight_scale"),
    ],
)
def test_fp8_attention_missing_shard(text_config, dropped, message):
    _, target, tensors = real_attention_export(
        text_config, mini_layout("MXFP4-RTN-AttnFP8"), 0
    )
    del tensors[f"model.llm.layers.0.attn.{dropped}"]
    with pytest.raises(ValueError, match="Missing checkpoint tensors") as error:
        target.load_weights(list(tensors.items()))
    assert re.search(message, str(error.value))


def test_fp8_qkvr_output_layout(text_config):
    """q, k, v, r, gate and the sinks come out as from one merged BF16 projection, which
    the prologue kernels read. The GEMMs are replaced by a projection whose column c of
    row i is 1000 * i + c."""
    attn = real_attention(text_config, mini_layout("MXFP4-RTN-AttnFP8"), 5, 8)
    sizes, hidden = attn.split_sizes, text_config.hidden_size
    total, ends = sum(sizes), torch.tensor(sizes).cumsum(0).tolist()
    columns = torch.arange(total)
    fp8_columns = torch.cat([columns[: ends[2]], columns[ends[3] : ends[4]]])
    bf16_columns = torch.cat([columns[ends[2] : ends[3]], columns[ends[4] :]])

    def merged(x):
        return x[:, :1] * 1000 + columns.to(x.dtype)

    def by_name(x):  # the merged pieces as q, k, v, r, gate, sinks
        k, v, q, *rest = merged(x).split(sizes, -1)
        return q, k, v, *rest

    attn.kvqr["fp8"].forward = lambda x: (merged(x)[:, fp8_columns], None)
    attn.kvqr["bf16"].forward = lambda x: (merged(x)[:, bf16_columns], None)

    def rows(first, count=3):
        return torch.arange(first, first + count, dtype=F32)[:, None].expand(-1, hidden)

    x, y, z = rows(0), rows(10), rows(20)
    pieces = attn._project_qkvr(x)
    assert len(pieces) == 6
    for piece, expected in zip(pieces, by_name(x)):
        assert piece.stride() == (total, 1) and torch.equal(piece, expected)
    q, k, v, r, gate, sinks = attn._project_sources(AttentionSources(x, y, z))
    # k comes from the second source, v from the third, the rest from the first
    expected = [by_name(s) for s in (x, y, z)]
    for got, want in zip(
        (q, k, v, r, gate, sinks),
        (expected[0][0], expected[1][1], expected[2][2], *expected[0][3:6]),
    ):
        assert torch.equal(got, want)
    assert len({t.stride() for t in (q, k, v, r)}) == 1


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
        if has_fp8_attention(variant):
            assert layer.attn.kvqr["fp8"].weight.dtype == E4M3
            assert layer.attn.kvqr["bf16"].weight.dtype == BF16
            assert layer.attn.wo_ud.weight.dtype == E4M3
        else:
            assert layer.attn.kvqr.weight.dtype == BF16
            assert layer.attn.wo_ud.weight.dtype == BF16


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
