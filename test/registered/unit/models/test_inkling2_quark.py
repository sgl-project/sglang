"""Quark Inkling-2 support on CPU: export acceptance and refusal, loading of the packed
experts (EP sharding included), FP8 attention, and the model built from a config.json."""

import copy
import functools
import json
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
            input_tensors=None if uint4 else dict(mxfp4, is_dynamic=True),
            weight=_weight_spec("uint4", 128, symmetric=False) if uint4 else mxfp4,
        ),
        layer_quant_config=(
            {f"model.llm.layers.*.attn.{n}": fp8 for n in ATTENTION_FP8_LINEARS}
            if has_fp8_attention(variant)
            else {}
        ),
        quant_method="quark",
    )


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
    if EXPERT_FORMAT[variant] == "mxfp4":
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
    [("MXFP4-RTN", BF16), ("UINT4-AWQ", BF16), ("UINT4-AWQ", F32)],
    ids=["mxfp4", "uint4-bf16-scales", "uint4-f32-scales"],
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


@pytest.mark.parametrize("variant", ["MXFP4-RTN", "UINT4-AWQ"])
def test_moe_forward_routes_unquantized_input(monkeypatch, variant):
    """The Quark layout builds the Quark experts and routes the unquantized input to
    the kernels of its format; native expert code is never reached (a native config
    would reach it, so it raises)."""
    monkeypatch.setattr(moe, "get_parallel", _parallel())
    monkeypatch.setattr(quark, "get_parallel", _parallel())
    layer = moe.Inkling2MoE(_config(), 0, "llm.layers.0.mlp", _layout_of(variant))
    experts = layer.experts
    assert type(experts) is quark.Inkling2QuarkExperts
    other = "uint4_awq" if experts.expert_format == "mxfp4" else "mxfp4"
    calls, routed = [], []

    def forward_experts(x, weights, ids, combine):
        calls.append((experts, x, weights, ids, combine))
        return f"kernel output, combine={combine}"

    def route(x):
        routed.append(x)
        return "weights", "ids"

    def wrong_format(*args):
        raise AssertionError("dispatched to the kernels of the other format")

    monkeypatch.setattr(
        experts,
        f"_forward_{experts.expert_format.removesuffix('_awq')}",
        forward_experts,
    )
    monkeypatch.setattr(experts, f"_forward_{other.removesuffix('_awq')}", wrong_format)
    monkeypatch.setattr(layer.gate, "forward", route)
    x = torch.randn(3, HIDDEN)
    for combine in (True, False):
        assert layer(x, combine=combine) == f"kernel output, combine={combine}"
        assert routed[-1] is x
        module, seen_x, *rest = calls[-1]
        assert module is experts and seen_x is x and rest == ["weights", "ids", combine]
    # a prefill step on this rank reads every input row
    assert layer.local_input_rows(4096, combine=True) is None
    _target(monkeypatch, variant).load_weights(list(_export(variant).items()))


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


@pytest.mark.parametrize("variant", VARIANTS)
def test_config_json_to_layout_to_the_real_model(tmp_path, variant):
    """config.json of an export -> generic Quark config -> layout -> the model on the
    meta device, with the packed experts in every layer."""
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader.weight_utils import get_quant_config
    from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration
    from sglang.test.parallel_groups import parallel_scope

    config = {**MINI_CONFIG, "quantization_config": quantization_config(variant)}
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
    for layer in model.llm.layers:
        assert isinstance(layer.mlp.experts, quark.Inkling2QuarkExperts)
        w13 = (
            layer.mlp.experts.w13_weight
        )  # 128 experts, hidden 2304, intermediate 1152
        assert (w13.shape, w13.dtype) == (
            ((128, 2304, 1152), U8)
            if EXPERT_FORMAT[variant] == "mxfp4"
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
