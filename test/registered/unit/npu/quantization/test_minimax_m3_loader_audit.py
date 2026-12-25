"""Audit the real MiniMax VL loader with generated checkpoint keys.

Recording CPU parameters observe every route; no checkpoint or key manifest is read.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=8, suite="extra-a-test-npu")

torch = pytest.importorskip("torch", reason="requires CPU tensor support")
from torch.nn import Parameter  # noqa: E402

# Initialize the quantization registry before importing its NPU implementation.
import sglang.srt.layers.quantization  # noqa: E402,F401  # isort: skip
from sglang.srt.hardware_backend.npu.quantization import (  # noqa: E402
    linear_method_npu as linear_npu,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE  # noqa: E402
from sglang.srt.layers.quantization import npu_mxfp4_w4a4  # noqa: E402
from sglang.srt.models.minimax_m3 import (  # noqa: E402
    MiniMaxM3MLP,
    minimax_m3_stacked_params_mapping,
)
from sglang.srt.models.minimax_m3_vl import (  # noqa: E402
    MiniMaxM3SparseForConditionalGeneration,
)


class _LoadedMarker:
    def __init__(self, source: str, shape: tuple[int, ...] = ()):
        self.source = source
        self.shape = shape


class _RecordingParameter:
    def __init__(self, name: str, events: list[dict]):
        self.name = name
        self.events = events

    def weight_loader(self, param, loaded, *args, **kwargs):
        self.events.append(
            {
                "source": loaded.source,
                "target": param.name,
                "args": args,
                "kwargs": kwargs,
            }
        )


_NUM_LAYERS = 60
_FIRST_MOE_LAYER = 3
_NUM_EXPERTS = 128


def _fp8_scale_keys() -> list[str]:
    keys = []
    for layer_id in range(_NUM_LAYERS):
        prefix = f"language_model.model.layers.{layer_id}"
        mlp = (
            "block_sparse_moe.shared_experts"
            if layer_id >= _FIRST_MOE_LAYER
            else "mlp"
        )
        for projection in ("down_proj", "gate_proj", "up_proj"):
            keys.append(f"{prefix}.{mlp}.{projection}.weight_scale")
        attention_projections = ["k_proj", "o_proj", "q_proj", "v_proj"]
        if layer_id >= _FIRST_MOE_LAYER:
            attention_projections += ["index_k_proj", "index_q_proj"]
        for projection in attention_projections:
            keys.append(f"{prefix}.self_attn.{projection}.weight_scale")
    return keys


def _expert_scale_keys() -> list[str]:
    return [
        f"language_model.model.layers.{layer_id}.block_sparse_moe.experts."
        f"{expert_id}.{projection}.weight_scale"
        for layer_id in range(_FIRST_MOE_LAYER, _NUM_LAYERS)
        for expert_id in range(_NUM_EXPERTS)
        for projection in ("w1", "w2", "w3")
    ]


def _audit_real_loader(keys: list[str]):
    text_config = SimpleNamespace(
        sparse_attention_config=object(),
        num_local_experts=_NUM_EXPERTS,
        num_hidden_layers=_NUM_LAYERS,
    )
    stacked = minimax_m3_stacked_params_mapping(text_config)
    experts = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=_NUM_EXPERTS,
    )

    events: list[dict] = []
    params = {}
    # Build destination handles from the actual production mapping tables. The
    # table paths here only make handles; routing itself is done by the real VL
    # loader below and every invocation is recorded by the stub.
    for source in keys:
        name = source.removeprefix("language_model.").replace(
            "block_sparse_moe", "mlp"
        )
        params[name] = _RecordingParameter(name, events)
        for target_name, source_name, _ in stacked:
            if source_name in name and "mlp.experts." not in name:
                target = name.replace(source_name, target_name)
                params[target] = _RecordingParameter(target, events)
        for target_name, source_name, _, _ in experts:
            if source_name in name:
                target = name.replace(source_name, target_name)
                params[target] = _RecordingParameter(target, events)

    fake_model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=text_config,
            encoder_only=False,
        ),
        model=SimpleNamespace(start_layer=0, end_layer=_NUM_LAYERS),
        num_fused_shared_experts=0,
        quant_config=None,
    )
    for source in keys:
        MiniMaxM3SparseForConditionalGeneration._load_llm_weight(
            fake_model,
            source.removeprefix("language_model."),
            _LoadedMarker(source),
            params,
            stacked,
            experts,
        )
    return events


def test_all_checkpoint_scale_keys_route_once_through_real_vl_loader():
    fp8 = _fp8_scale_keys()
    expert = _expert_scale_keys()

    fp8_events = _audit_real_loader(fp8)
    expert_events = _audit_real_loader(expert)
    for label, keys, events in (
        ("fp8", fp8, fp8_events),
        ("expert", expert, expert_events),
    ):
        by_source = defaultdict(list)
        for event in events:
            by_source[event["source"]].append(event)
        missing = sorted(set(keys) - set(by_source))
        unexpected = sorted(set(by_source) - set(keys))
        duplicated = {
            key: len(rows) for key, rows in by_source.items() if len(rows) != 1
        }
        assert (
            not missing
        ), f"{label}: loader missed {len(missing)} keys: {missing[:12]}"
        assert not unexpected, (
            f"{label}: unexpected source keys: {unexpected[:12]}"
        )
        assert not duplicated, (
            f"{label}: duplicate routes: {list(duplicated.items())[:12]}"
        )

    fp8_by_source = {event["source"]: event for event in fp8_events}
    for source in fp8:
        event = fp8_by_source[source]
        assert event["target"].endswith(".weight_scale"), (source, event)
        if any(f".{name}_proj." in source for name in ("q", "k", "v")):
            shard = source.rsplit(".", 2)[-2][0]
            assert event["args"] == (shard,), (source, event)
            assert event["target"].endswith("qkv_proj.weight_scale"), (source, event)
        if ".index_q_proj." in source or ".index_k_proj." in source:
            shard = "q" if ".index_q_proj." in source else "k"
            assert event["args"] == (shard,), (source, event)
            assert event["target"].endswith("index_qkv_proj.weight_scale"), (
                source,
                event,
            )

    expert_by_source = {event["source"]: event for event in expert_events}
    expert_routes = Counter()
    for source in expert:
        event = expert_by_source[source]
        match = source.split(".experts.", 1)[1]
        expert_id, projection, _ = match.split(".")
        expected_shard = {"w1": "w1", "w2": "w2", "w3": "w3"}[projection]
        assert event["kwargs"].get("expert_id") == int(expert_id), (source, event)
        assert event["kwargs"].get("shard_id") == expected_shard, (source, event)
        expected_target = (
            "w2_weight_scale" if projection == "w2" else "w13_weight_scale"
        )
        assert event["target"].endswith(expected_target), (source, event)
        layer_id = int(source.split(".layers.", 1)[1].split(".", 1)[0])
        expert_routes[(layer_id, int(expert_id), projection)] += 1
    expected_routes = (_NUM_LAYERS - _FIRST_MOE_LAYER) * _NUM_EXPERTS * 3
    assert len(expert_routes) == expected_routes
    assert set(expert_routes.values()) == {1}


def test_all_shared_fp8_scales_register_on_real_minimax_mlp_parameters(monkeypatch):
    """Exercise the MiniMax MLP constructor and VL loader with real Parameters.

    Meta tensors retain the production dimensions and TP1 shared-expert
    layout without allocating the multi-gigabyte FP8 weights.
    """
    sources = [key for key in _fp8_scale_keys() if ".shared_experts." in key]
    monkeypatch.setattr(npu_mxfp4_w4a4, "is_npu", lambda: True)
    quant_config = npu_mxfp4_w4a4.Mxfp4W4A4Config(
        fp8_channelwise_layers=[key.removesuffix(".weight_scale") for key in sources]
    )
    text_config = SimpleNamespace(
        hidden_size=6144,
        intermediate_size=3072,
        hidden_act="silu",
        sparse_attention_config=object(),
        num_local_experts=_NUM_EXPERTS,
        num_hidden_layers=_NUM_LAYERS,
    )

    modules = []
    params = {}
    for layer_id in range(_NUM_LAYERS):
        layer_sources = [key for key in sources if f".layers.{layer_id}." in key]
        if not layer_sources:
            continue
        with torch.device("meta"):
            module = MiniMaxM3MLP(
                config=text_config,
                quant_config=quant_config,
                prefix=f"model.layers.{layer_id}.mlp.shared_experts",
                intermediate_size=3072,
                parallel_group="replicated",
            )
        modules.append(module)
        params.update(
            dict(
                module.named_parameters(
                    prefix=f"model.layers.{layer_id}.mlp.shared_experts"
                )
            )
        )

    events = []
    for target_name, param in params.items():
        if target_name.endswith("weight_scale"):
            param._weight_loader = (
                lambda p, w, *args, _name=target_name: events.append(
                    (w.source, _name, tuple(p.shape), tuple(w.shape), args)
                )
            )

    fake_model = SimpleNamespace(
        config=SimpleNamespace(text_config=text_config, encoder_only=False),
        model=SimpleNamespace(start_layer=0, end_layer=_NUM_LAYERS),
        num_fused_shared_experts=0,
        quant_config=quant_config,
    )
    stacked = minimax_m3_stacked_params_mapping(text_config)
    expert_mapping = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=_NUM_EXPERTS,
    )
    for source in sources:
        if ".gate_proj." in source or ".up_proj." in source:
            source_shape = (3072, 1)
        else:
            assert source.endswith("shared_experts.down_proj.weight_scale"), source
            source_shape = (6144, 1)
        MiniMaxM3SparseForConditionalGeneration._load_llm_weight(
            fake_model,
            source.removeprefix("language_model."),
            _LoadedMarker(source, source_shape),
            params,
            stacked,
            expert_mapping,
        )

    loaded_sources = Counter(row[0] for row in events)
    assert len(events) == len(sources), (len(events), len(sources))
    assert set(loaded_sources.values()) == {1}
    by_source = {row[0]: row for row in events}
    for source in sources:
        row = by_source[source]
        assert row[2] == (6144, 1), (source, row)
        if ".gate_proj." in source:
            assert row[1].endswith("shared_experts.gate_up_proj.weight_scale"), row
            assert row[3] == (3072, 1), (source, row)
            assert row[4] == (0,), (source, row)
        elif ".up_proj." in source:
            assert row[1].endswith("shared_experts.gate_up_proj.weight_scale"), row
            assert row[3] == (3072, 1), (source, row)
            assert row[4] == (1,), (source, row)
        else:
            assert source.endswith("shared_experts.down_proj.weight_scale"), source
            assert row[1].endswith("shared_experts.down_proj.weight_scale"), row
            assert row[3] == (6144, 1), (source, row)
            assert row[4] == (), (source, row)


def test_real_npu_fp8_linear_method_with_cpu_operator_stubs(monkeypatch):
    class _Ops:
        @staticmethod
        def dynamic_quant(x, dst_type=torch.int8):
            scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
            return (x / scale).to(dst_type), scale

        @staticmethod
        def quant_matmul(qx, qw, scale, *, pertoken_scale, bias, output_dtype):
            assert qx.dtype == torch.float8_e4m3fn
            result = (qx.float() * pertoken_scale.reshape(-1, 1)) @ (
                qw.float() * scale.reshape(1, -1)
            )
            return result.to(output_dtype) if output_dtype != torch.float32 else result

    monkeypatch.setattr(linear_npu, "npu_quant_ops", _Ops, raising=False)
    monkeypatch.setattr(linear_npu, "npu_matmul_ops", _Ops, raising=False)
    method = linear_npu.NPUFP8PerChannelLinearMethod()
    weight_values = torch.tensor(
        [[0.5, -0.75, 0.25, 1.0, -0.5], [1.0, 0.25, -0.5, 0.75, 0.125]],
        dtype=torch.float32,
    )
    weight_scales = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    layer = SimpleNamespace(
        weight=Parameter(weight_values.to(torch.float8_e4m3fn), requires_grad=False),
        weight_scale=Parameter(weight_scales, requires_grad=False),
    )
    method.process_weights_after_loading(layer)
    x = torch.tensor(
        [
            [1.0, -2.0, 0.5, 1.25, -0.75],
            [0.5, 0.25, -1.5, 2.0, 1.0],
            [-0.25, 0.75, 1.5, -1.0, 0.5],
        ],
        dtype=torch.float32,
    )
    output = method.apply(layer, x)
    token_scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    quantized_x = (x / token_scale).to(torch.float8_e4m3fn).float()
    expected = (quantized_x * token_scale) @ (
        layer.weight.float() * layer.weight_scale.reshape(1, -1)
    )
    assert torch.allclose(output, expected, atol=0.03, rtol=0.03)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
