"""Muse Spark localized decode MoE: per-domain N split against the stock launch."""

import sys

import pytest
import torch
from _muse_spark_moe_test_utils import (
    capture_cuda_graph,
    make_fp4_experts,
    make_fp4_inputs,
    make_fp4_weight_tensors,
    run_fp4_routed_moe,
)

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
    disabled="Needs an SM107 GPU with two locality domains; no CI runner has one. "
    "Run manually on SM107.",
)

MAX_TOKENS = 512


def _streams():
    if not torch.cuda.is_available():
        return None
    from sglang.srt.layers.moe.locality_domain import get_locality_domain_streams

    return get_locality_domain_streams(torch.cuda.current_device())


pytestmark = pytest.mark.skipif(
    _streams() is None,
    reason="needs SM107 with two locality domains and FlashInfer localized MoE",
)


def _layer():
    params = make_fp4_weight_tensors()
    layer = make_fp4_experts(use_prims_ts=False, weights=params)
    return layer, params


def _localize_layer(layer):
    from sglang.srt.layers.moe.locality_domain import localize_moe_weights

    layer.localized_moe = localize_moe_weights(
        layer.gate_up_proj,
        layer.down_proj,
        w13_scale=layer.gate_up_proj_weight_scale,
        w2_scale=layer.down_proj_weight_scale,
        use_prims_ts=layer.use_prims_ts,
        existing=layer.localized_moe,
    )


def _moe(weights, inputs, **localized):
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

    ids, scores, hs, hs_sf = inputs
    return run_fp4_routed_moe(
        trtllm_fp4_block_scale_routed_moe,
        weights,
        (ids, scores),
        hs,
        hs_sf,
        **localized,
    )


def _run(weights, num_tokens, **localized):
    return _moe(weights, make_fp4_inputs(num_tokens, num_tokens), **localized)


@pytest.fixture(scope="module")
def localized_layer():
    torch.manual_seed(0)
    layer, original = _layer()
    _localize_layer(layer)
    assert layer.localized_moe is not None
    return layer, original


def test_mapped_twice_keeps_full_tensor(localized_layer):
    layer, original = localized_layer
    for name, tensor in original.items():
        assert torch.equal(
            layer.get_parameter(name).view(torch.uint8), tensor.view(torch.uint8)
        )


@pytest.mark.parametrize("num_tokens", [16, 32, 64, 128, 256, MAX_TOKENS])
def test_localized_matches_stock_bitwise(localized_layer, num_tokens):
    layer, original = localized_layer
    localized = layer._localized_moe_kwargs(num_tokens)
    assert localized
    ref = _run(original, num_tokens)
    weights = {name: layer.get_parameter(name) for name in original}
    stock = _run(weights, num_tokens)
    loc = _run(weights, num_tokens, **localized)
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(stock, ref)
    assert torch.equal(loc, ref)


@pytest.mark.parametrize("num_tokens", [16, 128, MAX_TOKENS])
def test_localized_routing_metadata_matches_stock(localized_layer, num_tokens):
    from unittest.mock import patch

    import flashinfer.fused_moe as fused_moe

    layer, original = localized_layer
    localized = layer._localized_moe_kwargs(num_tokens)
    assert localized
    routing, hs, hs_sf = make_fp4_inputs(num_tokens, num_tokens, packed=True)
    with patch.object(
        fused_moe,
        "trtllm_fp4_block_scale_moe_routing_tile_n",
        wraps=fused_moe.trtllm_fp4_block_scale_moe_routing_tile_n,
    ) as tile_n_spy:
        slot = layer.populate_routing_metadata(routing, tp_size=4)
    assert slot is not None
    assert tile_n_spy.call_count == 1
    assert (
        tile_n_spy.call_args.kwargs["localized_sm_count"]
        == layer.localized_moe.sm_count
    )
    weights = {name: layer.get_parameter(name) for name in original}
    ref = run_fp4_routed_moe(
        fused_moe.trtllm_fp4_block_scale_routed_moe, original, routing, hs, hs_sf
    )
    loc = run_fp4_routed_moe(
        fused_moe.trtllm_fp4_block_scale_routed_moe,
        weights,
        routing,
        hs,
        hs_sf,
        routing_metadata=slot,
        **localized,
    )
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(loc, ref)


@pytest.mark.parametrize("num_tokens", [16, MAX_TOKENS])
def test_localized_graph_replay_with_new_inputs(localized_layer, num_tokens):
    layer, original = localized_layer
    localized = layer._localized_moe_kwargs(num_tokens)
    weights = {name: layer.get_parameter(name) for name in original}
    static = make_fp4_inputs(num_tokens, 0)
    graph, captured = capture_cuda_graph(lambda: _moe(weights, static, **localized))
    # Each replay sees new routing and activations written into the captured buffers.
    for seed in (1, 2, 3):
        fresh = make_fp4_inputs(num_tokens, seed)
        for buf, value in zip(static, fresh):
            buf.copy_(value)
        graph.replay()
        assert torch.equal(captured, _moe(original, fresh))


def test_reload_keeps_addresses_and_graphs():
    torch.manual_seed(1)
    layer, _ = _layer()
    _localize_layer(layer)
    assert layer.localized_moe is not None
    names = (
        "gate_up_proj",
        "gate_up_proj_weight_scale",
        "down_proj",
        "down_proj_weight_scale",
    )
    weights = {name: layer.get_parameter(name) for name in names}

    def addresses():
        shards = [t for shard in layer.localized_moe.shards for t in shard.values()]
        return [t.data_ptr() for t in (*weights.values(), *shards)]

    before = addresses()
    num_tokens = 128
    localized = layer._localized_moe_kwargs(num_tokens)
    static = make_fp4_inputs(num_tokens, 0)
    graph, captured = capture_cuda_graph(lambda: _moe(weights, static, **localized))
    # A reload writes every expert parameter in place, then reruns the preparation.
    fresh = make_fp4_weight_tensors()
    for name, tensor in fresh.items():
        layer.get_parameter(name).data.copy_(tensor)
    _localize_layer(layer)
    assert addresses() == before
    graph.replay()
    assert torch.equal(captured, _moe(fresh, static))


def test_reload_rejects_rebound_weight():
    torch.manual_seed(2)
    layer, _ = _layer()
    _localize_layer(layer)
    assert layer.localized_moe is not None
    layer.gate_up_proj.data = layer.gate_up_proj.data.clone()
    with pytest.raises(ValueError, match="updated in place"):
        _localize_layer(layer)


def test_env_disable_skips_localization(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_MOE_LOCALITY_DOMAIN", "0")
    layer, _ = _layer()
    _localize_layer(layer)
    assert layer.localized_moe is None
    assert layer._localized_moe_kwargs(128) == {}


@pytest.mark.parametrize("num_tokens", [1, 8, MAX_TOKENS + 1, 4096])
def test_outside_token_range_runs_stock(localized_layer, num_tokens):
    layer, _ = localized_layer
    assert layer._localized_moe_kwargs(num_tokens) == {}


def test_localize_moe_weight_params_for_megamoe(monkeypatch):
    from sglang.srt.layers.moe.locality_domain import localize_moe_weight_params

    torch.manual_seed(3)
    layer, original = _layer()
    ptrs = localize_moe_weight_params(layer.gate_up_proj, layer.down_proj)
    assert ptrs == (layer.gate_up_proj.data_ptr(), layer.down_proj.data_ptr())
    assert layer.gate_up_proj.is_contiguous() and layer.down_proj.is_contiguous()
    for name in ("gate_up_proj", "down_proj"):
        assert torch.equal(
            layer.get_parameter(name).view(torch.uint8),
            original[name].view(torch.uint8),
        )

    # In-place reload keeps addresses stable; rebound storage is rejected.
    fresh = make_fp4_weight_tensors()
    for name in ("gate_up_proj", "down_proj"):
        layer.get_parameter(name).data.copy_(fresh[name])
    assert (
        localize_moe_weight_params(
            layer.gate_up_proj, layer.down_proj, existing=ptrs
        )
        == ptrs
    )
    layer.gate_up_proj.data = layer.gate_up_proj.data.clone()
    with pytest.raises(ValueError, match="updated in place"):
        localize_moe_weight_params(
            layer.gate_up_proj, layer.down_proj, existing=ptrs
        )

    # SGLANG_OPT_MOE_LOCALITY_DOMAIN=0 disables weight-only localization.
    monkeypatch.setenv("SGLANG_OPT_MOE_LOCALITY_DOMAIN", "0")
    disabled_layer, _ = _layer()
    assert (
        localize_moe_weight_params(
            disabled_layer.gate_up_proj, disabled_layer.down_proj
        )
        is None
    )


def test_unified_locality_knob_and_deprecated_alias(monkeypatch):
    import sglang.srt.layers.moe.mega_moe as mega_moe

    monkeypatch.delenv("SGLANG_OPT_MOE_LOCALITY_DOMAIN", raising=False)
    monkeypatch.delenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE", raising=False)

    monkeypatch.setattr(mega_moe, "_device_sm", 107)
    assert mega_moe._is_mega_moe_localization_enabled() is True

    monkeypatch.setattr(mega_moe, "_device_sm", 103)
    assert mega_moe._is_mega_moe_localization_enabled() is False

    # Legacy alias still opts in on SM103 and disables on SM107.
    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE", "1")
    with pytest.warns(FutureWarning, match="SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE"):
        assert mega_moe._is_mega_moe_localization_enabled() is True

    monkeypatch.delenv("SGLANG_OPT_MOE_LOCALITY_DOMAIN", raising=False)
    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE", "0")
    monkeypatch.setattr(mega_moe, "_device_sm", 107)
    with pytest.warns(FutureWarning, match="SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE"):
        assert mega_moe._is_mega_moe_localization_enabled() is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
