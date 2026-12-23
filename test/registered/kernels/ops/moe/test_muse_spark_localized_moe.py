"""Muse Spark localized decode MoE: per-domain N split against the stock launch."""

import sys
from types import SimpleNamespace

import pytest
import torch
from _muse_spark_moe_test_utils import (
    capture_cuda_graph,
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
    from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
        _localized_moe_streams,
    )

    return _localized_moe_streams(torch.cuda.current_device())


pytestmark = pytest.mark.skipif(
    _streams() is None,
    reason="needs SM107 with two locality domains and FlashInfer localized MoE",
)


def _layer():
    params = make_fp4_weight_tensors()
    layer = SimpleNamespace(
        **{k: torch.nn.Parameter(v, requires_grad=False) for k, v in params.items()}
    )
    layer.use_prims_ts = False
    return layer, {k: v.clone() for k, v in params.items()}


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
    from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
        _localize_fp4_moe_weights,
    )

    torch.manual_seed(0)
    layer, original = _layer()
    _localize_fp4_moe_weights(layer)
    return layer, original


def test_mapped_twice_keeps_full_tensor(localized_layer):
    layer, original = localized_layer
    for name, tensor in original.items():
        assert torch.equal(
            getattr(layer, name).view(torch.uint8), tensor.view(torch.uint8)
        )


@pytest.mark.parametrize("num_tokens", [16, 32, 64, 128, 256, MAX_TOKENS])
def test_localized_matches_stock_bitwise(localized_layer, num_tokens):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    layer, original = localized_layer
    localized = MuseSpark1xFp4Experts._localized_moe_kwargs(layer, num_tokens)
    assert localized
    ref = _run(original, num_tokens)
    weights = {name: getattr(layer, name) for name in original}
    stock = _run(weights, num_tokens)
    loc = _run(weights, num_tokens, **localized)
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(stock, ref)
    assert torch.equal(loc, ref)


@pytest.mark.parametrize("num_tokens", [16, MAX_TOKENS])
def test_localized_graph_replay_with_new_inputs(localized_layer, num_tokens):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    layer, original = localized_layer
    localized = MuseSpark1xFp4Experts._localized_moe_kwargs(layer, num_tokens)
    weights = {name: getattr(layer, name) for name in original}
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
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
        _localize_fp4_moe_weights,
    )

    torch.manual_seed(1)
    layer, _ = _layer()
    _localize_fp4_moe_weights(layer)
    names = (
        "gate_up_proj",
        "gate_up_proj_weight_scale",
        "down_proj",
        "down_proj_weight_scale",
    )
    weights = {name: getattr(layer, name) for name in names}

    def addresses():
        shards = [t for shard in layer.localized_moe_weights for t in shard.values()]
        return [t.data_ptr() for t in (*weights.values(), *shards)]

    before = addresses()
    num_tokens = 128
    localized = MuseSpark1xFp4Experts._localized_moe_kwargs(layer, num_tokens)
    static = make_fp4_inputs(num_tokens, 0)
    graph, captured = capture_cuda_graph(lambda: _moe(weights, static, **localized))
    # A reload writes every expert parameter in place, then reruns the preparation.
    _, fresh = _layer()
    for name, tensor in fresh.items():
        getattr(layer, name).data.copy_(tensor)
    _localize_fp4_moe_weights(layer)
    assert addresses() == before
    graph.replay()
    assert torch.equal(captured, _moe(fresh, static))


@pytest.mark.parametrize("num_tokens", [1, 8, MAX_TOKENS + 1, 4096])
def test_outside_token_range_runs_stock(localized_layer, num_tokens):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    layer, _ = localized_layer
    assert MuseSpark1xFp4Experts._localized_moe_kwargs(layer, num_tokens) == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
