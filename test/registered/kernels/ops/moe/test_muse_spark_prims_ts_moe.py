"""Muse Spark NVFP4 and BF16 experts on FlashInfer prims_ts against the TRT-LLM op.

The partitioned cases need SM107 with two locality domains and skip elsewhere.
"""

import sys

import pytest
import torch
from _muse_spark_moe_test_utils import (
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    LOCAL_OFFSET,
    NUM_EXPERTS,
    TOP_K,
    capture_cuda_graph,
    make_fp4_experts,
    make_fp4_inputs,
    make_fp4_weight_tensors,
    make_routing,
    run_fp4_routed_moe,
    unpermute_outputs,
)

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

NUM_TOKENS = [8, 64, 512]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


def _has_domains():
    from sglang.srt.layers.moe.locality_domain import get_locality_domain_streams

    return get_locality_domain_streams(torch.cuda.current_device()) is not None


needs_domains = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not _has_domains(),
    reason="needs SM107 with two locality domains",
)


def _layer(use_prims_ts, localized=False):
    from sglang.srt.layers.moe.locality_domain import localize_moe_weights

    torch.manual_seed(0)
    layer = make_fp4_experts(
        use_prims_ts=use_prims_ts, weights=make_fp4_weight_tensors()
    )
    if localized:
        layer.localized_moe = localize_moe_weights(
            layer.gate_up_proj,
            layer.down_proj,
            w13_scale=layer.gate_up_proj_weight_scale,
            w2_scale=layer.down_proj_weight_scale,
            use_prims_ts=use_prims_ts,
        )
    return layer


def _inputs(num_tokens, seed, packed):
    if packed:
        return make_fp4_inputs(num_tokens, seed, packed=True)
    ids, scores, hs, hs_sf = make_fp4_inputs(num_tokens, seed, packed=False)
    return (ids, scores), hs, hs_sf


def _run(op, layer, inputs):
    routing, hs, hs_sf = inputs
    weights = dict(
        gate_up_proj=layer.gate_up_proj,
        gate_up_proj_weight_scale=layer.gate_up_proj_weight_scale,
        down_proj=layer.down_proj,
        down_proj_weight_scale=layer.down_proj_weight_scale,
    )
    return run_fp4_routed_moe(op, weights, routing, hs, hs_sf, per_token_scale=None)


def _trtllm(layer, inputs):
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

    return _run(trtllm_fp4_block_scale_routed_moe, layer, inputs)


def _prims_ts(layer, inputs):
    return _run(layer._routed_moe_op(), layer, inputs)


@pytest.fixture(scope="module")
def layer():
    return _layer(use_prims_ts=True)


def test_backend_selects_op(layer):
    from flashinfer.fused_moe import (
        prims_ts_fp4_block_scale_routed_moe,
        trtllm_fp4_block_scale_routed_moe,
    )

    assert layer._routed_moe_op() is prims_ts_fp4_block_scale_routed_moe
    layer.use_prims_ts = False
    try:
        assert layer._routed_moe_op() is trtllm_fp4_block_scale_routed_moe
    finally:
        layer.use_prims_ts = True


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_prims_ts_matches_trtllm_bitwise(layer, num_tokens, packed):
    inputs = _inputs(num_tokens, num_tokens, packed)
    ref = _trtllm(layer, inputs)
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(_prims_ts(layer, inputs), ref)


@pytest.fixture(scope="module")
def localized_layer():
    return _layer(use_prims_ts=True, localized=True)


@needs_domains
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_partitioned_matches_trtllm_bitwise(localized_layer, num_tokens, packed):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    op = localized_layer._routed_moe_op()
    assert op.__func__ is MuseSpark1xFp4Experts._prims_ts_partitioned_moe
    inputs = _inputs(num_tokens, num_tokens, packed)
    ref = _trtllm(localized_layer, inputs)
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(_prims_ts(localized_layer, inputs), ref)


@needs_domains
@pytest.mark.parametrize("num_tokens", [2048, 8192])
def test_partitioned_large_calls(localized_layer, num_tokens):
    from flashinfer.fused_moe import prims_ts_fp4_block_scale_routed_moe

    inputs = _inputs(num_tokens, num_tokens, packed=True)
    ref = _run(prims_ts_fp4_block_scale_routed_moe, localized_layer, inputs)
    # Within one BF16 ulp of the stock op.
    torch.testing.assert_close(
        _prims_ts(localized_layer, inputs), ref, rtol=2**-7, atol=1e-3
    )


@pytest.mark.parametrize(
    "name", ["layer", pytest.param("localized_layer", marks=needs_domains)]
)
def test_graph_replay_with_new_inputs(request, name):
    layer = request.getfixturevalue(name)
    static = _inputs(64, 0, packed=True)
    graph, captured = capture_cuda_graph(lambda: _prims_ts(layer, static))
    for seed in (1, 2, 3):
        fresh = _inputs(64, seed, packed=True)
        for buf, value in zip(static, fresh):
            buf.copy_(value)
        graph.replay()
        assert torch.equal(captured, _trtllm(layer, fresh))


def _bf16_layer(use_prims_ts, raw):
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
        MuseSpark1xBf16Experts,
    )

    with torch.device("cuda"):
        layer = MuseSpark1xBf16Experts(
            num_experts=NUM_EXPERTS,
            num_local_experts=LOCAL_EXPERTS,
            local_expert_offset=LOCAL_OFFSET,
            expert_hidden_size=HIDDEN,
            intermediate_size=INTER,
            top_k=TOP_K,
        ).to(torch.bfloat16)
    layer.gate_up_proj.data.copy_(raw[0])
    layer.down_proj.data.copy_(raw[1])
    layer.use_prims_ts = use_prims_ts
    layer._shuffle_weights()  # BlockMajorK for trtllm-gen, MajorK for prims_ts
    return layer


@pytest.fixture(scope="module")
def bf16_layers():
    """(trtllm-gen layer, prims_ts layer) over the same checkpoint weights."""
    torch.manual_seed(0)
    raw = [
        torch.randn(LOCAL_EXPERTS, *shape, device="cuda", dtype=torch.bfloat16) * 0.02
        for shape in ((2 * INTER, HIDDEN), (HIDDEN, INTER))
    ]
    return _bf16_layer(False, raw), _bf16_layer(True, raw)


def _bf16_inputs(num_tokens, seed, packed):
    routing, gen = make_routing(num_tokens, seed, packed=packed)
    hidden = torch.randn(
        num_tokens, HIDDEN, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    return routing, hidden


def _bf16_run(layer, inputs):
    """Muse's BF16 call on the layer's own op; per-(token, slot) expert outputs."""
    routing, hidden = inputs
    out, _, permuted = layer._routed_moe_op()(
        topk_ids=routing,
        hidden_states=hidden,
        gemm1_weights=layer.gate_up_proj,
        gemm2_weights=layer.down_proj,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=None,
        topk_group=None,
        intermediate_size=INTER,
        local_expert_offset=LOCAL_OFFSET,
        local_num_experts=LOCAL_EXPERTS,
        routed_scaling_factor=1.0,
        routing_method_type=1,
        do_finalize=False,
        tune_max_num_tokens=hidden.shape[0],
        activation_type=3,
    )[:3]
    return unpermute_outputs(out, permuted)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_bf16_prims_ts_matches_trtllm_bitwise(bf16_layers, num_tokens, packed):
    trtllm_layer, layer = bf16_layers
    inputs = _bf16_inputs(num_tokens, num_tokens, packed)
    ref = _bf16_run(trtllm_layer, inputs)
    assert ref.isfinite().all() and ref.abs().sum() > 0
    assert torch.equal(_bf16_run(layer, inputs), ref)


@pytest.fixture(scope="module")
def bf16_localized_layers(bf16_layers):
    from sglang.srt.layers.moe.locality_domain import localize_moe_weights

    trtllm_layer, layer = bf16_layers
    free = torch.cuda.mem_get_info()[0]
    layer.localized_moe = localize_moe_weights(
        layer.gate_up_proj, layer.down_proj, use_prims_ts=True
    )
    assert layer.localized_moe is not None
    assert layer.localized_moe.prims_ts_resources is not None
    # One copy: the shards are views of the full MajorK weights.
    assert torch.cuda.mem_get_info()[0] >= free - (64 << 20)
    assert torch.equal(
        layer.localized_moe.shards[1]["gemm1_weights"], layer.gate_up_proj[:, INTER:]
    )
    return trtllm_layer, layer


@needs_domains
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_bf16_partitioned_matches_trtllm_bitwise(
    bf16_localized_layers, num_tokens, packed
):
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
        MuseSpark1xBf16Experts,
    )

    trtllm_layer, layer = bf16_localized_layers
    op = layer._routed_moe_op()
    assert op.__func__ is MuseSpark1xBf16Experts._prims_ts_partitioned_moe
    inputs = _bf16_inputs(num_tokens, num_tokens, packed)
    assert torch.equal(_bf16_run(layer, inputs), _bf16_run(trtllm_layer, inputs))


@needs_domains
def test_bf16_partitioned_graph_replay(bf16_localized_layers):
    trtllm_layer, layer = bf16_localized_layers
    static = _bf16_inputs(64, 0, packed=True)
    graph, captured = capture_cuda_graph(lambda: _bf16_run(layer, static))
    for seed in (1, 2):
        fresh = _bf16_inputs(64, seed, packed=True)
        for buf, value in zip(static, fresh):
            buf.copy_(value)
        graph.replay()
        assert torch.equal(captured, _bf16_run(trtllm_layer, fresh))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
