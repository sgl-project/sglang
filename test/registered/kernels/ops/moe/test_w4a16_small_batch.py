"""w4a16_small_batch against a float64 reference over the decoded MXFP4 weights."""

import sys
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU for the Triton kernels"
)

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _decode(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Row-major fp4x2 [E, N, K / 2] and E8M0 [E, N, K / 32] -> float64 [E, N, K]."""
    table = torch.tensor(FP4 + [-v for v in FP4], dtype=torch.float64, device="cuda")
    p = packed.to(torch.int64)
    values = torch.stack([table[p & 15], table[p >> 4]], dim=-1).flatten(-2)
    scale = torch.exp2(scales.to(torch.float64) - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def _experts(num_experts, hidden, inter, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    # Row-major, as the triton_kernels path keeps them on gfx942.
    return {
        "w13": u8((num_experts, 2 * inter, hidden // 2)),
        "s13": u8((num_experts, 2 * inter, hidden // 32), 118, 124),
        "w2": u8((num_experts, hidden, inter // 2)),
        "s2": u8((num_experts, hidden, inter // 32), 118, 124),
    }


def _views(experts):
    # The [E, K', N] views triton_kernels' .storage.data holds.
    return {k: v.transpose(1, 2) for k, v in experts.items()}


def _reference(experts, x, ids, weights, inter):
    w13 = _decode(experts["w13"], experts["s13"])
    w2 = _decode(experts["w2"], experts["s2"])
    out = torch.zeros(x.shape, dtype=torch.float64, device="cuda")
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            gate_up = (w13[e] @ x[t].double()).to(torch.bfloat16).float()
            gate, up = gate_up[:inter], gate_up[inter:]
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            out[t] += float(weights[t, j]) * (w2[e] @ act.double())
    return out


def _route(rows, num_experts, top_k, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(num_experts, generator=g)[:top_k] for _ in range(rows)]
    )
    weights = torch.rand(rows, top_k, generator=g)
    return ids.to(torch.int32).cuda(), weights.cuda()


def _run(experts, x, ids, weights, inter):
    from sglang.kernels.ops.moe.w4a16_small_batch import w4a16_small_batch

    v = _views(experts)
    return w4a16_small_batch(
        x, ids, weights, v["w13"], v["s13"], v["w2"], v["s2"], inter
    )


def _assert_close(got, ref):
    err = (got.double() - ref).abs().max() / ref.abs().max()
    assert err < 2e-2, float(err)


@pytest.mark.parametrize("hidden,inter", [(512, 160), (512, 64), (768, 320)])
@pytest.mark.parametrize("rows", [1, 3, 8])
@pytest.mark.parametrize("top_k", [4, 11])
def test_matches_float64_reference(hidden, inter, rows, top_k):
    num_experts = 16
    experts = _experts(num_experts, hidden, inter, seed=rows)
    ids, weights = _route(rows, num_experts, top_k, seed=rows * top_k)
    x = (torch.randn(rows, hidden, device="cuda") * 0.5).to(torch.bfloat16)
    got = _run(experts, x, ids, weights, inter)
    assert got.dtype == torch.bfloat16 and got.shape == x.shape
    _assert_close(got, _reference(experts, x, ids, weights, inter))


def test_scale_codes_at_both_ends():
    from sglang.kernels.ops.moe.w4a16_small_batch import MAX_SCALE_CODE

    hidden, inter, num_experts, top_k = 512, 64, 4, 2
    ids, weights = _route(2, num_experts, top_k, seed=5)
    for code, x_scale in ((0, 1.0), (MAX_SCALE_CODE, 2.0**-120)):
        experts = _experts(num_experts, hidden, inter, seed=5)
        # One group of every w13 row; the other groups stay in the usual range.
        experts["s13"][:, :, 0] = code
        x = torch.randn(2, hidden, device="cuda") * 0.5
        x[:, :32] *= x_scale
        x = x.to(torch.bfloat16)
        got = _run(experts, x, ids, weights, inter)
        assert torch.isfinite(got).all()
        _assert_close(got, _reference(experts, x, ids, weights, inter))


def test_other_rank_and_repeated_experts():
    hidden, inter, num_experts = 512, 160, 8
    experts = _experts(num_experts, hidden, inter, seed=7)
    x = (torch.randn(4, hidden, device="cuda") * 0.5).to(torch.bfloat16)
    ids = torch.tensor(
        [[0, 1, -1, 2], [3, 3, 4, 5], [-1, -1, -1, -1], [7, 6, 5, 4]],
        dtype=torch.int64,
        device="cuda",
    )
    weights = torch.rand(4, 4, device="cuda").to(torch.bfloat16)
    got = _run(experts, x, ids, weights, inter)
    _assert_close(got, _reference(experts, x, ids, weights, inter))
    # a row routed only to other ranks adds nothing
    assert torch.count_nonzero(got[2]) == 0


def test_cuda_graph_replay_is_bit_identical_to_eager():
    hidden, inter, num_experts, top_k = 512, 160, 16, 11
    experts = _experts(num_experts, hidden, inter, seed=3)
    ids, weights = _route(4, num_experts, top_k, seed=3)
    x = (torch.randn(4, hidden, device="cuda") * 0.5).to(torch.bfloat16)
    eager = _run(experts, x, ids, weights, inter)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(experts, x, ids, weights, inter)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_rejects_layouts_it_cannot_read():
    from sglang.kernels.ops.moe.w4a16_small_batch import (
        MAX_SCALE_CODE,
        can_use_w4a16_small_batch,
    )

    experts = _experts(4, 512, 160)
    v = _views(experts)
    assert can_use_w4a16_small_batch(
        w13=v["w13"],
        s13=v["s13"],
        w2=v["w2"],
        s2=v["s2"],
        hidden_size=512,
        intermediate_size=160,
    )
    # a swizzled (non row-major) weight
    assert not can_use_w4a16_small_batch(
        w13=experts["w13"].transpose(1, 2).contiguous(),
        s13=v["s13"],
        w2=v["w2"],
        s2=v["s2"],
        hidden_size=512,
        intermediate_size=160,
    )
    # hidden not a multiple of the K block
    assert not can_use_w4a16_small_batch(
        w13=v["w13"],
        s13=v["s13"],
        w2=v["w2"],
        s2=v["s2"],
        hidden_size=480,
        intermediate_size=160,
    )
    # a scale code the fp16 decode cannot carry
    experts["s2"][0, 0, 0] = MAX_SCALE_CODE + 1
    assert not can_use_w4a16_small_batch(
        w13=v["w13"],
        s13=v["s13"],
        w2=v["w2"],
        s2=v["s2"],
        hidden_size=512,
        intermediate_size=160,
    )


def _scheme(num_experts, hidden, inter, top_k, num_fused_shared_experts):
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        QuarkW4A4MXFp4MoE,
    )

    experts = _experts(num_experts, hidden, inter, seed=11)
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, key in (
        ("w13_weight", "w13"),
        ("w2_weight", "w2"),
        ("w13_weight_scale", "s13"),
        ("w2_weight_scale", "s2"),
    ):
        layer.register_parameter(
            name, torch.nn.Parameter(experts[key], requires_grad=False)
        )
    scheme.create_moe_runner(
        layer,
        MoeRunnerConfig(
            activation="silu",
            top_k=top_k,
            num_fused_shared_experts=num_fused_shared_experts,
        ),
    )
    scheme.process_weights_after_loading(layer)
    return scheme, layer


def _skip_unless_gfx942():
    pytest.importorskip("triton_kernels")
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("the scheme takes this path on gfx942 only")


@pytest.mark.parametrize(
    "routed_experts,hidden,inter,top_k,shared,max_rows",
    [
        # Qwen3.8-Flash-Next at TP4 and TP2, with its fused shared expert
        (512, 2560, 160, 11, 1, 32),
        (512, 2560, 320, 11, 1, 32),
        # Qwen4-35B-A3B and Qwen3.5-35B-A3B at TP4, TP2 and TP1
        (256, 2048, 128, 8, 0, 32),
        (256, 2048, 256, 8, 0, 32),
        (256, 2048, 512, 8, 0, 16),
    ],
)
def test_scheme_serves_small_batches_here(
    routed_experts, hidden, inter, top_k, shared, max_rows
):
    _skip_unless_gfx942()
    from sglang.kernels.ops.moe import w4a16_small_batch as kernel_module
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    num_experts = routed_experts + shared
    scheme, layer = _scheme(num_experts, hidden, inter, top_k, shared)
    assert scheme._w4a16_small_batch_rows == max_rows
    # 1, 2, 4 and more rows launch with different block sizes.
    for rows in (1, 2, 4, max_rows, max_rows + 1):
        ids, weights = _route(rows, num_experts, top_k, seed=rows)
        x = (torch.randn(rows, hidden, device="cuda") * 0.5).to(torch.bfloat16)
        dispatch = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=weights, topk_ids=ids, router_logits=None
            ),
        )
        with mock.patch.object(
            kernel_module, "w4a16_small_batch", wraps=kernel_module.w4a16_small_batch
        ) as kernel:
            got = scheme.apply_weights(layer, dispatch).hidden_states
        assert kernel.call_count == (rows <= max_rows), rows
        with mock.patch.object(scheme, "_w4a16_small_batch_rows", 0):
            ref = scheme.apply_weights(layer, dispatch).hidden_states
        err = (got.float() - ref.float()).abs().max() / ref.float().abs().max()
        assert err < 2e-2, (rows, float(err))


def test_scheme_keeps_unmeasured_expert_counts_on_triton_kernels():
    _skip_unless_gfx942()
    scheme, _ = _scheme(16, 2048, 256, 8, 0)
    assert scheme._w4a16_small_batch_rows == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
