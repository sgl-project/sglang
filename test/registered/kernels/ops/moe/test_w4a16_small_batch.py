"""w4a16_small_batch against a float64 reference over the decoded MXFP4 weights."""

import sys
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=100, stage="base-a-jit-kernel-unit", runner_config="amd")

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
            # silu_and_mul on HIP rounds SiLU, then the product.
            silu = torch.nn.functional.silu(gate).to(torch.bfloat16).float()
            act = (silu * up).to(torch.bfloat16)
            out[t] += float(weights[t, j]) * (w2[e] @ act.double())
    return out


def _route(rows, num_experts, top_k, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(num_experts, generator=g)[:top_k] for _ in range(rows)]
    )
    weights = torch.rand(rows, top_k, generator=g)
    return ids.to(torch.int32).cuda(), weights.cuda()


def _run(experts, x, ids, weights, inter, padded=0):
    from sglang.kernels.ops.moe.w4a16_small_batch import w4a16_small_batch

    if padded:
        pytest.importorskip("aiter")
        from sglang.kernels.ops.moe.w4a16_grouped import _pad, preshuffle

        w13, s13, w2, s2 = _pad(
            *(experts[k] for k in ("w13", "s13", "w2", "s2")), padded
        )
        shuffled = (*preshuffle(w13, s13), *preshuffle(w2, s2))
        return w4a16_small_batch(
            x, ids, weights, *shuffled, inter, preshuffled_intermediate=padded
        )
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


# With the same blocks, the same weights in AITER's layout give the same sums in the
# same order. Only the row-major path also rounds SiLU, as the kernels of its larger
# batches do, so the outputs differ by that rounding: 0.3 % to 0.7 % of the largest output
# on MI300X, against more than 100 % once the weights are off by one byte.
@pytest.mark.parametrize("inter,padded", [(160, 256), (320, 384), (256, 256)])
@pytest.mark.parametrize("rows", [1, 2, 8])
def test_preshuffled_weights_differ_by_the_silu_rounding_alone(inter, padded, rows):
    import sglang.kernels.ops.moe.w4a16_small_batch as kernels

    hidden, num_experts, top_k = 2560, 16, 11
    experts = _experts(num_experts, hidden, inter, seed=rows)
    ids, weights = _route(rows, num_experts, top_k, seed=rows)
    x = (torch.randn(rows, hidden, device="cuda") * 0.5).to(torch.bfloat16)
    got = _run(experts, x, ids, weights, inter, padded)
    _assert_close(got, _reference(experts, x, ids, weights, inter))
    with mock.patch.object(kernels, "_launch_config", kernels._shuffled_launch_config):
        row_major = _run(experts, x, ids, weights, inter).float()
    assert (got.float() - row_major).abs().max() <= 2**-6 * row_major.abs().max()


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
    from sglang.kernels.ops.moe.w4a16_small_batch import can_use_w4a16_small_batch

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


# x keeps the f32 sums and the bf16 activations finite at a scale of 2^113.
@pytest.mark.parametrize("scales,x_scale", [("s13", 2.0**-60), ("s2", 2.0**-30)])
def test_largest_scale_code_is_finite_and_the_next_is_rejected(scales, x_scale):
    from sglang.kernels.ops.moe.w4a16_small_batch import can_use_w4a16_small_batch

    hidden, inter, num_experts, top_k = 512, 160, 8, 4
    experts = _experts(num_experts, hidden, inter, seed=5)
    experts[scales].fill_(240)
    sizes = dict(hidden_size=hidden, intermediate_size=inter)
    assert can_use_w4a16_small_batch(**_views(experts), **sizes)
    ids, weights = _route(3, num_experts, top_k, seed=5)
    x = (torch.randn(3, hidden, device="cuda") * x_scale).to(torch.bfloat16)
    ref = _reference(experts, x, ids, weights, inter)
    assert ref.abs().max() > 0 and torch.isfinite(ref.float()).all()
    _assert_close(_run(experts, x, ids, weights, inter), ref)
    # 241 + 14 is the f32 exponent of inf.
    experts[scales][0, 0, 0] = 241
    assert not can_use_w4a16_small_batch(**_views(experts), **sizes)


def _scheme(num_experts, hidden, inter, top_k, experts=None, **config):
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        QuarkW4A4MXFp4MoE,
    )

    if experts is None:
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
        layer, MoeRunnerConfig(activation="silu", top_k=top_k, **config)
    )
    scheme.process_weights_after_loading(layer)
    return scheme, layer


def _silu_rounding_case(rows, num_experts=256, hidden=2048, inter=128, top_k=8):
    """Experts whose (gate, up) alternate between (2, 1.375) and (1.25, 2.5), and whose
    down rows subtract the two activations. These are 2.421875 and 2.4375 when SiLU is
    rounded to bf16 before the product, and both 2.421875 when it is not. Every sum is
    exact, so each output is 64 * 0.015625 = 1 or 0."""
    u8 = dict(dtype=torch.uint8, device="cuda")
    experts = {
        "w13": torch.zeros((num_experts, 2 * inter, hidden // 2), **u8),
        "s13": torch.full((num_experts, 2 * inter, hidden // 32), 127, **u8),
        "w2": torch.full((num_experts, hidden, inter // 2), 0x2A, **u8),  # -1, +1
        "s2": torch.full((num_experts, hidden, inter // 32), 127, **u8),
    }
    # The first byte holds the weights of x[0] = 1 (low nibble) and x[1] = 0.25.
    experts["w13"][:, 0:inter:2, 0] = 0x04  # gate 2
    experts["w13"][:, 1:inter:2, 0] = 0x22  # gate 1 + 1 / 4
    experts["w13"][:, inter::2, 0] = 0x32  # up 1 + 1.5 / 4
    experts["w13"][:, inter + 1 :: 2, 0] = 0x44  # up 2 + 2 / 4
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device="cuda")
    x[:, 0], x[:, 1] = 1.0, 0.25
    ids = torch.arange(top_k, dtype=torch.int32, device="cuda").repeat(rows, 1)
    weights = torch.full((rows, top_k), 1 / top_k, device="cuda")
    return experts, x, ids, weights


def test_silu_is_rounded_before_the_product():
    experts, x, ids, weights = _silu_rounding_case(rows=1, num_experts=8, hidden=512)
    ref = _reference(experts, x, ids, weights, inter=128)
    assert torch.equal(ref, torch.ones_like(ref))
    assert torch.equal(_run(experts, x, ids, weights, inter=128).double(), ref)


def _needs_gfx942_scheme():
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
        (256, 2048, 128, 8, None, 32),
        (256, 2048, 256, 8, None, 32),
        (256, 2048, 512, 8, None, 16),
    ],
)
def test_scheme_serves_small_batches_here(
    routed_experts, hidden, inter, top_k, shared, max_rows, monkeypatch
):
    _needs_gfx942_scheme()
    import sglang.kernels.ops.moe.w4a16_small_batch as kernels
    from sglang.kernels.ops.moe import w4a16_grouped
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    # An AITER without the grouped GEMMs, which otherwise take Qwen3.8's experts.
    monkeypatch.setattr(w4a16_grouped, "_aiter_has_grouped_gemms", lambda: False)
    num_experts = routed_experts + (shared or 0)
    scheme, layer = _scheme(
        num_experts, hidden, inter, top_k, num_fused_shared_experts=shared
    )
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
            kernels, "w4a16_small_batch", wraps=kernels.w4a16_small_batch
        ) as calls:
            got = scheme.apply_weights(layer, dispatch).hidden_states
        assert calls.call_count == (rows <= max_rows), rows
        with mock.patch.object(scheme, "_w4a16_small_batch_rows", 0):
            ref = scheme.apply_weights(layer, dispatch).hidden_states
        if rows <= max_rows:
            err = (got.float() - ref.float()).abs().max() / ref.float().abs().max()
            assert err < 2e-2, (rows, float(err))
        else:
            assert torch.equal(got, ref)


def test_a_row_is_the_same_on_both_sides_of_the_cutoff():
    _needs_gfx942_scheme()
    import sglang.kernels.ops.moe.w4a16_small_batch as kernels
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    experts, x, ids, weights = _silu_rounding_case(rows=33)
    scheme, layer = _scheme(256, 2048, 128, 8, experts=experts)
    assert scheme._w4a16_small_batch_rows == 32
    for rows in (32, 33):
        dispatch = StandardDispatchOutput(
            hidden_states=x[:rows],
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=weights[:rows], topk_ids=ids[:rows], router_logits=None
            ),
        )
        with mock.patch.object(
            kernels, "w4a16_small_batch", wraps=kernels.w4a16_small_batch
        ) as calls:
            got = scheme.apply_weights(layer, dispatch).hidden_states
        assert calls.call_count == (rows == 32)
        assert torch.equal(got, torch.ones_like(got)), rows


@pytest.mark.parametrize(
    "reason", ["another shape", "another expert count", "clamp", "deterministic"]
)
def test_scheme_keeps_other_layers_on_triton_kernels(reason):
    _needs_gfx942_scheme()
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe

    clamp = dict(gemm1_alpha=1.702, gemm1_clamp_limit=7.0) if reason == "clamp" else {}
    with mock.patch.object(
        quark_w4a4_mxfp4_moe,
        "batch_invariant_or_deterministic",
        return_value=reason == "deterministic",
    ):
        inter = 640 if reason == "another shape" else 160
        num_experts = 16 if reason == "another expert count" else 512
        scheme, _ = _scheme(num_experts, 2560, inter, 10, **clamp)
    assert scheme._w4a16_small_batch_rows == 0
    assert scheme._w4a16_grouped is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
