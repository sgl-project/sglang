"""w4a16_grouped (AITER's BF16 x MXFP4 grouped GEMMs) against a float64 reference."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="base-a-jit-kernel-unit", runner_config="amd")

_hip = current_arch().hip
if _hip is None or _hip.gcn_arch != "gfx942":
    pytest.skip("gfx942 only", allow_module_level=True)
pytest.importorskip("triton_kernels")

from sglang.kernels.ops.moe import w4a16_grouped  # noqa: E402

if not w4a16_grouped._aiter_has_grouped_gemms():
    pytest.skip("this AITER has no A16W4 grouped GEMMs", allow_module_level=True)

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
HIDDEN, EXPERTS, TOP_K = 2560, 24, 11


def _decode(packed, scales):
    """fp4x2 [E, N, K / 2] and E8M0 [E, N, K / 32] -> float64 [E, N, K]."""
    table = torch.tensor(FP4 + [-v for v in FP4], dtype=torch.float64, device="cuda")
    p = packed.to(torch.int64)
    values = torch.stack([table[p & 15], table[p >> 4]], dim=-1).flatten(-2)
    return values * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


def _experts(inter, seed=0, num_experts=EXPERTS):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    return {
        "w13": u8((num_experts, 2 * inter, HIDDEN // 2)),
        "s13": u8((num_experts, 2 * inter, HIDDEN // 32), 118, 124),
        "w2": u8((num_experts, HIDDEN, inter // 2)),
        "s2": u8((num_experts, HIDDEN, inter // 32), 118, 124),
    }


def _batch(rows, seed=0, num_experts=EXPERTS):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, HIDDEN, device="cuda", generator=g) * 0.5).bfloat16()
    ids = torch.rand(rows, num_experts, device="cuda", generator=g).argsort(1)[
        :, :TOP_K
    ]
    return x, ids.int(), torch.rand(rows, TOP_K, device="cuda", generator=g)


def _reference(experts, x, ids, weights, inter):
    w13 = _decode(experts["w13"], experts["s13"])
    w2 = _decode(experts["w2"], experts["s2"])
    out = torch.zeros(x.shape, dtype=torch.float64, device="cuda")
    for e in range(len(w13)):
        t, j = torch.nonzero(ids == e, as_tuple=True)
        gate_up = (x[t].double() @ w13[e].T).bfloat16().double()
        act = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
        y = act.bfloat16().double() @ w2[e].T
        out.index_add_(0, t, y * weights[t, j].double()[:, None])
    return out


def _assert_close(got, ref):
    err = (got.double() - ref).norm() / ref.norm()
    assert err < 1e-2, float(err)


# Both sides of every switch: small-batch kernel, then each tile of _SHAPES.
@pytest.mark.parametrize("inter", [160, 320])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 12, 13, 64, 256, 257, 1536, 1537])
def test_matches_float64_reference(inter, rows):
    experts = _experts(inter, seed=rows)
    layer = w4a16_grouped.prepare(**experts)
    batch = _batch(rows, seed=rows)
    got = w4a16_grouped.w4a16_grouped_experts(layer, *batch)
    assert got.dtype == torch.bfloat16 and got.shape == (rows, HIDDEN)
    _assert_close(got, _reference(experts, *batch, inter))


# (gate, up) alternate between (2, 1.375) and (1.25, 2.5), and the down rows subtract the
# two activations. Both are 2.421875 when only the product is rounded, as in AITER's GEMM;
# a kernel that also rounds SiLU gets 2.4375 for the second, and 0.015625 a pair of columns.
@pytest.mark.parametrize("inter", [160, 320])
def test_silu_rounds_alike_on_both_sides_of_the_small_batch_limit(inter):
    shapes = {"w13": (2 * inter, HIDDEN // 2), "s13": (2 * inter, HIDDEN // 32)}
    shapes |= {"w2": (HIDDEN, inter // 2), "s2": (HIDDEN, inter // 32)}
    fill = {"w13": 0, "s13": 127, "w2": 0x2A, "s2": 127}  # w2: -1, +1
    experts = {
        k: torch.full((EXPERTS, *shape), fill[k], dtype=torch.uint8, device="cuda")
        for k, shape in shapes.items()
    }
    # The first byte holds the weights of x[0] = 1 (low nibble) and x[1] = 0.25.
    experts["w13"][:, 0:inter:2, 0] = 0x04  # gate 2
    experts["w13"][:, 1:inter:2, 0] = 0x22  # gate 1 + 1 / 4
    experts["w13"][:, inter::2, 0] = 0x32  # up 1 + 1.5 / 4
    experts["w13"][:, inter + 1 :: 2, 0] = 0x44  # up 2 + 2 / 4
    layer = w4a16_grouped.prepare(**experts)
    for rows in (layer.small_rows, layer.small_rows + 1):
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        x[:, 0], x[:, 1] = 1.0, 0.25
        ids = torch.arange(TOP_K, dtype=torch.int32, device="cuda").repeat(rows, 1)
        weights = torch.full((rows, TOP_K), 1 / TOP_K, device="cuda")
        got = w4a16_grouped.w4a16_grouped_experts(layer, x, ids, weights)
        assert torch.count_nonzero(got) == 0, rows


# topk.py fills a graph's padding rows on ROCm with expert 0 at weight 0. The sort keeps
# one of those pairs, and nothing writes the others.
@pytest.mark.parametrize("rows", [2, 40, 600])
def test_padding_rows_are_zero(rows):
    layer = w4a16_grouped.prepare(**_experts(160))
    x, ids, weights = _batch(rows)
    want = w4a16_grouped.w4a16_grouped_experts(layer, x, ids, weights)
    ids[rows // 2 :] = 0
    weights[rows // 2 :] = 0
    # Freed NaN blocks of the buffer's size, so that an unwritten pair shows.
    size = (rows * TOP_K, HIDDEN)
    dirty = [x.new_full(size, float("nan")) for _ in range(4)]
    del dirty
    got = w4a16_grouped.w4a16_grouped_experts(layer, x, ids, weights)
    assert torch.equal(got[: rows // 2], want[: rows // 2])
    assert torch.count_nonzero(got[rows // 2 :]) == 0


def test_long_batch_runs_in_passes(monkeypatch):
    layer = w4a16_grouped.prepare(**_experts(160))
    batch = _batch(300)
    whole = w4a16_grouped.w4a16_grouped_experts(layer, *batch)
    monkeypatch.setattr(w4a16_grouped, "MAX_PASS_ROWS", 128)
    parts = w4a16_grouped.w4a16_grouped_experts(layer, *batch)
    _assert_close(parts, whole.double())


@pytest.mark.parametrize("rows", [1, 48])
def test_cuda_graph_replay_is_bit_identical_to_eager(rows):
    layer = w4a16_grouped.prepare(**_experts(160))
    batch = _batch(rows)
    eager = w4a16_grouped.w4a16_grouped_experts(layer, *batch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = w4a16_grouped.w4a16_grouped_experts(layer, *batch)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)


def test_other_shapes_are_not_covered():
    experts = _experts(160)
    narrow = {k: v[:, :1280] if k in ("w2", "s2") else v for k, v in experts.items()}
    assert w4a16_grouped.prepare(**narrow) is None


def _scheme(experts, dtype):
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        QuarkW4A4MXFp4MoE,
    )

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
        param = torch.nn.Parameter(experts[key].clone(), requires_grad=False)
        layer.register_parameter(name, param)
    config = MoeRunnerConfig(
        activation="silu",
        top_k=TOP_K,
        num_fused_shared_experts=1,
        params_dtype=dtype,
    )
    scheme.create_moe_runner(layer, config)
    scheme.process_weights_after_loading(layer)
    return scheme, layer


def _apply(scheme, layer, x, ids, weights):
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    topk = StandardTopKOutput(topk_weights=weights, topk_ids=ids, router_logits=None)
    dispatch = StandardDispatchOutput(
        hidden_states=x, hidden_states_scale=None, topk_output=topk
    )
    return scheme.apply_weights(layer, dispatch).hidden_states


def test_scheme_serves_qwen38_from_the_one_copy():
    experts = _experts(160, num_experts=513)
    scheme, layer = _scheme(experts, torch.bfloat16)
    assert scheme._w4a16_grouped is not None
    assert not hasattr(scheme, "w13_triton_weight") and not list(layer.parameters())
    for rows in (0, 4, 100):
        x, ids, weights = _batch(rows, num_experts=513)
        got = _apply(scheme, layer, x, ids, weights)
        assert got.shape == (rows, HIDDEN)
        if rows:
            _assert_close(got, _reference(experts, x, ids, weights, 160))


# gate = x[0] - x[1] is 2^-10 in FP16 and 0 in BF16; up = x[2] = 1; W2 scales by 1024.
# So every output is 1024 * silu(2^-10) = 0.5 in FP16, and 0 once x is rounded to BF16.
@pytest.mark.parametrize("inter", [160, 320])
def test_fp16_model_keeps_triton_kernels_and_its_precision(inter, monkeypatch):
    num_experts = 513
    experts = {
        "w13": torch.zeros((num_experts, 2 * inter, HIDDEN // 2), dtype=torch.uint8),
        "s13": torch.full((num_experts, 2 * inter, HIDDEN // 32), 127),
        "w2": torch.zeros((num_experts, HIDDEN, inter // 2), dtype=torch.uint8),
        "s2": torch.full((num_experts, HIDDEN, inter // 32), 137),
    }
    experts["w13"][:, :inter, 0] = 0xA2  # +x[0] - x[1]
    experts["w13"][:, inter:, 1] = 0x02  # +x[2]
    experts["w2"][:, :, 0] = 0x02  # one intermediate column
    experts = {k: v.to("cuda", torch.uint8) for k, v in experts.items()}
    scheme, layer = _scheme(experts, torch.float16)
    assert scheme._w4a16_grouped is None

    import sglang.kernels.ops.moe.w4a16_small_batch as small_batch

    def unexpected(*args, **kwargs):
        raise AssertionError("a BF16 kernel served an FP16 batch")

    monkeypatch.setattr(w4a16_grouped, "w4a16_grouped_experts", unexpected)
    monkeypatch.setattr(small_batch, "w4a16_small_batch", unexpected)
    # Both sides of the BF16 path's switches: 4 / 5 rows at 320 columns, 12 / 13 at 160.
    for rows in (1, 4, 5, 12, 13):
        x = torch.zeros((rows, HIDDEN), dtype=torch.float16, device="cuda")
        x[:, 0], x[:, 1], x[:, 2] = 1 + 2**-10, 1.0, 1.0
        ids = torch.arange(TOP_K, dtype=torch.int32, device="cuda").repeat(rows, 1)
        weights = torch.zeros((rows, TOP_K), device="cuda")
        weights[:, 0] = 1.0
        got = _apply(scheme, layer, x, ids, weights)
        assert got.dtype == torch.float16
        assert torch.equal(got, torch.full_like(got, 0.5)), rows


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
