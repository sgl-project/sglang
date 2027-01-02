"""SGLANG_INKLING2_FLYDSL_DECODE: decode batches of an EP8 rank of Inkling-2-Small's MXFP4 expert layers on the
FlyDSL decode MoE (inkling2_flydsl_decode) against the fused front and AITER's two stages, on one layer prepared
as at load (synthetic NVFP4 checkpoint requantized to MXFP4, AITER's in-tree tuned rows installed)."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: a gfx950 FlyDSL kernel behind an env flag of the Inkling2 ROCm path
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)
_needs_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="The FlyDSL decode MoE is gfx950 code",
)

HIDDEN, INTER, GLOBAL_EXPERTS, LOCAL_EXPERTS, EP_RANK = 4608, 2304, 384, 48, 3
GATE_CAP, UP_CAP, ROUTE_SCALE = 4.0, 25.0, 2.5
# FlyDSL vs the fused front: the same MX quantization of x and of the intermediate; both accumulate stage 2 into
# bf16 atomically, in different orders. Measured on MI355X: 0.0027-0.0035 (mixed), 0.0038-0.0050 (crowded).
REL_BOUND = 0.01


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def _checkpoint(seed):
    """Synthetic NVFP4 experts of one EP8 rank in the checkpoint layout (w13 rows interleaved gate, up)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        out[name + "_weight"] = torch.randint(
            0, 256, (LOCAL_EXPERTS, n, k // 2), device="cuda", dtype=torch.uint8, generator=g
        )  # fmt: skip
        out[name + "_scale"] = (
            torch.rand(LOCAL_EXPERTS, n, k // 16, device="cuda", generator=g) * 2 + 0.25
        ).to(torch.float8_e4m3fn)
        out[name + "_amax"] = (
            torch.rand(LOCAL_EXPERTS, device="cuda", generator=g) + 0.5
        )
        out[name + "_outer_scale_denominator"] = torch.full(
            (1,), 6.0 * 448.0 * 40.0, device="cuda"
        )
    return out


def _layer(ck, flydsl):
    """An Inkling2Experts stand-in loaded in checkpoint order and prepared for AITER, with the flag on or off."""
    from sglang.srt.environ import envs
    from sglang.srt.models.inkling_common import inkling2_moe_hip

    experts = SimpleNamespace(
        **{k: torch.nn.Parameter(v.clone(), requires_grad=False) for k, v in ck.items()},
        aiter_layout=True, aiter_moe=None, aiter_staged={},
        in_mfma_order=lambda name: False, gate_cap=GATE_CAP, up_cap=UP_CAP, num_global_experts=GLOBAL_EXPERTS,
        ep_rank=EP_RANK, ep_size=1, top_k=8,
    )  # fmt: skip
    with envs.SGLANG_INKLING2_FLYDSL_DECODE.override(flydsl):
        inkling2_moe_hip.prepare_experts(experts)
    return experts


@pytest.fixture(scope="module")
def layers(tmp_path_factory):
    """The same layer prepared with the flag off and on; AITER's in-tree tuned rows installed as at server start,
    so that the fused front covers the layer."""
    pytest.importorskip("aiter")
    pytest.importorskip("flydsl")
    import aiter.fused_moe as fused_moe

    from sglang.srt.utils.aiter_tuned_tables import TABLES, install_intree_table

    table = next(t for t in TABLES if t.env == "AITER_CONFIG_FMOE")
    with pytest.MonkeyPatch.context() as patch:
        if table.env in os.environ:
            patch.setenv(table.env, os.environ[table.env])
        else:
            patch.delenv(table.env, raising=False)
        patch.setattr(fused_moe, "cfg_2stages", None)
        fused_moe.get_2stage_cfgs.cache_clear()
        install_intree_table(
            table, table.csv_paths(), out_dir=str(tmp_path_factory.mktemp("fmoe"))
        )
        with torch.no_grad():
            ck = _checkpoint(seed=0)
            off, on = _layer(ck, flydsl=False), _layer(ck, flydsl=True)
        assert off.aiter_moe.front is not None and not off.aiter_moe.flydsl_decode
        assert on.aiter_moe.flydsl_decode
        yield off, on
    fused_moe.get_2stage_cfgs.cache_clear()


def _gate(case, seed):
    """Inkling2Gate's decode inputs: the router's k-group partials (5 at hidden 4608), a bias and the route scale.
    mixed: 4 routes per token to this rank's first experts, the rest by the logits; crowded: every route local
    (40+ active local experts at 16 tokens); remote: none local."""
    from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials

    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = (
        torch.randn(GLOBAL_EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02
    ).bfloat16()
    bias = torch.randn(GLOBAL_EXPERTS, device="cuda", generator=g) * 0.01
    start = EP_RANK * LOCAL_EXPERTS
    shift, count = {
        "mixed": (2.0, 4),
        "crowded": (2.0, LOCAL_EXPERTS),
        "remote": (-2.0, LOCAL_EXPERTS),
    }[case]
    bias[start : start + count] += shift
    return SimpleNamespace(
        partials=lambda x: linear_k_group_partials(x, weight), bias=bias,
        _one=torch.ones((), device="cuda"), route_scale=ROUTE_SCALE, topk=8,
    )  # fmt: skip


def _rel(out, ref):
    return ((out.double() - ref.double()).norm() / ref.double().norm()).item()


def test_flydsl_decode_is_off_by_default():
    """With the flag off, the decision reads nothing of the layer (and imports nothing)."""
    from sglang.srt.environ import envs
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    with envs.SGLANG_INKLING2_FLYDSL_DECODE.override(False):
        assert not inkling2_moe_aiter._flydsl_decode(None, None)


@pytest.mark.parametrize(
    "changed",
    [
        dict(front=None),  # no fused front for the layer: AITER's unfused path
        dict(
            gate_mode="interleave", w13=(48, 2 * INTER, HIDDEN), w2=(48, HIDDEN, INTER)
        ),  # MXFP8
        dict(w13=(96, 2 * INTER, HIDDEN // 2), w2=(96, HIDDEN, INTER // 2)),  # EP4
        dict(num_global_experts=256),
        dict(gate_cap=0.0),
    ],
)
def test_flydsl_decode_only_for_its_shape(changed):
    from sglang.srt.environ import envs
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    layer = {
        "front": object(), "gate_mode": "separated", "w13": (48, 2 * INTER, HIDDEN // 2),
        "w2": (48, HIDDEN, INTER // 2), "num_global_experts": GLOBAL_EXPERTS, "gate_cap": GATE_CAP, "up_cap": UP_CAP,
        **changed,
    }  # fmt: skip
    state = SimpleNamespace(
        front=layer["front"], gate_mode=layer["gate_mode"],
        w13=torch.empty(layer["w13"], device="meta"), w2=torch.empty(layer["w2"], device="meta"),
    )  # fmt: skip
    experts = SimpleNamespace(
        num_global_experts=layer["num_global_experts"], gate_cap=layer["gate_cap"], up_cap=layer["up_cap"]
    )  # fmt: skip
    with envs.SGLANG_INKLING2_FLYDSL_DECODE.override(True):
        assert not inkling2_moe_aiter._flydsl_decode(experts, state)


@_needs_gfx950
@pytest.mark.parametrize("case", ["mixed", "crowded", "remote"])
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_flydsl_decode_matches_fused_front(layers, tokens, case):
    """The FlyDSL decode MoE against the fused front and AITER's stages on the same layer and router inputs; rows
    of tokens without a local route are zero on both."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    off, on = layers
    gate = _gate(case, seed=tokens)
    g = torch.Generator(device="cuda").manual_seed(100 + tokens)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    expected = inkling2_moe_aiter.forward_fused_front(off, gate, x, combine=True)
    out = inkling2_moe_aiter.forward_fused_front(on, gate, x, combine=True)
    assert out.shape == x.shape and out.dtype == x.dtype and torch.isfinite(out).all()
    if case == "remote":
        assert (out == 0).all() and (expected == 0).all()
        return
    assert _rel(out, expected) < REL_BOUND, _rel(out, expected)
    rows = inkling2_moe_aiter.forward_fused_front(on, gate, x, combine=False)
    assert rows.top_k == 0 and _rel(rows.rows, out) < REL_BOUND


@_needs_gfx950
# one token count per weight kernel: front, front with stage 2, wide tokens, wide tokens with stage 2
@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
def test_flydsl_decode_weighs_routes_whose_sigmoids_underflow(layers, tokens):
    """Finite logits far below FP32's exp range keep the expert weights finite, as the fused front does."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    off, on = layers
    gate = _gate("mixed", seed=tokens)
    g = torch.Generator(device="cuda").manual_seed(200 + tokens)
    # logits near -100: exp(-logit) overflows FP32, every sigmoid is 0 and routes follow the bias
    logits = -100 - 4 * torch.rand(tokens, GLOBAL_EXPERTS, device="cuda", generator=g)
    partials = torch.stack([logits, *[torch.zeros_like(logits)] * 4])

    def fixed_partials(x):
        return partials

    gate.partials = fixed_partials
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    expected = inkling2_moe_aiter.forward_fused_front(off, gate, x, combine=True)
    out = inkling2_moe_aiter.forward_fused_front(on, gate, x, combine=True)
    assert torch.isfinite(expected).all()
    assert torch.isfinite(out).all()
    assert _rel(out, expected) < REL_BOUND, _rel(out, expected)


@_needs_gfx950
def test_flydsl_decode_replays_in_a_cuda_graph(layers):
    """A decode batch captured after load replays new inputs and routing (x and the router bias rewritten in place)
    as the fused front computes them eagerly."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    off, on = layers
    gate = _gate("crowded", seed=7)
    x = torch.randn(16, HIDDEN, device="cuda").bfloat16()
    inkling2_moe_aiter.forward_fused_front(on, gate, x, combine=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = inkling2_moe_aiter.forward_fused_front(on, gate, x, combine=True)
    for case in ("mixed", "crowded", "mixed"):
        x.copy_(torch.randn_like(x))
        gate.bias.copy_(_gate(case, seed=8).bias)
        graph.replay()
        expected = inkling2_moe_aiter.forward_fused_front(off, gate, x, combine=True)
        assert _rel(out, expected) < REL_BOUND, (case, _rel(out, expected))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
