"""moe.muse_w4a16_experts_gfx942 against a float64 reference and muse_moe_triton.

Random MXFP4 bytes in the checkpoint's row-major layout: no checkpoint needed.
"""

import functools
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe import muse_w4a16_experts_gfx942 as kernel
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="base-a-jit-kernel-unit", runner_config="amd")

HIDDEN = INTER = 4096
TOP_K, NUM_EXPERTS = 8, 256
EPS, GAIN = 1e-8, 1.0
_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@pytest.fixture(autouse=True, scope="module")
def _gfx942_only():
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("requires gfx942")


# fp4x2 bytes [N, K / 2], the low nibble the even K, and E8M0 codes [N, K / 32],
# as their exact values: f64 [N, K].
def _decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_MAGNITUDES, dtype=torch.float64, device=codes.device)
    value = magnitude[nibbles & 7] * torch.where((nibbles & 8) != 0, -1.0, 1.0)
    return value * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


# One layer's local experts, as MuseSpark1xMxfp4Experts holds them.
def _experts(local: int, scale_codes, seed: int = 0) -> SimpleNamespace:
    g = torch.Generator(device="cuda").manual_seed(seed)
    choices = torch.tensor(scale_codes, dtype=torch.uint8, device="cuda")

    def packed(n, k):
        codes = torch.randint(
            0, 256, (local, n, k // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        picks = torch.randint(
            0, len(scale_codes), (local, n, k // 32), device="cuda", generator=g
        )
        return codes, choices[picks]

    w13, s13 = packed(n=2 * INTER, k=HIDDEN)
    w2, s2 = packed(n=HIDDEN, k=INTER)
    return SimpleNamespace(
        num_local_experts=local,
        w13_weight=w13,
        w13_weight_scale=s13,
        w2_weight=w2,
        w2_weight_scale=s2,
        expert_hidden_size=HIDDEN,
        intermediate_size=INTER,
        a4w4_weights=None,
        native_dropped=False,
        gfx942_w4a16=False,
    )


def _weights(e):
    return e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale


@pytest.fixture(scope="module", params=[64, 32], ids=["ep4", "ep8"])
def experts(request):
    layer = _experts(local=request.param, scale_codes=range(116, 122))
    assert kernel.rejection(*_weights(layer)) is None
    assert kernel.supported(torch.device("cuda", torch.cuda.current_device()))
    return layer


# The same layer as prepare_gfx942_w4a16 leaves it where AITER has the grouped GEMMs:
# the preshuffled copy alone.
@pytest.fixture(scope="module")
def preshuffled(experts):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    if not mxfp4_moe._has_a16w4_grouped_gemms():
        pytest.skip("this AITER has no BF16 x MXFP4 grouped GEMMs")
    layer = SimpleNamespace(**vars(experts))
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        setattr(layer, name, torch.nn.Parameter(getattr(experts, name), False))
    assert mxfp4_moe.prepare_gfx942_w4a16(layer) is None
    assert layer.native_dropped and layer.w13_weight.numel() == 0
    return layer


# topk_ids int32 [rows, 8], distinct in a row, of all 256 experts or of the local ones.
def _route(rows: int, pattern: str, local: int, start: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    if pattern == "same":  # full 16-column slots, several an expert past 16 rows
        ids = start + torch.arange(TOP_K).repeat(rows, 1)
    elif pattern == "local":
        ids = start + torch.stack(
            [torch.randperm(local, generator=g)[:TOP_K] for _ in range(rows)]
        )
    elif pattern == "remote":  # nothing for this rank
        ids = (start + local + torch.arange(TOP_K).repeat(rows, 1)) % NUM_EXPERTS
    else:
        ids = torch.stack(
            [torch.randperm(NUM_EXPERTS, generator=g)[:TOP_K] for _ in range(rows)]
        )
    return ids.to(torch.int32).cuda()


def _x(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()


# The exact per-pair output of the pairs local to the rank: {pair: f64 [4096]},
# rounded to BF16 where the model rounds.
def _reference(layer, x, ids, start: int) -> dict:
    out = {}
    local = ids.long() - start
    for e in range(layer.num_local_experts):
        rows, cols = (local == e).nonzero(as_tuple=True)
        if not len(rows):
            continue
        w13 = _decode(layer.w13_weight[e], layer.w13_weight_scale[e])
        w2 = _decode(layer.w2_weight[e], layer.w2_weight_scale[e])
        gate_up = x[rows].double() @ w13.T
        gate, up = gate_up.split(INTER, dim=-1)
        act = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).double()
        y = act @ w2.T
        for i, (t, j) in enumerate(zip(rows.tolist(), cols.tolist())):
            out[TOP_K * t + j] = y[i]
    return out


@pytest.mark.parametrize(
    "rows,pattern",
    [(1, "local"), (1, "rand"), (2, "same"), (8, "rand"), (17, "same"), (33, "local"),
     (64, "rand"), (64, "same"), (100, "rand"), (512, "rand"), (512, "same")],
)  # fmt: skip
def test_pairs_match_a_float64_reference(experts, rows, pattern):
    start = experts.num_local_experts  # rank 1
    ids = _route(rows, pattern, experts.num_local_experts, start, seed=rows)
    x = _x(rows, seed=100 + rows)
    y = kernel.muse_w4a16_experts_gfx942(x, ids, start, *_weights(experts))
    want = _reference(experts, x, ids, start)
    assert want or pattern == "rand"
    for pair, row in want.items():
        error = (y[pair].double() - row).norm() / row.norm()
        assert error < 4e-3, (pair, float(error))


@pytest.mark.parametrize("rows,pattern", [(1, "local"), (2, "same"), (16, "rand"), (33, "local"), (100, "same")])  # fmt: skip
def test_the_preshuffled_layout_gives_the_same_values(
    experts, preshuffled, rows, pattern
):
    start = experts.num_local_experts
    ids = _route(rows, pattern, experts.num_local_experts, start, seed=rows)
    x = _x(rows, seed=100 + rows)
    w13, w2, s13, s2 = preshuffled.a4w4_weights
    y = kernel.muse_w4a16_experts_gfx942(
        x, ids, start, w13, s13, w2, s2, preshuffled=True
    )
    for pair, row in _reference(experts, x, ids, start).items():
        assert (y[pair].double() - row).norm() / row.norm() < 4e-3, pair


@pytest.mark.parametrize(
    "rows,pattern",
    [(17, "rand"), (64, "same"), (65, "local"), (256, "rand"), (300, "rand"), (2049, "rand")],
)  # fmt: skip
def test_grouped_gemm_pairs_match_a_float64_reference(
    experts, preshuffled, rows, pattern
):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    start = experts.num_local_experts
    ids = _route(rows, pattern, experts.num_local_experts, start, seed=rows)
    x = _x(rows, seed=100 + rows)
    scores = torch.rand((rows, TOP_K), device="cuda") + 0.05  # not applied here
    y = mxfp4_moe._a16w4_grouped_experts(x, scores, ids, preshuffled, start)
    for pair, row in _reference(experts, x, ids, start).items():
        assert (y[pair].double() - row).norm() / row.norm() < 4e-3, pair


def test_loading_builds_the_gemm_tile_of_every_batch_size(preshuffled, monkeypatch):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    built, run = set(), mxfp4_moe._a16w4_grouped_experts

    def record(x, *args, **kwargs):
        built.add(mxfp4_moe._a16w4_tile(x.shape[0]))
        return run(x, *args, **kwargs)

    monkeypatch.setattr(mxfp4_moe, "_a16w4_grouped_experts", record)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as while the model loads
    try:
        mxfp4_moe.build_a16w4_gemms(preshuffled)
    finally:
        torch.set_default_dtype(default)
    small = mxfp4_moe.GFX942_PRESHUFFLED_SMALL_ROWS
    assert built == {mxfp4_moe._a16w4_tile(m) for m in range(small + 1, 8193)}


@pytest.mark.parametrize("rows", [1, 8, 64])
def test_one_hot_activations_read_every_weight_exactly(rows):
    # W13 whose gate rows are 64 at K = row and whose up rows are the identity: with
    # x = e_k the SwiGLU is 64 at K k alone, so y is 64 times a column of W2, exactly.
    layer = _experts(local=32, scale_codes=(2, 3, 120, 121, 239, 240), seed=1)
    n = torch.arange(INTER, device="cuda")
    one = (2 << (4 * (n % 2))).to(torch.uint8)  # E2M1 code 2 is 1.0
    layer.w13_weight.zero_()
    layer.w13_weight[:, n, n // 2] = one
    layer.w13_weight[:, INTER + n, n // 2] = one
    layer.w13_weight_scale[:, :INTER] = 133  # 2^6
    layer.w13_weight_scale[:, INTER:] = 127
    assert kernel.rejection(*_weights(layer)) is None
    g = torch.Generator().manual_seed(rows)
    for turn in range(4):
        ids = _route(rows, "local", 32, 0, seed=turn)
        hot = torch.randint(0, HIDDEN, (rows,), generator=g).cuda()
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        x[torch.arange(rows), hot] = 1.0
        y = kernel.muse_w4a16_experts_gfx942(x, ids, 0, *_weights(layer))
        for t in range(rows):
            for j in range(TOP_K):
                e = int(ids[t, j])
                w2 = _decode(layer.w2_weight[e], layer.w2_weight_scale[e])
                assert torch.equal(y[TOP_K * t + j].double(), 64.0 * w2[:, hot[t]])


@pytest.fixture(params=["stored", "preshuffled"])
def layer(request, experts):
    if request.param == "stored":
        return experts
    return request.getfixturevalue("preshuffled")


@pytest.mark.parametrize("rows", [16, 64])
def test_a_batch_without_local_experts_is_zero(layer, rows):
    # No pair is local: the finalize must read none of the uninitialized rows.
    start = layer.num_local_experts
    x = _x(rows, seed=3)
    ids = _route(rows, "remote", layer.num_local_experts, start, seed=3)
    scores = torch.full((rows, TOP_K), 0.125, device="cuda")
    out = _run_entry(layer, x, scores, ids, start)
    assert torch.equal(out, torch.zeros_like(out))


# Cached, so that no host tensor is made under graph capture.
@functools.cache
def _norm_weight() -> torch.Tensor:
    g = torch.Generator().manual_seed(9)
    return (0.1 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16).cuda()


def _run_entry(layer, x, scores, ids, start):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    return mxfp4_moe.run_gfx942_w4a16(
        x, scores, ids, layer, start, _norm_weight(), EPS, GAIN, True
    )


def _run_triton(layer, x, scores, ids, start, gain=GAIN):
    from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

    return muse_moe_triton(
        x, scores, ids, layer.w13_weight, layer.w2_weight, start, _norm_weight(),
        eps=EPS, post_norm_gain=gain, w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
    )  # fmt: skip


@pytest.mark.parametrize("rows", [1, 4, 16, 64, 129, 512])
def test_layer_output_matches_the_triton_path(experts, layer, rows):
    start = experts.num_local_experts
    ids = _route(rows, "rand", experts.num_local_experts, start, seed=20 + rows)
    ids[:, 0] = start + torch.arange(rows, device="cuda") % experts.num_local_experts
    ids[:, 1:][ids[:, 1:] == ids[:, :1]] = (start - 1) % NUM_EXPERTS
    scores = torch.rand((rows, TOP_K), device="cuda") + 0.05
    x = _x(rows, seed=30 + rows)
    got = _run_entry(layer, x, scores, ids, start).float()
    want = _run_triton(experts, x, scores, ids, start).float()
    assert (got - want).norm() / want.norm() < 6e-3


@pytest.mark.parametrize("rows", [1, 8, 64, 200, 300])
def test_cuda_graph_replays_are_bit_identical_to_eager(layer, rows):
    # Routing that changes between replays catches a table baked in at capture.
    local, start = layer.num_local_experts, layer.num_local_experts
    scores = torch.rand((rows, TOP_K), device="cuda") + 0.05
    x, ids = _x(rows, seed=0), _route(rows, "rand", local, start, seed=0)
    _run_entry(layer, x, scores, ids, start)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run_entry(layer, x, scores, ids, start)
    for step, pattern in enumerate(("rand", "same", "local", "remote", "rand")):
        x.copy_(_x(rows, seed=40 + step))
        ids.copy_(_route(rows, pattern, local, start, seed=50 + step))
        graph.replay()
        torch.cuda.synchronize()
        eager = _run_entry(layer, x.clone(), scores, ids.clone(), start)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16)), pattern


@pytest.mark.parametrize(
    "change", ["experts", "shape", "stride", "scale 1", "scale 253"]
)
def test_what_the_kernel_does_not_cover_is_rejected(change):
    layer = _experts(local=2, scale_codes=(2, 252))
    w13, s13, w2, s2 = _weights(layer)
    assert kernel.rejection(w13, s13, w2, s2) is None
    if change == "experts":
        w13 = w13[:1].expand(kernel.MAX_EXPERTS + 1, -1, -1)
    elif change == "shape":
        w2 = w2[:, : HIDDEN // 2]
    elif change == "stride":
        w13 = w13.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        s2 = s2.clone()
        s2[1, 5, 7] = int(change.split()[1])
    assert kernel.rejection(w13, s13, w2, s2) is not None


def test_a_build_that_fails_is_not_retried(monkeypatch):
    builds = []

    def broken_build(device, preshuffled):
        builds.append(device)
        raise RuntimeError("no compiler")

    monkeypatch.setattr(kernel, "_build", broken_build)
    monkeypatch.setattr(kernel, "_compiled", {})
    assert not kernel.supported("cuda:0")
    assert not kernel.supported("cuda:0")
    assert len(builds) == 1


def test_deterministic_inference_keeps_triton(monkeypatch):
    from sglang.srt.layers.quantization import mxfp8_input
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    monkeypatch.setattr(mxfp8_input, "batch_invariant_or_deterministic", lambda: True)
    layer = _experts(local=2, scale_codes=(120,))
    layer.gfx942_w4a16 = True  # as an earlier load left it
    assert mxfp4_moe.prepare_gfx942_w4a16(layer) == "deterministic inference"
    assert not layer.gfx942_w4a16 and not layer.native_dropped


def test_preparing_again_keeps_the_preshuffled_copy(preshuffled):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    weights = preshuffled.a4w4_weights
    assert mxfp4_moe.prepare_gfx942_w4a16(preshuffled) is None
    assert preshuffled.a4w4_weights is weights
    assert mxfp4_moe.gfx942_w4a16_applies(preshuffled, 4096)


# A MoE layer as MuseSparkTextForCausalLM._prepare_gfx942_w4a16 reads it.
def _moe(num_experts: int = NUM_EXPERTS) -> SimpleNamespace:
    from sglang.srt.rocm_muse_spark.model import MuseSpark1xMxfp4Experts

    stored = _experts(local=2, scale_codes=(120,))
    with torch.device("meta"):
        experts = MuseSpark1xMxfp4Experts(2, HIDDEN, INTER)
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        setattr(experts, name, torch.nn.Parameter(getattr(stored, name), False))
    return SimpleNamespace(
        experts=experts, num_experts=num_experts, top_k=TOP_K, tp_size=4, ep_size=4
    )


def test_updates_and_exports_are_refused_once_the_stored_copy_is_gone(monkeypatch):
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.model_executor.model_runner_components.weight_exporter import (
        WeightExporter,
    )
    from sglang.srt.rocm_muse_spark import mxfp4_moe
    from sglang.srt.rocm_muse_spark.model import MuseSparkTextForCausalLM

    if not mxfp4_moe._has_a16w4_grouped_gemms():
        pytest.skip("this AITER has no BF16 x MXFP4 grouped GEMMs")
    monkeypatch.delenv("MUSE_MOE_BACKEND", raising=False)
    moe = _moe()
    MuseSparkTextForCausalLM._prepare_gfx942_w4a16([moe])
    assert moe.experts.native_dropped
    refusal = weight_updater._unsupported_derived_weight_cache_error(moe.experts)
    assert "MUSE_MOE_BACKEND=triton" in refusal
    exporter = WeightExporter(
        tp_rank=0,
        tp_size=1,
        gpu_id=0,
        get_model_path=lambda: "",
        get_model=lambda: moe.experts,
    )
    assert exporter._weight_export_unsupported_reason() == refusal


def test_a_model_without_256_experts_keeps_triton(monkeypatch):
    from sglang.srt.rocm_muse_spark.model import MuseSparkTextForCausalLM

    monkeypatch.delenv("MUSE_MOE_BACKEND", raising=False)
    moe = _moe(num_experts=512)
    MuseSparkTextForCausalLM._prepare_gfx942_w4a16([moe])
    assert not moe.experts.gfx942_w4a16 and moe.experts.w13_weight.numel()


def test_grouped_gemms_that_do_not_build_leave_the_stored_layout(monkeypatch):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    builds = []

    def broken_build(experts):
        builds.append(experts)
        raise RuntimeError("no compiler")

    monkeypatch.setattr(mxfp4_moe, "_has_a16w4_grouped_gemms", lambda: True)
    monkeypatch.setattr(mxfp4_moe, "_a16w4_gemms_built", {})
    monkeypatch.setattr(mxfp4_moe, "build_a16w4_gemms", broken_build)
    for _ in range(2):
        layer = _experts(local=2, scale_codes=(120,))
        assert mxfp4_moe.prepare_gfx942_w4a16(layer) is None
        assert layer.w13_weight.numel() and layer.a4w4_weights is None
        assert not layer.native_dropped
        assert mxfp4_moe.gfx942_w4a16_applies(layer, 1)
    assert len(builds) == 1


def test_batches_over_the_gemms_row_limit_run_in_parts(preshuffled, monkeypatch):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    monkeypatch.setattr(mxfp4_moe, "_A16W4_MAX_ROWS", 256)
    start, rows = preshuffled.num_local_experts, 600
    x = _x(rows, seed=60)
    ids = _route(rows, "rand", preshuffled.num_local_experts, start, seed=60)
    scores = torch.rand((rows, TOP_K), device="cuda") + 0.05
    out = _run_entry(preshuffled, x, scores, ids, start)
    parts = [slice(0, 256), slice(256, 512), slice(512, rows)]
    want = [_run_entry(preshuffled, x[p], scores[p], ids[p], start) for p in parts]
    assert torch.equal(out, torch.cat(want))


def test_the_grouped_gemms_reject_other_dtypes(preshuffled):
    start = preshuffled.num_local_experts
    ids = _route(64, "rand", preshuffled.num_local_experts, start, seed=61)
    scores = torch.rand((64, TOP_K), device="cuda")
    with pytest.raises(ValueError, match="only BF16"):
        _run_entry(preshuffled, _x(64, seed=61).float(), scores, ids, start)


def test_without_the_grouped_gemms_the_stored_layout_stays(monkeypatch):
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    monkeypatch.setattr(mxfp4_moe, "_has_a16w4_grouped_gemms", lambda: False)
    layer = _experts(local=2, scale_codes=(120,))
    assert mxfp4_moe.prepare_gfx942_w4a16(layer) is None
    assert layer.w13_weight.numel() and not layer.native_dropped
    limit = mxfp4_moe.GFX942_W4A16_MAX_ROWS
    assert mxfp4_moe.gfx942_w4a16_applies(layer, limit)
    assert not mxfp4_moe.gfx942_w4a16_applies(layer, limit + 1)


# With the stored layout only up to the kernel's row limit; preshuffled, always.
@pytest.mark.parametrize("shuffled", [False, True], ids=["stored", "preshuffled"])
@pytest.mark.parametrize("rows", [1, 192, 193])
def test_forward_takes_the_gfx942_kernels(experts, rows, shuffled, monkeypatch):
    from sglang.srt.rocm_muse_spark import mxfp4_moe
    from sglang.srt.rocm_muse_spark.model import MuseSpark1xMxfp4Experts

    if not shuffled:
        monkeypatch.setattr(mxfp4_moe, "_has_a16w4_grouped_gemms", lambda: False)
    elif not mxfp4_moe._has_a16w4_grouped_gemms():
        pytest.skip("this AITER has no BF16 x MXFP4 grouped GEMMs")
    monkeypatch.delenv("MUSE_MOE_BACKEND", raising=False)
    local = start = experts.num_local_experts
    with torch.device("meta"):
        layer = MuseSpark1xMxfp4Experts(local, HIDDEN, INTER)
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        weight = torch.nn.Parameter(getattr(experts, name), requires_grad=False)
        setattr(layer, name, weight)
    assert mxfp4_moe.prepare_gfx942_w4a16(layer) is None
    assert layer.native_dropped == shuffled

    calls = []
    run = mxfp4_moe.run_gfx942_w4a16
    monkeypatch.setattr(
        mxfp4_moe, "run_gfx942_w4a16", lambda *a: calls.append(1) or run(*a)
    )
    x, ids = _x(rows, seed=60), _route(rows, "local", local, start, seed=60)
    ids[:, 0] = -1  # no expert: adds nothing
    scores = torch.rand((rows, TOP_K), device="cuda") + 0.05
    norm = SimpleNamespace(weight=_norm_weight(), eps=EPS)
    got = layer(x, scores, ids, start, norm).float()
    assert len(calls) == (shuffled or rows <= mxfp4_moe.GFX942_W4A16_MAX_ROWS)
    want = _run_triton(
        experts, gain=0.0, x=x, scores=scores, ids=ids, start=start
    ).float()
    assert (got - want).norm() / want.norm() < 6e-3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
