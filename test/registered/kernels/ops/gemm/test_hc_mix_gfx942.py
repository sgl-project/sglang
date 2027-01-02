"""hc_mix_gfx942 against a float64 reference and through ``GatedResidual.mix``."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix_gfx942 import (
    HC_MIX_GFX942_MAX_ROWS,
    hc_mix_gfx942,
    hc_mix_gfx942_supported,
)
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942_supported()),
    reason="the HC mix kernels run on gfx942 only",
)

HC = 4
HS = 2560
LOWRANK = 320
ROWS = [1, 2, 3, 4, 8, 16, 17, 32, 33, HC_MIX_GFX942_MAX_ROWS]


def _inputs(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Scale branch b by b + 1 so a kernel that mixes up the branches fails.
    scale = torch.arange(1, HC + 1, device="cuda", dtype=torch.float32)[:, None]
    x = (torch.randn(rows, HC, HS, device="cuda", generator=g) * scale).flatten(1)
    w_down = torch.randn(LOWRANK, HC * HS, device="cuda", generator=g) * 0.02
    w_up = torch.randn(HC * HS, LOWRANK, device="cuda", generator=g) * 0.05
    return x.bfloat16(), w_down.bfloat16(), w_up.bfloat16()


def _reference(x, w_down, w_up):
    """GatedResidual._mix_compute in float64, rounded where it stores bf16."""
    t = F.linear(x.double(), w_down.double()).bfloat16().double()
    z = F.silu(t / HC).bfloat16().double()
    y = torch.sigmoid(F.linear(z, w_up.double()).bfloat16().double())
    return (y.unflatten(-1, (HC, HS)) * x.double().unflatten(-1, (HC, HS))).mean(-2)


@pytest.mark.parametrize("rows", ROWS)
def test_matches_reference(rows):
    x, w_down, w_up = _inputs(rows)
    assert hc_mix_gfx942_supported(x, w_down, w_up, HC)
    out = hc_mix_gfx942(x, w_down, w_up, HC, HS)
    assert out.shape == (rows, HS) and out.dtype == torch.bfloat16
    ref = _reference(x, w_down, w_up)
    torch.testing.assert_close(out.double(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("rows", ROWS)
def test_rows_are_independent(rows):
    x, w_down, w_up = _inputs(rows)
    out = hc_mix_gfx942(x, w_down, w_up, HC, HS)
    for i in range(0, rows, 5):
        single = hc_mix_gfx942(x[i : i + 1], w_down, w_up, HC, HS)
        torch.testing.assert_close(out[i : i + 1], single, atol=0, rtol=0)


def test_strided_rows():
    x, w_down, w_up = _inputs(3)
    wide = torch.zeros(3, HC * HS + 64, device="cuda", dtype=torch.bfloat16)
    wide[:, : HC * HS] = x
    view = wide[:, : HC * HS]
    assert hc_mix_gfx942_supported(view, w_down, w_up, HC)
    torch.testing.assert_close(
        hc_mix_gfx942(view, w_down, w_up, HC, HS),
        hc_mix_gfx942(x, w_down, w_up, HC, HS),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("last_row_start", [2**31 - 32, 2**31, 2**32])
def test_row_offsets_past_int32(last_row_start):
    # The last row starts or ends past element 2**31, where a 32-bit row offset wraps.
    rows = 33
    stride = last_row_start // (rows - 1)
    numel = last_row_start + HC * HS
    if torch.cuda.mem_get_info()[0] < 2 * numel + 2**30:
        pytest.skip("needs up to 10 GB of free GPU memory")
    x, w_down, w_up = _inputs(rows)
    buffer = torch.zeros(numel, device="cuda", dtype=torch.bfloat16)
    view = buffer.as_strided((rows, HC * HS), (stride, 1))
    view.copy_(x)
    assert hc_mix_gfx942_supported(view, w_down, w_up, HC)
    torch.testing.assert_close(
        hc_mix_gfx942(view, w_down, w_up, HC, HS),
        hc_mix_gfx942(x, w_down, w_up, HC, HS),
        atol=0,
        rtol=0,
    )


def test_cuda_graph_replay_is_bitwise_stable():
    x, w_down, w_up = _inputs(HC_MIX_GFX942_MAX_ROWS)
    eager = hc_mix_gfx942(x, w_down, w_up, HC, HS)
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        hc_mix_gfx942(static_x, w_down, w_up, HC, HS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = hc_mix_gfx942(static_x, w_down, w_up, HC, HS)
    for seed in (1, 2):
        new_x, _, _ = _inputs(HC_MIX_GFX942_MAX_ROWS, seed=seed)
        static_x.copy_(new_x)
        graph.replay()
        expect = hc_mix_gfx942(new_x, w_down, w_up, HC, HS)
        torch.testing.assert_close(static_out, expect, atol=0, rtol=0)
    static_x.copy_(x)
    graph.replay()
    torch.testing.assert_close(static_out, eager, atol=0, rtol=0)


def test_rejects_unsupported_inputs():
    x, w_down, w_up = _inputs(HC_MIX_GFX942_MAX_ROWS + 1)
    assert not hc_mix_gfx942_supported(x, w_down, w_up, HC)
    assert not hc_mix_gfx942_supported(x[:0], w_down, w_up, HC)
    x = x[:1]
    assert not hc_mix_gfx942_supported(x.half(), w_down.half(), w_up.half(), HC)
    assert not hc_mix_gfx942_supported(x, w_down, w_up, 2)
    assert not hc_mix_gfx942_supported(x, w_down.t().contiguous().t(), w_up, HC)
    assert not hc_mix_gfx942_supported(x[:, ::2], w_down[:, ::2], w_up[::2], HC)
    wide_r = torch.zeros(1024, HC * HS, device="cuda", dtype=torch.bfloat16)
    assert not hc_mix_gfx942_supported(x, wide_r, wide_r.t().contiguous(), HC)


def test_gated_residual_routes_decode_rows(monkeypatch):
    import sglang.srt.layers.hyperconnection as hyperconnection

    config = hyperconnection.HyperConnectionConfig(
        hidden_size=HS, hc_lowrank=LOWRANK, hc_per_branch_norm=True
    )
    torch.manual_seed(0)
    layer = hyperconnection.GatedResidual(config).cuda().bfloat16()
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    calls = []
    real = hyperconnection.hc_mix_gfx942

    def spy(*args, **kwargs):
        calls.append(args[0].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(hyperconnection, "hc_mix_gfx942", spy)
    for rows in ROWS + [HC_MIX_GFX942_MAX_ROWS + 1]:
        h, _, _ = _inputs(rows)
        with torch.no_grad():
            mixed, (_, normed, _) = layer.mix(h)
            ref = _reference(
                normed,
                layer.input_mix_weight_down.weight,
                layer.input_mix_weight_up.weight,
            )
        torch.testing.assert_close(mixed.double(), ref, atol=2e-2, rtol=1e-2)
    assert calls == ROWS


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
