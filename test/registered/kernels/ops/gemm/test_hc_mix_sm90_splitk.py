import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import hc_mix
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires SM90",
)

HC, HS, RANK = 4, 2048, 256
# Both sides of every tile boundary, plus row counts that leave a partial tile.
ROWS = (33, 40, 48, 64, 65, 100, 128, 129, 160, 208, 256)


@pytest.fixture(scope="module")
def operands():
    gen = torch.Generator(device="cuda").manual_seed(0)
    randn = lambda *shape: torch.randn(
        shape, dtype=torch.bfloat16, device="cuda", generator=gen
    )
    return randn(256, HC * HS), randn(RANK, HC * HS) * 0.02, randn(HC * HS, RANK) * 0.02


def _mix(x, down, up):
    assert fused_hc_mix_supported(x, down, up, hc=HC, hs=HS)
    return fused_hc_mix(x, down, up, HC, HS)


def _capture(x, down, up):
    _mix(x, down, up)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _mix(x, down, up)
    graph.replay()
    return graph, out


def test_rows_match_reference_and_round_alike_in_every_batch(operands):
    """A row's bits must not depend on the batch it is verified in, eager or captured."""
    x, down, up = operands
    t = F.silu(F.linear(x.double(), down.double()) / HC)
    gate = torch.sigmoid(F.linear(t, up.double()))
    ref = (gate * x.double()).view(-1, HC, HS).mean(1)
    full = _mix(x, down, up)
    torch.testing.assert_close(full.double(), ref, rtol=1e-2, atol=5e-3)
    for rows in ROWS:
        part = x[:rows].clone()
        assert torch.equal(_mix(part, down, up), full[:rows]), f"eager, {rows} rows"
        assert torch.equal(_capture(part, down, up)[1], full[:rows]), (
            f"graph, {rows} rows"
        )


@pytest.mark.parametrize("rows", [40, 64, 100, 160])
def test_replays_read_the_current_rows(operands, rows):
    """Neither a graph replay nor a replayed eager launch may keep an earlier call's input or scratch."""
    x, down, up = operands
    full = _mix(x, down, up)
    static_x = x[:rows].clone()
    graph, out = _capture(static_x, down, up)
    for start in (0, 64, 0):
        rows_at = slice(start, start + rows)
        static_x.copy_(x[rows_at])
        graph.replay()
        assert torch.equal(out, full[rows_at])
        assert torch.equal(_mix(x[rows_at].clone(), down, up), full[rows_at])


def test_deterministic_inference_never_takes_this_kernel(operands, monkeypatch):
    """Rows outside 33 to 256 use another kernel, so taking this one would tie bits to the batch size."""
    x, down, up = operands
    monkeypatch.setattr(hc_mix, "_deterministic_inference", lambda: True)
    monkeypatch.setattr(
        hc_mix,
        "hc_mix_sm90_splitk",
        lambda *_: pytest.fail("deterministic inference took hc_mix_sm90_splitk"),
    )
    if fused_hc_mix_supported(x, down, up, hc=HC, hs=HS):
        fused_hc_mix(x, down, up, HC, HS)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
