import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fast_topk import fast_topk
from sglang.kernels.ops.elementwise.hc_combine import hc_combine, hc_combine_split
from sglang.kernels.ops.gemm.hc_mix import (
    fused_hc_mix,
    fused_hc_mix_supported,
)
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm,
)
from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.utils import is_musa
from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(
    est_time=120,
    suite="nightly-test-musa-general-kernel",
    nightly=True,
)

pytestmark = pytest.mark.skipif(not is_musa(), reason="requires MUSA")

HC_COUNT = 4
HIDDEN_SIZE = 2560
HIDDEN = HC_COUNT * HIDDEN_SIZE


@pytest.mark.parametrize("rows,padding", [(0, 0), (1, 0), (32, 0), (513, 0), (3, 16)])
def test_grouped_gemma_rmsnorm(rows: int, padding: int) -> None:
    torch.manual_seed(0)
    x = torch.randn((rows, HIDDEN + padding), dtype=torch.bfloat16, device="musa")[
        :, :HIDDEN
    ]
    weight = torch.randn((HIDDEN,), dtype=torch.bfloat16, device="musa") * 0.1
    out = torch.empty_like(x)

    actual = grouped_gemma_rmsnorm(x, weight, HIDDEN_SIZE, out=out)
    values = x.float().view(rows, HC_COUNT, HIDDEN_SIZE)
    normed = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    expected = (normed.reshape_as(x) * (weight.float() + 1)).to(x.dtype)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _check_topk(actual, scores, lengths, topk, starts):
    if starts is None:
        starts = torch.zeros_like(lengths)
    relative = torch.arange(scores.shape[1], device=scores.device) - starts[:, None]
    valid = (relative >= 0) & (relative < lengths[:, None])
    indices = scores.masked_fill(~valid, -torch.inf).topk(topk).indices
    ranks = torch.arange(topk, device=scores.device)
    short = torch.where(ranks < lengths[:, None], ranks, -1)
    expected = torch.where(lengths[:, None] <= topk, short, indices - starts[:, None])
    torch.testing.assert_close(
        actual.sort(dim=1).values, expected.int().sort(dim=1).values, rtol=0, atol=0
    )


def _topk_inputs(rows, columns, row_starts):
    scores = torch.randn((rows, columns), dtype=torch.float32, device="musa")
    lengths = torch.randint(0, columns + 1, (rows,), dtype=torch.int32, device="musa")
    starts = torch.zeros_like(lengths)
    if row_starts:
        starts = torch.randint(
            0, columns // 2, (rows,), dtype=torch.int32, device="musa"
        )
        lengths = torch.minimum(lengths, columns - starts)
    lengths[0] = 0
    lengths[-1] = columns - starts[-1]
    return scores, lengths, starts


@pytest.mark.parametrize("topk,columns", [(512, 8192), (2048, 4096)])
@pytest.mark.parametrize("row_starts", [False, True])
def test_fast_topk(topk: int, columns: int, row_starts: bool) -> None:
    torch.manual_seed(1)
    scores, lengths, starts = _topk_inputs(17, columns, row_starts)
    if not row_starts:
        starts = None
    actual = fast_topk(scores, lengths, topk, starts)
    _check_topk(actual, scores, lengths, topk, starts)


def test_fast_topk_never_returns_padding() -> None:
    rows = 2
    columns = 8192
    topk = 512
    lengths = torch.tensor([600, 513], dtype=torch.int32, device="musa")
    starts = torch.tensor([0, 100], dtype=torch.int32, device="musa")
    scores = torch.full((rows, columns), -torch.inf, device="musa")
    scores[0, :100] = torch.arange(100, device="musa", dtype=torch.float32)
    scores[1, 100:200] = torch.arange(100, device="musa", dtype=torch.float32)

    actual = fast_topk(scores, lengths, topk, starts)

    assert (actual >= 0).all()
    assert (actual[0] < lengths[0]).all()
    assert (actual[1] < lengths[1]).all()


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("row_starts", [False, True])
def test_qsa_fast_topk_dispatch(topk: int, row_starts: bool) -> None:
    torch.manual_seed(5)
    scores, lengths, starts = _topk_inputs(7, 8192, row_starts)
    actual = qsa_fast_topk(scores, starts, starts + lengths, topk)
    _check_topk(actual, scores, lengths, topk, starts)


def test_qsa_cpu_reference_path_on_musa_host() -> None:
    rows = 3
    columns = 2048
    topk = 512
    scores = torch.randn((rows, columns), dtype=torch.float32)
    starts = torch.zeros((rows,), dtype=torch.int32)
    lengths = torch.tensor([0, 600, columns], dtype=torch.int32)
    actual = qsa_fast_topk(scores, starts, lengths, topk)
    _check_topk(actual, scores, lengths, topk, starts)


def _capture_and_replay(fn):
    capture_stream = torch.musa.Stream()
    capture_stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(capture_stream):
        fn()
    torch.musa.current_stream().wait_stream(capture_stream)
    torch.musa.synchronize()

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        actual = fn()
    graph.replay()
    torch.musa.synchronize()
    return actual


def test_fast_topk_musa_graph_capture() -> None:
    torch.manual_seed(8)
    scores, lengths, _ = _topk_inputs(17, 8192, False)
    expected = fast_topk(scores, lengths, 512)
    actual = _capture_and_replay(lambda: fast_topk(scores, lengths, 512))

    torch.testing.assert_close(
        torch.sort(actual, dim=1).values,
        torch.sort(expected, dim=1).values,
        rtol=0,
        atol=0,
    )


def _hc_mix_reference(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    scaled = F.linear(x.float(), w_down.float()) / hc
    gates = F.linear(F.silu(scaled), w_up.float())
    residual = x.float().reshape(x.shape[0], hc, hs)
    gate = gates.reshape(x.shape[0], hc, hs)
    return (residual * torch.sigmoid(gate)).mean(dim=1).to(x.dtype)


@pytest.mark.parametrize("hc_count", [2, 4])
@pytest.mark.parametrize("rows", [1, 16, 33])
def test_hc_mix(rows: int, hc_count: int) -> None:
    torch.manual_seed(2)
    lowrank = 320
    hidden = hc_count * HIDDEN_SIZE
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="musa")
    w_down = torch.randn((lowrank, hidden), dtype=torch.bfloat16, device="musa") * 0.02
    w_up = torch.randn((hidden, lowrank), dtype=torch.bfloat16, device="musa") * 0.02

    assert fused_hc_mix_supported(x, w_down, w_up)
    actual = fused_hc_mix(x, w_down, w_up, hc_count, HIDDEN_SIZE)
    expected = _hc_mix_reference(x, w_down, w_up, hc_count, HIDDEN_SIZE)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-3)


def _hc_combine_reference(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
) -> torch.Tensor:
    out_dtype = residual.dtype
    gate = 2.0 * torch.sigmoid(
        F.linear(normed_residual.float(), inject_weight.float()) / HC_COUNT
    )
    residual = residual.float().reshape(residual.shape[0], HC_COUNT, HIDDEN_SIZE)
    combined = block_output.float().unsqueeze(1) * gate.unsqueeze(-1) + residual
    return combined.reshape(block_output.shape[0], HIDDEN).to(out_dtype)


@pytest.mark.parametrize("rows", [1, 32, 33, 128])
def test_hc_combine(rows: int) -> None:
    torch.manual_seed(3)
    block_output = torch.randn((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device="musa")
    residual = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device="musa")
    normed = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device="musa")
    weight = torch.randn((HC_COUNT, HIDDEN), dtype=torch.bfloat16, device="musa") * 0.02
    out = torch.empty_like(residual)

    args = block_output, residual, normed, weight, HC_COUNT, HIDDEN_SIZE
    actual = hc_combine(*args, out=out)
    expected = _hc_combine_reference(block_output, residual, normed, weight)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-3)
    if rows <= 32:
        split = hc_combine_split(*args)
        torch.testing.assert_close(split, expected, rtol=1e-2, atol=5e-3)


def _gated_residual_inputs(seed):
    torch.manual_seed(seed)
    config = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=HIDDEN_SIZE,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
    )
    layer = GatedResidual(config).to("musa").eval()
    hyper_input = torch.randn((2, HIDDEN), dtype=torch.bfloat16, device="musa")
    return layer, hyper_input


@torch.no_grad()
def test_gated_residual_musa_dispatch() -> None:
    layer, hyper_input = _gated_residual_inputs(4)
    mixed, residuals = layer.mix(hyper_input)
    combined = layer.combine(mixed, residuals)

    assert mixed.shape == (2, HIDDEN_SIZE)
    assert combined.shape == hyper_input.shape
    assert torch.isfinite(combined.float()).all()


@torch.no_grad()
def test_gated_residual_musa_graph_capture() -> None:
    layer, hyper_input = _gated_residual_inputs(9)

    def forward():
        return layer.combine(*layer.mix(hyper_input))

    expected = forward()
    graph_combined = _capture_and_replay(forward)
    torch.testing.assert_close(graph_combined, expected, rtol=1e-2, atol=5e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
