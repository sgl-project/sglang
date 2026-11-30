import sys

import pytest
import torch
from torch import nn

from sglang.srt.models import hunyuan_v4_flash as hy4f
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=torch.bfloat16) * 0.05,
            requires_grad=False,
        )

    def forward(self, x):
        return nn.functional.linear(x, self.weight), None


class StubTopK(nn.Module):
    def forward(self, hidden_states, router_logits):
        return torch.topk(router_logits.float().softmax(-1), k=2, dim=-1)


class StubExperts(nn.Module):
    """Reads only its own input; scales it by the summed top-k weights."""

    def forward(self, routed_input, topk_output):
        weights, _ = topk_output
        return routed_input * weights.sum(-1, keepdim=True).to(routed_input.dtype)


class RecordingMLP(nn.Module):
    """A shared expert long enough to overlap; records the stream it ran on."""

    def __init__(self, hidden, inter, n_layers=4):
        super().__init__()
        self.ups = nn.ModuleList(TupleLinear(hidden, inter) for _ in range(n_layers))
        self.downs = nn.ModuleList(TupleLinear(inter, hidden) for _ in range(n_layers))
        self.streams = []

    def forward(self, x):
        self.streams.append(torch.cuda.current_stream())
        out = x
        for up, down in zip(self.ups, self.downs):
            out = down(torch.nn.functional.silu(up(out)[0]))[0] + x
        return out


def _make_moe(hidden=1024, latent=512, n_experts=8, alt_stream=None):
    moe = hy4f.HYV4FlashMoE.__new__(hy4f.HYV4FlashMoE)
    nn.Module.__init__(moe)
    moe.alt_stream = alt_stream
    moe.gate = TupleLinear(hidden, n_experts)
    moe.gate.forward = lambda x, _g=moe.gate: nn.functional.linear(x, _g.weight)
    moe.topk = StubTopK()
    moe.experts = StubExperts()
    moe.routed_latent_down = TupleLinear(hidden, latent)
    moe.routed_latent_up = TupleLinear(latent, hidden)
    moe.shared_experts = RecordingMLP(hidden, 4 * hidden)
    moe.combine_output_norm = None
    return moe


@pytest.mark.parametrize(
    "has_stream,has_latent,capture,breakable,expected",
    [
        (True, True, True, False, True),
        (False, True, True, False, False),
        (True, False, True, False, False),
        (True, True, False, False, False),
        (True, True, True, True, False),
    ],
)
def test_dual_stream_gate(
    monkeypatch, has_stream, has_latent, capture, breakable, expected
):
    moe = hy4f.HYV4FlashMoE.__new__(hy4f.HYV4FlashMoE)
    nn.Module.__init__(moe)
    moe.alt_stream = object() if has_stream else None
    moe.routed_latent_down = nn.Identity() if has_latent else None
    monkeypatch.setattr(hy4f, "get_is_capture_mode", lambda: capture)
    monkeypatch.setattr(hy4f, "is_in_breakable_cuda_graph", lambda: breakable)
    assert moe._use_dual_stream() is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_dual_stream_graph_matches_single_stream(monkeypatch, num_tokens):
    torch.manual_seed(0)
    monkeypatch.setattr(hy4f, "_maybe_all_reduce", lambda x: x)
    alt = torch.cuda.Stream()
    with torch.device("cuda"):
        moe = _make_moe(alt_stream=alt)
    x = torch.randn(num_tokens, 1024, device="cuda", dtype=torch.bfloat16)

    monkeypatch.setattr(hy4f, "get_is_capture_mode", lambda: False)
    expected = moe(x.clone())
    assert moe.shared_experts.streams[-1] == torch.cuda.current_stream()

    # Capture with the dual-stream branch, as the decode graph runner does.
    monkeypatch.setattr(hy4f, "get_is_capture_mode", lambda: True)
    static_x = torch.zeros_like(x)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        moe(static_x)  # warm-up outside the graph
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = moe(static_x)
    assert moe.shared_experts.streams[-1] == alt

    monkeypatch.setattr(hy4f, "get_is_capture_mode", lambda: False)
    for _ in range(3):
        static_x.copy_(x)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(static_out, expected, rtol=0, atol=0)

    other = torch.randn_like(x)
    static_x.copy_(other)
    graph.replay()
    torch.testing.assert_close(static_out, moe(other), rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
