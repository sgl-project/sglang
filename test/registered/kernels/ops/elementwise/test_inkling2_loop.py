"""The fused loop message controllers must match the unfused op chain they replace
(RMSNorm, down linear, gain / forget GEMMs, tanh mix) up to rounding."""

import sys

import pytest
import torch

import sglang.kernels.ops.elementwise.inkling2_loop as inkling2_loop_mod
from sglang.kernels.ops.elementwise.inkling2_loop import (
    FUSED_3K_MAX_TOKENS,
    can_use_fused_cross_pass_controller,
    fused_cross_pass_controller,
    message_controllers,
)
from sglang.kernels.ops.gemm.inkling2_linear import linear
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

if torch.version.hip is not None:
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res, rms_norm
else:
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: the loop kernels run on MI35x for Inkling-2-Mini
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

WIDTH, RANK = 2304, 64


def _reference(dest, message, down, gain, forget):
    normalized = rms_norm(
        torch.stack((dest, message), dim=1), None, 1e-6, output_dtype=torch.bfloat16
    ).flatten(1)
    hidden = (normalized.double() @ down.double().T).bfloat16()
    g = torch.tanh(linear(hidden, gain, out_dtype=torch.float32))
    f = torch.tanh(linear(hidden, forget, out_dtype=torch.float32))
    return (1.0 - f) * dest + g * message


@pytest.mark.parametrize("tokens", [1, 7, 64, 300, 1500, 5000])
@pytest.mark.parametrize("layout", ["repeated", "views", "separate"])
def test_message_controllers_match_unfused_chain(tokens, layout):
    _check(tokens, layout, RANK)


@pytest.mark.parametrize("tokens", [16, 17, 4096, 4097])
def test_message_controllers_tile_count_boundaries(tokens):
    _check(tokens, "views", RANK)


@pytest.mark.parametrize("tokens", [1, 300, 1500])
@pytest.mark.parametrize("rank", [8, 48])
def test_message_controllers_any_rank(tokens, rank):
    _check(tokens, "views", rank)


def test_message_controllers_single_controller_multi_tile():
    _check(8192, "views", RANK, num=1)


def _check(tokens, layout, rank, num=3):
    torch.manual_seed(tokens)
    down = torch.randn(num, rank, 2 * WIDTH, device="cuda").mul(0.02).bfloat16()
    gain = torch.randn(num, WIDTH, rank, device="cuda").mul(0.2).bfloat16()
    forget = torch.randn(num, WIDTH, rank, device="cuda").mul(0.2).bfloat16()
    stacked = torch.randn(num, tokens, WIDTH, device="cuda")
    if layout == "repeated":
        dests = (stacked[0],) * num
    elif layout == "views":
        dests = tuple(stacked.unbind(0))
    else:
        dests = tuple(x.clone() for x in stacked.unbind(0))
    messages = tuple(torch.randn(num, tokens, WIDTH, device="cuda").unbind(0))
    outs = message_controllers(dests, messages, down, gain, forget)
    assert outs.shape == (num, tokens, WIDTH)
    for i in range(num):
        ref = _reference(dests[i], messages[i], down[i], gain[i], forget[i])
        diff = (outs[i] - ref).abs()
        assert diff.max() < 0.05 * ref.abs().max(), (i, diff.max().item())
        assert diff.mean() < 1e-3 * ref.abs().mean(), (i, diff.mean().item())


def _fused_fp64_reference(
    blocks,
    scaled_queries,
    destinations,
    down,
    gain,
    forget,
    norm_weight,
    *,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    m_streams = down.shape[0]
    tokens, width = blocks[0].shape
    if tokens == 0:
        return torch.empty(
            (m_streams, 0, width), dtype=torch.float64, device=down.device
        )
    xs = [b.double() for b in blocks]
    rstds = [torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) for x in xs]
    normed_xs = [x * r for x, r in zip(xs, rstds)]
    qs = scaled_queries.double()
    logits = torch.stack([torch.einsum("tw,mw->mt", nx, qs) for nx in normed_xs], dim=0)
    probs = torch.softmax(logits, dim=0)
    messages = torch.einsum("nmt,ntw->mtw", probs, torch.stack(normed_xs, dim=0))
    outs = []
    for i in range(m_streams):
        dst = destinations[i].double()
        msg = messages[i]
        dst_n = (
            (dst * torch.rsqrt(dst.square().mean(dim=-1, keepdim=True) + eps))
            .bfloat16()
            .double()
        )
        msg_n = (
            (msg * torch.rsqrt(msg.square().mean(dim=-1, keepdim=True) + eps))
            .bfloat16()
            .double()
        )
        h = (torch.cat([dst_n, msg_n], dim=-1) @ down[i].double().T).bfloat16().double()
        g = torch.tanh(h @ gain[i].double().T)
        f = torch.tanh(h @ forget[i].double().T)
        mixed = (1.0 - f) * dst + g * msg
        nw = norm_weight.double() if norm_weight.ndim == 1 else norm_weight[i].double()
        outs.append(
            mixed
            * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + norm_eps)
            * nw
        )
    return torch.stack(outs, dim=0)


def _fused_upstream_reference(
    blocks, scaled_queries, destinations, down, gain, forget, norm_weight
):
    if blocks[0].shape[0] == 0:
        return torch.empty(
            (down.shape[0], 0, blocks[0].shape[1]),
            dtype=torch.bfloat16,
            device=down.device,
        )
    messages = attn_res(list(blocks), None, scaled_queries, normalize_values=True)
    mixed = message_controllers(
        tuple(d.float() for d in destinations), messages, down, gain, forget
    )
    if norm_weight.ndim == 1:
        return rms_norm(mixed, norm_weight, 1e-6, output_dtype=torch.bfloat16)
    streams = mixed.unbind(0)
    stacked = torch.empty_like(mixed, dtype=torch.bfloat16)
    for i in range(down.shape[0]):
        rms_norm(
            streams[i],
            norm_weight[i],
            1e-6,
            output_dtype=torch.bfloat16,
            out=stacked[i],
        )
    return stacked


def _make_fused_inputs(
    tokens,
    *,
    width=WIDTH,
    rank=RANK,
    num_streams=3,
    n_blocks=2,
    layout="views",
    norm_mode="shared",
    norm_dtype=torch.float32,
    seed=123,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks = [
        torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16, generator=g)
        for _ in range(n_blocks)
    ]
    scaled_queries = torch.randn(
        (num_streams, width), device="cuda", dtype=torch.float32, generator=g
    ) * (width**-0.5)
    stacked = torch.randn(
        (num_streams, tokens, width), device="cuda", dtype=torch.float32, generator=g
    )
    if layout == "repeated":
        dests = (stacked[0],) * num_streams
    elif layout == "views":
        dests = tuple(stacked.unbind(0))
    else:
        dests = tuple(x.clone() for x in stacked.unbind(0))
    down = (
        torch.randn(
            (num_streams, rank, 2 * width),
            device="cuda",
            dtype=torch.bfloat16,
            generator=g,
        )
        * 0.05
    )
    gain = (
        torch.randn(
            (num_streams, width, rank), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.05
    )
    forget = (
        torch.randn(
            (num_streams, width, rank), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.05
    )
    nw_shape = (width,) if norm_mode == "shared" else (num_streams, width)
    nw = torch.ones(nw_shape, device="cuda", dtype=norm_dtype) + 0.1 * torch.randn(
        nw_shape, device="cuda", dtype=norm_dtype, generator=g
    )
    return blocks, scaled_queries, dests, down, gain, forget, nw


def _check_fused(inp):
    num_streams, rank = inp[3].shape[0], inp[3].shape[1]
    scratch = torch.zeros(
        (max(3, num_streams), FUSED_3K_MAX_TOKENS, rank),
        dtype=torch.float32,
        device="cuda",
    )
    ref_up = _fused_upstream_reference(*inp)
    ref_fp64 = _fused_fp64_reference(*inp)
    _ = fused_cross_pass_controller(*inp, h_scratch=scratch)
    got = fused_cross_pass_controller(*inp, h_scratch=scratch)
    assert torch.count_nonzero(scratch).item() == 0
    assert got.shape == ref_up.shape and got.dtype == torch.bfloat16
    if got.numel() == 0:
        return
    diff = (got.float() - ref_up.float()).abs()
    assert diff.max().item() <= 0.05 * max(1.0, ref_up.float().abs().max().item())
    assert diff.mean().item() < 1e-3 * max(1.0, ref_up.float().abs().mean().item())
    rms_got = (got.double() - ref_fp64).square().mean().sqrt().item()
    rms_base = (ref_up.double() - ref_fp64).square().mean().sqrt().item()
    assert rms_got <= max(1.10 * rms_base, rms_base + 5e-4)


@pytest.mark.parametrize("tokens", [0, 1, 4, 7, 16, 32, 37, 64])
@pytest.mark.parametrize("layout", ["repeated", "views", "separate"])
def test_fused_cross_pass_controller_layouts_and_batches(tokens, layout):
    _check_fused(_make_fused_inputs(tokens, layout=layout, seed=100 + tokens))


@pytest.mark.parametrize(
    "num_streams,norm_mode", [(1, "shared"), (3, "shared"), (3, "stacked")]
)
@pytest.mark.parametrize("tokens", [1, 4, 32])
@pytest.mark.parametrize("norm_dtype", [torch.float32, torch.bfloat16])
def test_fused_cross_pass_controller_streams_and_norms(
    num_streams, norm_mode, tokens, norm_dtype
):
    _check_fused(
        _make_fused_inputs(
            tokens,
            num_streams=num_streams,
            layout="repeated" if norm_mode == "shared" else "views",
            norm_mode=norm_mode,
            norm_dtype=norm_dtype,
            seed=200 + tokens + num_streams,
        )
    )


@pytest.mark.parametrize("rank", [8, 48, 64])
@pytest.mark.parametrize("tokens", [1, 4, 32])
@pytest.mark.parametrize("n_blocks", [1, 2, 4])
def test_fused_cross_pass_controller_any_rank_and_blocks(rank, tokens, n_blocks):
    _check_fused(
        _make_fused_inputs(
            tokens, rank=rank, n_blocks=n_blocks, seed=300 + rank + n_blocks
        )
    )


@pytest.mark.parametrize("tokens", [1, 32])
def test_fused_cross_pass_controller_portable_tanh_fallback(monkeypatch, tokens):
    monkeypatch.setattr(inkling2_loop_mod, "_supports_fast_tanh", lambda _idx: False)
    _check_fused(_make_fused_inputs(tokens, norm_mode="stacked", seed=500 + tokens))


def test_fused_cross_pass_controller_cuda_graph_replay():
    inp = _make_fused_inputs(
        2, num_streams=3, n_blocks=2, norm_mode="stacked", seed=600
    )
    scratch = torch.zeros(
        (3, FUSED_3K_MAX_TOKENS, RANK), dtype=torch.float32, device="cuda"
    )
    eager = fused_cross_pass_controller(*inp, h_scratch=scratch)
    eager_4k = fused_cross_pass_controller(*inp, h_scratch=None)
    assert torch.allclose(eager.float(), eager_4k.float(), rtol=1e-2, atol=1e-2)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y1 = fused_cross_pass_controller(*inp, h_scratch=scratch)
        y2 = fused_cross_pass_controller(*inp, h_scratch=scratch)
    torch.cuda.synchronize()
    for _ in range(5):
        y1.zero_()
        y2.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y1, y2)
        assert torch.count_nonzero(scratch).item() == 0
        assert torch.allclose(y1.float(), eager.float(), rtol=1e-2, atol=1e-2)


def test_can_use_fused_cross_pass_controller_gates(monkeypatch):
    blocks, _, dests, down, gain, forget, nw = _make_fused_inputs(8, seed=700)
    ctrl_w = (down, gain, forget)
    assert can_use_fused_cross_pass_controller(blocks, dests, ctrl_w, nw) is (
        torch.version.hip is None
    )
    monkeypatch.setattr(
        inkling2_loop_mod, "is_batch_invariant_mode_enabled", lambda: True
    )
    assert not can_use_fused_cross_pass_controller(blocks, dests, ctrl_w, nw)
    monkeypatch.setattr(
        inkling2_loop_mod, "is_batch_invariant_mode_enabled", lambda: False
    )
    assert not can_use_fused_cross_pass_controller(
        blocks, dests, ctrl_w, nw, pre_weight=torch.ones_like(nw)
    )
    assert not can_use_fused_cross_pass_controller(
        blocks, dests, ctrl_w, nw, output_dtype=torch.float32
    )
    assert not can_use_fused_cross_pass_controller(blocks, dests, ctrl_w, None)


def test_fused_cross_pass_controller_validates_before_zero_tokens():
    blocks, sq, dests, down, gain, forget, nw = _make_fused_inputs(0, seed=800)
    with pytest.raises(ValueError, match="at least one block"):
        fused_cross_pass_controller([], sq, dests, down, gain, forget, nw)
    with pytest.raises(ValueError, match="destinations"):
        fused_cross_pass_controller(blocks, sq, dests[:2], down, gain, forget, nw)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
