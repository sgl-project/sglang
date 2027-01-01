import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe.dsv4 import mask_topk_ids, mega_moe_pre_dispatch
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
    covered as sigmoid_mega_covered,
)
from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
    sigmoid_topk_mega_pre_dispatch,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell GPU (sm_100+)",
)
def test_mxfp8_scale_output_uses_padded_row_stride() -> None:
    """Write each MXFP8 scale row without overwriting its physical padding."""
    torch.manual_seed(42)
    num_tokens, padded_max, hidden, top_k = 5, 8, 2304, 8
    num_groups = hidden // 32
    logical_scale_int32 = num_groups // 4
    scale_stride_int32 = 20
    marker = 0xA5

    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    topk_idx = (
        torch.arange(num_tokens * top_k, device="cuda", dtype=torch.int32)
        .reshape(num_tokens, top_k)
        .remainder(256)
    )
    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32)

    buf_x = torch.empty(padded_max, hidden, device="cuda", dtype=torch.float8_e4m3fn)
    scale_bytes = torch.full(
        (padded_max, scale_stride_int32 * 4),
        marker,
        device="cuda",
        dtype=torch.uint8,
    )
    buf_x_sf = scale_bytes.view(torch.int32)[:, :logical_scale_int32]
    buf_topk_idx = torch.empty(padded_max, top_k, device="cuda", dtype=torch.int64)
    buf_topk_weights = torch.empty(
        padded_max, top_k, device="cuda", dtype=torch.float32
    )

    assert buf_x_sf.shape == (padded_max, logical_scale_int32)
    assert buf_x_sf.stride() == (scale_stride_int32, 1)
    mega_moe_pre_dispatch(
        x,
        topk_idx,
        topk_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
    )
    torch.cuda.synchronize()

    logical_scale_bytes = logical_scale_int32 * 4
    assert torch.all(scale_bytes[:num_tokens, :logical_scale_bytes] != marker)
    assert torch.all(scale_bytes[:num_tokens, logical_scale_bytes:] == marker)
    assert torch.all(scale_bytes[num_tokens:] == marker)
    torch.testing.assert_close(buf_topk_idx[:num_tokens], topk_idx.to(torch.int64))
    torch.testing.assert_close(buf_topk_weights[:num_tokens], topk_weights)
    assert torch.all(buf_topk_idx[num_tokens:] == -1)
    assert torch.all(buf_topk_weights[num_tokens:] == 0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell GPU (sm_100+)",
)
def test_empty_mhc_view_clears_idle_dispatch() -> None:
    hidden, padded_max, top_k = 2304, 8, 8
    x = torch.empty(1, 4, hidden, device="cuda", dtype=torch.bfloat16)[:0, 0]
    assert x.stride(0) == 4 * hidden
    buf_x = torch.zeros(padded_max, hidden, device="cuda", dtype=torch.float8_e4m3fn)
    buf_x_sf = torch.zeros(padded_max, 20, device="cuda", dtype=torch.int32)[:, :18]
    buf_idx = torch.full((padded_max, top_k), 42, device="cuda", dtype=torch.int64)
    buf_weights = torch.ones(padded_max, top_k, device="cuda", dtype=torch.float32)
    mega_moe_pre_dispatch(
        x,
        torch.empty(0, top_k, device="cuda", dtype=torch.int32),
        torch.empty(0, top_k, device="cuda", dtype=torch.float32),
        buf_x,
        buf_x_sf,
        buf_idx,
        buf_weights,
    )
    torch.testing.assert_close(buf_idx, torch.full_like(buf_idx, -1))
    torch.testing.assert_close(buf_weights, torch.zeros_like(buf_weights))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell GPU (sm_100+)",
)
@pytest.mark.parametrize("scale", [1.0, 2.5, 1.0 / 3.0])
def test_topk_weight_scale_matches_torch_multiply(scale: float) -> None:
    torch.manual_seed(7)
    num_tokens, padded_max, hidden, top_k = 198, 256, 5120, 6
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    topk_idx = torch.randint(0, 384, (num_tokens, top_k), device="cuda").int()
    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32)
    buf_x = torch.empty(padded_max, hidden, device="cuda", dtype=torch.float8_e4m3fn)
    buf_x_sf = torch.empty(padded_max, hidden // 128, device="cuda", dtype=torch.int32)
    buf_idx = torch.empty(padded_max, top_k, device="cuda", dtype=torch.int64)
    buf_weights = torch.empty(padded_max, top_k, device="cuda", dtype=torch.float32)
    mega_moe_pre_dispatch(
        x,
        topk_idx,
        topk_weights,
        buf_x,
        buf_x_sf,
        buf_idx,
        buf_weights,
        topk_weight_scale=scale,
    )
    expected = topk_weights * scale
    assert torch.equal(buf_weights[:num_tokens], expected)
    assert torch.all(buf_weights[num_tokens:] == 0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell GPU (sm_100+)",
)
def test_hidden_5120_two_chunk_matches_one_chunk() -> None:
    """top_k=6 takes the two-chunk path on 1024-thread SMs, top_k=384 the one-chunk path."""
    torch.manual_seed(0)
    num_tokens, padded_max, hidden = 198, 512, 5120
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16) * 3

    def dispatch(top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        topk_idx = torch.randint(
            0, 384, (num_tokens, top_k), device="cuda", dtype=torch.int32
        )
        topk_weights = torch.rand(num_tokens, top_k, device="cuda")
        buf_x = torch.empty(
            padded_max, hidden, device="cuda", dtype=torch.float8_e4m3fn
        )
        buf_x_sf = torch.empty(
            padded_max, hidden // 128, device="cuda", dtype=torch.int32
        )
        buf_idx = torch.empty(padded_max, top_k, device="cuda", dtype=torch.int64)
        buf_weights = torch.empty(padded_max, top_k, device="cuda")
        mega_moe_pre_dispatch(
            x, topk_idx, topk_weights, buf_x, buf_x_sf, buf_idx, buf_weights
        )
        assert torch.equal(buf_idx[:num_tokens], topk_idx.to(torch.int64))
        assert torch.equal(buf_weights[:num_tokens], topk_weights)
        assert torch.all(buf_idx[num_tokens:] == -1)
        assert torch.all(buf_weights[num_tokens:] == 0)
        return buf_x[:num_tokens].view(torch.uint8), buf_x_sf[:num_tokens]

    q_two_chunk, sf_two_chunk = dispatch(6)
    q_one_chunk, sf_one_chunk = dispatch(384)
    assert torch.equal(q_two_chunk, q_one_chunk)
    assert torch.equal(sf_two_chunk, sf_one_chunk)


@pytest.mark.parametrize("hidden", [2304, 3584])
def test_live_rows_change_on_graph_replay(hidden: int) -> None:
    """Padded NaNs must be masked on device, including after a full replay."""
    torch.manual_seed(42)
    rows, capacity, top_k = 32, 64, 16
    source = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    x = source.clone()
    ids = (
        torch.arange(rows * top_k, device="cuda", dtype=torch.int32).view(rows, top_k)
        % 256
    )
    weights = torch.rand(rows, top_k, device="cuda")
    count = torch.tensor(rows, device="cuda", dtype=torch.int32)

    def buffers():
        scales = torch.empty(
            capacity, ((hidden // 32 + 15) // 16) * 4, device="cuda", dtype=torch.int32
        )
        return (
            torch.empty(capacity, hidden, device="cuda", dtype=torch.float8_e4m3fn),
            scales[:, : hidden // 128],
            torch.empty(capacity, top_k, device="cuda", dtype=torch.int64),
            torch.empty(capacity, top_k, device="cuda"),
        )

    actual, expected = buffers(), buffers()
    kwargs = {"num_token_non_padded": count}
    mega_moe_pre_dispatch(x, ids, weights, *actual, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mega_moe_pre_dispatch(x, ids, weights, *actual, **kwargs)
    for live in [rows, 1, 0, rows - 1, rows]:
        x.copy_(source)
        x[live:].fill_(float("nan"))
        count.fill_(live)
        clean = source.clone()
        clean[live:] = 0
        ref_ids, ref_weights = ids.clone(), weights.clone()
        ref_ids[live:] = -1
        ref_weights[live:] = 0
        mega_moe_pre_dispatch(clean, ref_ids, ref_weights, *expected)
        graph.replay()
        torch.cuda.synchronize()
        # Input remains untouched and the producer preserves FP8 scale bytes.
        assert torch.isnan(x[live:]).all()
        torch.testing.assert_close(
            actual[0][:rows].view(torch.uint8),
            expected[0][:rows].view(torch.uint8),
            rtol=0,
            atol=0,
        )
        for output, ref in zip(actual[1:], expected[1:]):
            n = rows if output is actual[1] else capacity
            torch.testing.assert_close(output[:n], ref[:n], rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm_at_least(9),
    reason="Requires SM90+",
)
@pytest.mark.parametrize(
    "m,H,P,sfs,sdt,ties,ntn_v,sbm",
    [
        (1, 6144, 64, 48, torch.float32, True, None, 0),
        (16, 2304, 64, 20, torch.bfloat16, False, 11, 0),
        (256, 1536, 320, 12, torch.bfloat16, False, 255, 0),
        (128, 6144, 256, 48, torch.float32, False, None, 64),
    ],
)
def test_sigmoid_topk_mega_pre_dispatch_parity(
    m, H, P, sfs, sdt, ties, ntn_v, sbm
) -> None:
    num_experts, top_k, rsf = 256, 8, 2.5
    g = torch.Generator(device="cuda").manual_seed(10 + m + H)
    scores = (torch.randn(m, num_experts, device="cuda", generator=g) * 3).to(sdt)
    bias = torch.randn(num_experts, device="cuda", generator=g) * 0.05
    x = torch.randn(m, H, device="cuda", generator=g)
    if ties:
        scores = scores.float().mul(2).round().div(2).to(sdt)
        bias, x = bias.mul(20).round().div(20), x.mul(1000)
    x[0, : H // 2] = 0
    x = x.to(torch.bfloat16)
    ntn = (
        None
        if ntn_v is None
        else torch.tensor([ntn_v], dtype=torch.int32, device="cuda")
    )
    assert sigmoid_mega_covered(scores, bias, top_k, x, ntn)

    sfc = H // 128
    ref = (
        torch.randint(
            -128, 128, (P, H), dtype=torch.int8, device="cuda", generator=g
        ).view(torch.float8_e4m3fn),
        torch.randint(
            -(2**31), 2**31 - 1, (P, sfs), dtype=torch.int32, device="cuda", generator=g
        ),
        torch.randint(
            -5, 300, (P, top_k), dtype=torch.int64, device="cuda", generator=g
        ),
        torch.randn(P, top_k, device="cuda", generator=g),
    )
    out = tuple(b.clone() for b in ref)
    s_ref = s_out = None
    if sbm:
        sfr = (m + sbm - 1) // sbm * ((sbm + 127) // 128 * 128)
        s_ref = torch.randint(
            -(2**31),
            2**31 - 1,
            (sfc, sfr),
            dtype=torch.int32,
            device="cuda",
            generator=g,
        ).t()
        s_out = s_ref.clone()

    w, ids = moe_fused_gate(
        scores,
        bias,
        top_k,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=rsf,
        apply_routed_scaling_factor_on_output=False,
        aot_gate_numerics=True,
    )
    if ntn is not None:
        mask_topk_ids(ids, ntn)
    mega_moe_pre_dispatch(
        x,
        ids,
        w,
        ref[0],
        ref[1][:, :sfc],
        ref[2],
        ref[3],
        32,
        shared_x_sf=s_ref,
        shared_block_m=sbm,
        topk_weight_scale=rsf,
    )
    sigmoid_topk_mega_pre_dispatch(
        scores,
        bias,
        x,
        out[0],
        out[1][:, :sfc],
        out[2],
        out[3],
        renormalize=True,
        routed_scaling_factor=rsf,
        apply_scale=False,
        num_token_non_padded=ntn,
        shared_x_sf=s_out,
        shared_block_m=sbm,
        topk_weight_scale=rsf,
    )
    assert all(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in zip(ref, out)
    )
    assert s_ref is None or torch.equal(
        s_ref.contiguous().view(torch.uint8), s_out.contiguous().view(torch.uint8)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm_at_least(9),
    reason="Requires SM90+",
)
def test_sigmoid_topk_mega_pre_dispatch_narrow_rows_not_covered() -> None:
    s, b = torch.zeros(4, 256, device="cuda"), torch.zeros(256, device="cuda")
    assert not sigmoid_mega_covered(
        s, b, 8, torch.zeros(4, 768, dtype=torch.bfloat16, device="cuda"), None
    )
    assert sigmoid_mega_covered(
        s, b, 8, torch.zeros(4, 1024, dtype=torch.bfloat16, device="cuda"), None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
