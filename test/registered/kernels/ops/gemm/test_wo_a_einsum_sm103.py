"""SM103a Split-K=2 2-CTA DSMEM MXFP8 wo_a_einsum unit tests."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm import dsv4_wo_a_einsum_sm103 as wo
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-c", runner_config="4-gpu-gb300")

sm103_only = pytest.mark.skipif(
    not torch.cuda.is_available() or not wo.is_wo_a_einsum_sm103_supported(),
    reason="requires SM103a with deep_gemm headers",
)


def _dequant(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    m = q.shape[0]
    rows = torch.arange(m, device=q.device)
    tsf = sf.view(torch.uint8).view(64, 32, 4, 4)[:, rows & 31, rows >> 5, :]
    tsf = tsf.permute(1, 0, 2).reshape(m, 256)
    scale = torch.where(tsf == 0, 0.0, (tsf.to(torch.int32) << 23).view(torch.float32))
    return (q.float().view(m, 256, 32) * scale.unsqueeze(-1)).reshape(m, 8192)


def _make_inputs(m: int, *, pad_g: int = wo.GROUPS, s_pad: int = 0, seed: int = 0):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8 as quant_fp8,
    )
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import quantize_wo_a

    G, R, K, SK = wo.GROUPS, wo.RANK, wo.GROUP_K, wo.SCALE_K
    dev, fp8, i32 = "cuda", torch.float8_e4m3fn, torch.int32
    g = torch.Generator(device=dev).manual_seed(seed + m)
    o = torch.randn((m, pad_g, K), device=dev, dtype=torch.bfloat16, generator=g)
    w = torch.randn((G, R, K), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
    w_fp8, w_sf = quantize_wo_a(w)
    w_sf_t = wo.pretranspose_wo_a_weight_scales(w_sf)
    o_fp8 = torch.empty((m, pad_g, K), device=dev, dtype=fp8)
    o_s = torch.zeros((pad_g, SK, ((m + 3) & ~3) + s_pad), device=dev, dtype=i32)
    for grp in range(pad_g):
        q_g, s_g = quant_fp8(
            o[:, grp, :].contiguous(),
            32,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        o_fp8[:, grp, :].copy_(q_g)
        o_s[grp, :, :m].copy_(s_g.transpose(0, 1))
    y = torch.empty((m, G * R), device=dev, dtype=fp8)
    y_sf = torch.full((1, 64, 32, 4), -1, device=dev, dtype=i32)
    o_s_v = o_s[:G, :, :m].permute(2, 0, 1)
    return o_fp8[:, :G, :], o_s_v, w_fp8, w_sf, w_sf_t, y, y_sf


def _assert_parity(o_fp8, o_s, w_fp8, w_sf, w_sf_t, y, y_sf, *, use_pdl: bool):
    import deep_gemm

    m = o_fp8.shape[0]
    assert wo.can_use_wo_a_einsum_sm103(o_fp8, o_s, w_fp8, w_sf_t, y, y_sf)
    ref = torch.empty((m, wo.GROUPS, wo.RANK), device="cuda", dtype=torch.bfloat16)
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd", (o_fp8, o_s), (w_fp8, w_sf), ref, recipe=(1, 1, 32)
    )
    wo.wo_a_einsum_mxfp8_sm103(o_fp8, o_s, w_fp8, w_sf_t, y, y_sf, use_pdl=use_pdl)
    got = _dequant(y, y_sf).flatten()
    cos = torch.nn.functional.cosine_similarity(got, ref.float().flatten(), dim=0)
    assert cos.item() > 0.998, f"M={m}: cos={cos.item():.6f}"


@sm103_only
@pytest.mark.parametrize("m", [1, 24, 48, 96, 128])
def test_matches_deepgemm(m: int):
    args = _make_inputs(m, seed=10)
    _assert_parity(*args, use_pdl=False)
    if m < 128:
        pad = torch.arange(m, 128, device="cuda")
        sf_u8 = args[-1].view(torch.uint8).view(64, 32, 4, 4)
        assert torch.all(sf_u8[:, pad & 31, pad >> 5, :] == 0)


@sm103_only
def test_pdl_padded_strides_and_cuda_graph():
    args = _make_inputs(48, pad_g=16, s_pad=16, seed=77)
    _assert_parity(*args, use_pdl=True)
    o_fp8, o_s, w_fp8, _, w_sf_t, y, y_sf = args
    g_y, g_ysf = torch.empty_like(y), torch.full_like(y_sf, -1)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wo.wo_a_einsum_mxfp8_sm103(o_fp8, o_s, w_fp8, w_sf_t, g_y, g_ysf, use_pdl=True)
    graph.replay()
    assert torch.equal(g_y.view(torch.uint8), y.view(torch.uint8))
    assert torch.equal(g_ysf, y_sf)


if __name__ == "__main__":
    # The CI suite passes unittest's fail-fast flag to registered scripts.
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
