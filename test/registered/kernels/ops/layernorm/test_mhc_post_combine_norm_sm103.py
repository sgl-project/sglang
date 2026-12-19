"""Early-PDL mHC post-combine-norm decode kernel tests."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
    supports_early_pdl_mhc_post,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-c", runner_config="2-gpu-gb300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not supports_early_pdl_mhc_post(),
    reason="Early-PDL mHC post-combine-norm requires SM100 or SM103",
)

HIDDEN = 5120
EPS = 1e-6


def _post_inputs(m: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    x = torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
    residual = (
        torch.randn((m, 4, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
        * 4
    )
    post = torch.rand((m, 4), device="cuda", generator=g) * 2
    comb = torch.softmax(
        torch.randn((m, 4, 4), device="cuda", generator=g), -1
    ).contiguous()
    pre = torch.rand((m, 4), device="cuda", generator=g)
    weight = (torch.rand((HIDDEN,), device="cuda", generator=g) + 0.5).to(
        torch.bfloat16
    )
    return x, residual, post, comb, pre, weight


@pytest.mark.parametrize(
    "m", [0, 16, 32, 33, 128, 129, 152, 153, 256, 304, 305, 640, 645, 800, 1024, 2048]
)
@pytest.mark.parametrize("quant", [False, True])
def test_post_combine_sm103_matches_fallback_across_boundaries(
    m: int, quant: bool, monkeypatch: pytest.MonkeyPatch
):
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
        mhc_post_combine_norm_decode_sm103,
    )
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    x, residual, post, comb, pre, weight = _post_inputs(m)

    monkeypatch.setenv("SGLANG_OPT_USE_EARLY_PDL_MHC_POST", "0")
    ref_upd, ref_y, ref_q, ref_sf = mhc_post_combine_norm_decode(
        x, residual, post, comb, pre, weight, EPS, quant=quant
    )

    for prefetch_residual in (False, True):
        upd, y, q, sf = mhc_post_combine_norm_decode_sm103(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            EPS,
            quant=quant,
            residual_ready_before_pdl=prefetch_residual,
        )
        assert torch.equal(upd, ref_upd)
        torch.testing.assert_close(y.float(), ref_y.float(), rtol=1e-2, atol=1e-2)
        if m > 0:
            assert (y != ref_y).float().mean().item() < 1e-2
        if quant:
            assert q is not None and ref_q is not None
            assert sf is not None and ref_sf is not None
            if m > 0:
                q_from_y, sf_from_y = flashinfer_mxfp8_quantize(y, True, 32)
                assert torch.equal(q.view(torch.uint8), q_from_y.view(torch.uint8))
                assert torch.equal(sf, sf_from_y.reshape(-1))
            else:
                assert torch.equal(sf, ref_sf)
                assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize(
    ("m", "use_sm103"),
    [(640, True), (800, True), (1024, True), (2048, True), (2049, False)],
)
def test_post_combine_sm103_dispatch(m, use_sm103, monkeypatch):
    from sglang.kernels.ops.layernorm import mhc_post_combine_norm_sm103
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )

    monkeypatch.setenv("SGLANG_OPT_USE_EARLY_PDL_MHC_POST", "1")
    with patch.object(
        mhc_post_combine_norm_sm103,
        "mhc_post_combine_norm_decode_sm103",
        wraps=mhc_post_combine_norm_sm103.mhc_post_combine_norm_decode_sm103,
    ) as fast_path:
        mhc_post_combine_norm_decode(*_post_inputs(m), EPS)
    assert fast_path.called == use_sm103


@pytest.mark.parametrize("m", [16, 48, 256, 645, 800, 1024])
@pytest.mark.parametrize("block_m", [64, 128])
def test_post_combine_sm103_moe_input_matches_mega_moe_pre_dispatch(
    m: int, block_m: int
):
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
        mhc_post_combine_norm_decode_sm103,
    )
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    def buffers():
        x_buf = torch.zeros((m, HIDDEN), device="cuda", dtype=torch.float8_e4m3fn)
        sf_buf = torch.zeros((m, HIDDEN // 128), device="cuda", dtype=torch.int32)
        shared_rows = (m + block_m - 1) // block_m * ((block_m + 127) // 128 * 128)
        shared_sf = torch.zeros(
            (HIDDEN // 128, shared_rows), device="cuda", dtype=torch.int32
        ).t()
        return x_buf, sf_buf, shared_sf

    x, residual, post, comb, pre, weight = _post_inputs(m, seed=7)
    moe_x, moe_sf, moe_shared_sf = buffers()
    upd, y, _, _ = mhc_post_combine_norm_decode_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        EPS,
        moe_input=(moe_x, moe_sf, moe_shared_sf, block_m),
    )
    upd_plain, y_plain, _, _ = mhc_post_combine_norm_decode_sm103(
        x, residual, post, comb, pre, weight, EPS
    )
    assert torch.equal(upd, upd_plain) and torch.equal(y, y_plain)

    ref_x, ref_sf, ref_shared_sf = buffers()
    top_k = 6
    mega_moe_pre_dispatch(
        y_plain,
        torch.empty((m, top_k), device="cuda", dtype=torch.int32),
        torch.empty((m, top_k), device="cuda", dtype=torch.float32),
        ref_x,
        ref_sf,
        torch.empty((m, top_k), device="cuda", dtype=torch.int64),
        torch.empty((m, top_k), device="cuda", dtype=torch.float32),
        shared_x_sf=ref_shared_sf,
        shared_block_m=block_m,
        copy_topk=False,
    )
    assert torch.equal(moe_x.view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(moe_sf, ref_sf)
    assert torch.equal(moe_shared_sf, ref_shared_sf)


def test_post_combine_sm103_back_to_back_pdl_no_race():
    """Chaining two calls directly on the updated residual must be race-free by default."""
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
        mhc_post_combine_norm_decode_sm103,
    )

    m = 48
    x1, r0, post1, comb1, pre1, w1 = _post_inputs(m, seed=11)
    x2, _, post2, comb2, pre2, w2 = _post_inputs(m, seed=29)

    r1_ref, _, _, _ = mhc_post_combine_norm_decode_sm103(
        x1, r0, post1, comb1, pre1, w1, EPS
    )
    torch.cuda.synchronize()
    r2_ref, y2_ref, _, _ = mhc_post_combine_norm_decode_sm103(
        x2, r1_ref, post2, comb2, pre2, w2, EPS
    )

    for _ in range(32):
        r1, _, _, _ = mhc_post_combine_norm_decode_sm103(
            x1, r0, post1, comb1, pre1, w1, EPS
        )
        r2, y2, _, _ = mhc_post_combine_norm_decode_sm103(
            x2, r1, post2, comb2, pre2, w2, EPS
        )
        assert torch.equal(r2, r2_ref)
        assert torch.equal(y2, y2_ref)


def test_post_combine_sm103_unaligned_and_cuda_graph(monkeypatch: pytest.MonkeyPatch):
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
        mhc_post_combine_norm_decode_sm103,
    )

    m = 32
    x, residual, post, comb, pre, weight = _post_inputs(m, seed=7)

    # 4-byte-aligned contiguous post falls back to the generic scalar-ldg kernel,
    # while SM103 itself requires 16-byte alignment on post/comb/pre.
    monkeypatch.setenv("SGLANG_OPT_USE_EARLY_PDL_MHC_POST", "0")
    ref_fb_upd, ref_fb_y, _, _ = mhc_post_combine_norm_decode(
        x, residual, post, comb, pre, weight, EPS
    )
    monkeypatch.setenv("SGLANG_OPT_USE_EARLY_PDL_MHC_POST", "1")
    post_buf = torch.empty(m * 4 + 1, device="cuda", dtype=torch.float32)
    post_unaligned = post_buf[1:].view(m, 4).copy_(post)
    assert post_unaligned.is_contiguous() and (post_unaligned.data_ptr() & 15) == 4
    fb_upd, fb_y, _, _ = mhc_post_combine_norm_decode(
        x, residual, post_unaligned, comb, pre, weight, EPS
    )
    assert torch.equal(fb_upd, ref_fb_upd)
    assert torch.equal(fb_y, ref_fb_y)

    # CUDA Graph capture & replay (both quant=True and residual_ready_before_pdl=True).
    ref_upd, ref_y, ref_q, ref_sf = mhc_post_combine_norm_decode_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        EPS,
        quant=True,
        residual_ready_before_pdl=True,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_upd, g_y, g_q, g_sf = mhc_post_combine_norm_decode_sm103(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            EPS,
            quant=True,
            residual_ready_before_pdl=True,
        )
    g.replay()
    assert torch.equal(g_upd, ref_upd)
    assert torch.equal(g_y, ref_y)
    assert torch.equal(g_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(g_sf, ref_sf)


@pytest.mark.parametrize("m", [0, 16, 48, 128, 304, 768, 960, 1344])
def test_post_combine_sm103_skip_output_matches_full_quant(m: int):
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
        mhc_post_combine_norm_decode_sm103,
    )

    x, residual, post, comb, pre, weight = _post_inputs(m, seed=41)
    ref_upd, _, ref_q, ref_sf = mhc_post_combine_norm_decode_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        EPS,
        quant=True,
        residual_ready_before_pdl=True,
        skip_output=False,
    )
    skip_upd, skip_y, skip_q, skip_sf = mhc_post_combine_norm_decode_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        EPS,
        quant=True,
        residual_ready_before_pdl=True,
        skip_output=True,
    )
    assert skip_y.shape == (m, HIDDEN) and skip_y.dtype == torch.bfloat16
    assert torch.equal(skip_upd, ref_upd)
    assert torch.equal(skip_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(skip_sf, ref_sf)


if __name__ == "__main__":
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
