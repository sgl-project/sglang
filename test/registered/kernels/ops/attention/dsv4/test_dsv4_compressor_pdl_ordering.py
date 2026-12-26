"""PDL ordering and transitive-barrier regression tests for DSV4 compressor kernels."""

from __future__ import annotations

import sys

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.dsv4 import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
    compress_forward,
    compress_norm_rope_store,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import make_legacy_context, make_state_pool

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_SPIN, _PAGE_SIZE = 200_000, 64
_REQUIRES_PDL = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_arch_support_pdl(),
    reason="PDL griddepcontrol requires an SM90+ CUDA GPU.",
)


@triton.jit
def _late_copy_kernel(dst_a, src_a, n_a, dst_b, src_b, n_b, spin, BLOCK: tl.constexpr):
    # Releases the next PDL kernel immediately, then writes inputs late after spinning.
    tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for _ in range(spin):
        acc = acc * 0.5 + 1.0
    late = tl.where(acc < 0.0, 1, 0)  # always 0; keeps spin ahead of global stores
    for start in range(0, n_a, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n_a
        tl.store(dst_a + offs, tl.load(src_a + offs, mask=m) + late, mask=m)
    for start in range(0, n_b, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n_b
        tl.store(dst_b + offs, tl.load(src_b + offs, mask=m) + late, mask=m)


def _late_copy(dst_a, src_a, dst_b=None, src_b=None) -> None:
    a_d, a_s = dst_a.view(torch.int32).reshape(-1), src_a.view(torch.int32).reshape(-1)
    b_d = a_d if dst_b is None else dst_b.view(torch.int32).reshape(-1)
    b_s = a_s if src_b is None else src_b.view(torch.int32).reshape(-1)
    n_b = 0 if dst_b is None else b_d.numel()
    _late_copy_kernel[(1,)](a_d, a_s, a_d.numel(), b_d, b_s, n_b, _SPIN, BLOCK=256)


def _poison_decode_(plan_d: torch.Tensor) -> None:
    # Safe in-bounds non-boundary DecodePlan: seq_len=1, write_loc=0, read_page_*=0.
    words = plan_d.view(torch.int32).reshape(-1, 4)
    words.zero_()
    words[:, 0] = 1


def _freqs(max_pos: int) -> torch.Tensor:
    return precompute_freqs_cis(64, max_pos + 1, 0, 10000, 1, 32, 1).cuda()


@_REQUIRES_PDL
@torch.inference_mode()
def test_c128_three_grid_transitive_bypass() -> None:
    """write_c128_prefill with counter_w==0 must still PDL-wait before exiting."""
    torch.manual_seed(0)
    dev, seq_len, hd = torch.device("cuda"), 2048, 512
    z1 = torch.zeros(1, dtype=torch.int64, device=dev)
    seq = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    r2t = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    plan = CompressorPrefillPlan.generate(
        128, z1, seq, seq, r2t, z1, 128, 128, seq_len, use_cuda_graph=True
    )
    assert plan.plan_w.shape[0] == seq_len
    assert (plan.plan_w.view(torch.int32)[:, 0] == -1).all()

    pool = make_state_pool(1, 128, hd)
    kv_in = torch.randn(seq_len, hd * 2, device=dev, dtype=torch.bfloat16)
    ape = torch.randn(128, hd, device=dev, dtype=torch.bfloat16)
    kv_out = torch.empty((seq_len, hd), device=dev, dtype=torch.bfloat16)
    w = torch.randn(hd, device=dev, dtype=torch.bfloat16)
    loc = torch.zeros(seq_len, dtype=torch.int64, device=dev)
    loc[127::128] = torch.arange(1, 17, dtype=torch.int64, device=dev)
    kw = dict(norm_weight=w, norm_eps=1e-6, freq_cis=_freqs(seq_len), page_size=1)
    ref = torch.zeros(17, hd, device=dev, dtype=torch.bfloat16)

    def _cf(x, pl, out):
        compress_forward(pool, x, ape, pl, head_dim=hd, compress_ratio=128, out=out)

    def _st(kv, pl, ol, dst):
        u8 = dst.view(torch.uint8)
        compress_norm_rope_store(kv, pl, out_loc=ol, kvcache=u8, bf16_store=True, **kw)

    _cf(kv_in, plan, kv_out)
    torch.cuda.synchronize()
    _st(kv_out, plan, loc, ref)
    torch.cuda.synchronize()
    cache = torch.zeros_like(ref)

    def _run() -> None:
        kv_out.fill_(float("nan"))
        cache.zero_()
        _cf(kv_in, plan, kv_out)
        _st(kv_out, plan, loc, cache)

    _run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    for step in (_run, graph.replay):
        for _ in range(50):
            step()
            torch.cuda.synchronize()
            assert torch.isfinite(cache).all() and torch.equal(cache, ref)

    # Deterministic 3-grid bypass: late G1 -> all-invalid write_c128_prefill -> G3.
    n = 16
    kv_ok = torch.randn(n, hd, device=dev, dtype=torch.bfloat16)
    kv_live, empty_out = kv_ok.clone(), kv_in.new_empty((0, hd))
    e_c = torch.empty((0, 16), dtype=torch.uint8, device=dev)
    w_only = CompressorPrefillPlan(
        128, e_c, torch.full((n, 8), 0xFF, dtype=torch.uint8, device=dev)
    )
    d_plan = make_legacy_context(n, 128, hd).make_decode_plan(
        torch.full((n,), 128, dtype=torch.int64, device=dev)
    )
    d_loc = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
    ref_d = torch.zeros_like(ref)
    _st(kv_ok, d_plan, d_loc, ref_d)
    _late_copy(kv_live, kv_ok)
    _cf(kv_in[:n], w_only, empty_out)
    for _ in range(3):
        kv_live.fill_(float("nan"))
        cache.zero_()
        torch.cuda.synchronize()
        _late_copy(kv_live, kv_ok)
        _cf(kv_in[:n], w_only, empty_out)
        _st(kv_live, d_plan, d_loc, cache)
        torch.cuda.synchronize()
        assert torch.isfinite(cache).all() and torch.equal(cache, ref_d)


@_REQUIRES_PDL
@pytest.mark.parametrize("cr", [128, 4])
@torch.inference_mode()
def test_compress_forward_waits_before_plan_loads(cr: int) -> None:
    """flash_c*_prefill, write_c*_prefill, and flash_c*_decode wait before plan loads."""
    torch.manual_seed(cr)
    dev, hd = torch.device("cuda"), 512
    in_mult, ape_rows, seq_len = (4, 8, 10) if cr == 4 else (2, 128, 132)
    ctx = make_legacy_context(1, cr, hd)
    kv_in = torch.randn(seq_len, hd * in_mult, device=dev, dtype=torch.bfloat16)
    ape = torch.randn(ape_rows, hd, device=dev, dtype=torch.bfloat16)

    def _cf(p, x, pl, out=None):
        return compress_forward(p, x, ape, pl, head_dim=hd, compress_ratio=cr, out=out)

    s_t = torch.tensor([seq_len], dtype=torch.int64)
    good_pre = ctx.make_prefill_plan(s_t, s_t, seq_len)
    ref_pool = make_state_pool(ctx.num_pages, cr, hd)
    ref_out = _cf(ref_pool, kv_in, good_pre)
    live_c, live_w = good_pre.plan_c.clone(), good_pre.plan_w.clone()
    _late_copy(live_c, good_pre.plan_c, live_w, good_pre.plan_w)

    pool, out = make_state_pool(ctx.num_pages, cr, hd), torch.empty_like(ref_out)
    e_c, e_out = (
        torch.empty((0, 16), dtype=torch.uint8, device=dev),
        kv_in.new_empty((0, hd)),
    )
    for write_only in (False, True):
        for _ in range(3):
            pool.zero_()
            live_w.fill_(0xFF)
            if not write_only:
                out.fill_(float("nan"))
                live_c.fill_(0xFF)
            torch.cuda.synchronize()
            if write_only:
                _late_copy(live_w, good_pre.plan_w)
                _cf(pool, kv_in, CompressorPrefillPlan(cr, e_c, live_w), e_out)
            else:
                _late_copy(live_c, good_pre.plan_c, live_w, good_pre.plan_w)
                _cf(pool, kv_in, CompressorPrefillPlan(cr, live_c, live_w), out)
            torch.cuda.synchronize()
            assert torch.equal(pool, ref_pool)
            if not write_only:
                assert torch.isfinite(out).all() and torch.equal(out, ref_out)

    pre = cr - 1
    p_t = torch.tensor([pre], dtype=torch.int64)
    base = make_state_pool(ctx.num_pages, cr, hd)
    _cf(base, kv_in[:pre], ctx.make_prefill_plan(p_t, p_t, pre))
    good_dec = ctx.make_decode_plan(torch.tensor([cr], dtype=torch.int64, device=dev))
    kv_step = kv_in[pre : pre + 1]
    ref_dec = _cf(base.clone(), kv_step, good_dec)
    live_d, dec_out = good_dec.plan_d.clone(), torch.empty_like(ref_dec)
    for _ in range(3):
        pool.copy_(base)
        dec_out.fill_(float("nan"))
        _poison_decode_(live_d)
        torch.cuda.synchronize()
        _late_copy(live_d, good_dec.plan_d)
        _cf(pool, kv_step, CompressorDecodePlan(cr, live_d), dec_out)
        torch.cuda.synchronize()
        assert torch.isfinite(dec_out).all() and torch.equal(dec_out, ref_dec)


@_REQUIRES_PDL
@pytest.mark.parametrize(
    ("hd", "cr", "use_fp4", "page_bytes"),
    [
        (512, 128, False, KVLayout.V4.page_bytes(_PAGE_SIZE)),
        (128, 4, False, _PAGE_SIZE * 132),
        (128, 4, True, _PAGE_SIZE * 68),
    ],
    ids=["flashmla_v4", "indexer_fp8", "indexer_fp4"],
)
@pytest.mark.parametrize("mode", ["decode", "extend"])
@torch.inference_mode()
def test_compress_norm_rope_store_waits_before_plan_and_out_loc_loads(
    hd: int, cr: int, use_fp4: bool, page_bytes: int, mode: str
) -> None:
    """fused_norm_rope_* must PDL-wait before reading plan_d/plan_c and out_loc."""
    torch.manual_seed(hd + cr + int(use_fp4))
    dev, n = torch.device("cuda"), (4 if cr == 4 else 2)
    idx = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
    if mode == "decode":
        good_plan = make_legacy_context(n, cr, hd).make_decode_plan(idx * cr)
        good_loc, max_pos = idx, n * cr
    else:
        num_q = n * cr
        q_t = torch.tensor([num_q], dtype=torch.int64)
        good_plan = make_legacy_context(1, cr, hd).make_prefill_plan(q_t, q_t, num_q)
        good_loc = torch.zeros(num_q, dtype=torch.int64, device=dev)
        good_loc[cr - 1 :: cr] = idx
        max_pos = num_q

    kv = torch.randn(n, hd, device=dev, dtype=torch.bfloat16)
    w = torch.randn(hd, device=dev, dtype=torch.bfloat16)
    ref = torch.zeros(1, page_bytes, dtype=torch.uint8, device=dev)
    kw = dict(norm_weight=w, norm_eps=1e-6, freq_cis=_freqs(max_pos), use_fp4=use_fp4)
    compress_norm_rope_store(
        kv, good_plan, out_loc=good_loc, kvcache=ref, page_size=_PAGE_SIZE, **kw
    )
    assert ref.any()

    good_h, live_h, live_loc = good_plan[1], good_plan[1].clone(), good_loc.clone()
    _late_copy(live_h, good_h, live_loc, good_loc)
    live_plan = (
        CompressorDecodePlan(cr, live_h)
        if mode == "decode"
        else CompressorPrefillPlan(cr, live_h, good_plan.plan_w)
    )
    cache = torch.zeros_like(ref)
    for poison_h in (True, False):
        for _ in range(3):
            cache.zero_()
            live_loc.zero_()
            if poison_h:
                _poison_decode_(live_h) if mode == "decode" else live_h.fill_(0xFF)
                torch.cuda.synchronize()
                _late_copy(live_h, good_h, live_loc, good_loc)
            else:
                live_h.copy_(good_h)
                torch.cuda.synchronize()
                _late_copy(live_loc, good_loc)
            compress_norm_rope_store(
                kv,
                live_plan,
                out_loc=live_loc,
                kvcache=cache,
                page_size=_PAGE_SIZE,
                **kw,
            )
            torch.cuda.synchronize()
            assert torch.equal(cache, ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
