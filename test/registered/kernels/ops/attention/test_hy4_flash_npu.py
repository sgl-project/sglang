"""NPU kernel & operator tests for Hy4-Flash (iHC, IndexPool, window, attention sinks)."""

from __future__ import annotations

import math
import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa import hy4_flash_indexpool as indexpool_kernels
from sglang.kernels.ops.layernorm.hy4_ihc import (
    fused_hy4_ihc_post,
    hy4_ihc_post_pre_norm,
)
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    _apply_sparse_attn_sink,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU is required")


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    [
        pytest.param(1, 3072, id="hy4-flash-decode-t1"),
        pytest.param(16, 3072, id="hy4-flash-prefill-t16"),
    ],
)
@torch.no_grad()
def test_hy4_ihc_npu_parity(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    hc_mult = 4
    device = torch.device("npu")
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=device
    )
    output = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    post = torch.rand(num_tokens, hc_mult, dtype=torch.float32, device=device)
    hc_fn = (
        torch.randn(
            2 * hc_mult, hc_mult * hidden_size, dtype=torch.float32, device=device
        )
        * 0.02
    )
    hc_scale = torch.tensor([0.5, 0.7], dtype=torch.float32, device=device)
    hc_base = torch.randn(2 * hc_mult, dtype=torch.float32, device=device) * 0.1
    rms_w = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)

    actual_post = fused_hy4_ihc_post(output, residual, post)
    expected_post = (
        post.cpu().unsqueeze(-1) * output.cpu().float().unsqueeze(1)
        + residual.cpu().float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(actual_post.cpu(), expected_post, rtol=1e-2, atol=1e-2)

    new_res, y, next_post = hy4_ihc_post_pre_norm(
        output,
        residual,
        post,
        hc_fn,
        hc_scale,
        hc_base,
        2.0,
        1e-5,
        1e-6,
        rms_w,
        1e-5,
    )
    ref_res, ref_y, ref_post = hy4_ihc_post_pre_norm(
        output.cpu(),
        residual.cpu(),
        post.cpu(),
        hc_fn.cpu(),
        hc_scale.cpu(),
        hc_base.cpu(),
        2.0,
        1e-5,
        1e-6,
        rms_w.cpu(),
        1e-5,
    )
    torch.testing.assert_close(new_res.cpu(), ref_res, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y.cpu(), ref_y, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(next_post.cpu(), ref_post, rtol=1e-3, atol=1e-3)


@torch.no_grad()
def test_hy4_indexpool_and_window_npu():
    torch.manual_seed(42)
    device = torch.device("npu")
    kv_page_size = 128
    index_page_size = 128
    num_pages = 4
    dim = 128
    num_heads = 16
    ratio = 4

    index_buf = torch.zeros(
        (num_pages, index_page_size, 1, dim), dtype=torch.bfloat16, device=device
    )
    raw_keys = torch.zeros(
        (num_pages * kv_page_size, dim), dtype=torch.bfloat16, device=device
    )
    wv_t = torch.randn(dim, dim, dtype=torch.float32, device=device) * 0.05
    wg_t = torch.randn(dim, dim, dtype=torch.float32, device=device) * 0.05
    ape = torch.randn(ratio, dim, dtype=torch.float32, device=device) * 0.1
    key_norm = torch.ones(dim, dtype=torch.float32, device=device)
    inv_freq = 10_000_000.0 ** (
        -torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0
    )

    pages = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    raw_keys[128:140] = torch.randn(12, dim, dtype=torch.bfloat16, device=device)
    member_slots = torch.tensor(
        [[128, 129, 130, 131], [132, 133, 134, 135], [136, 137, 138, 139]],
        dtype=torch.int64,
        device=device,
    )
    indexpool_kernels.indexpool_pool_write(
        raw_keys,
        member_slots,
        torch.tensor([0, 4, 8], dtype=torch.int64, device=device),
        torch.tensor([128, 132, 136], dtype=torch.int64, device=device),
        wv_t,
        wg_t,
        ape,
        key_norm,
        1e-5,
        inv_freq,
        index_buf,
        index_page_size,
    )

    q_pos = torch.tensor([13], dtype=torch.int64, device=device)
    q_out, w_out = indexpool_kernels.indexpool_query(
        torch.randn(1, num_heads * dim, dtype=torch.bfloat16, device=device),
        q_pos,
        torch.rand(1, num_heads, dtype=torch.bfloat16, device=device) + 0.1,
        inv_freq,
        num_heads,
    )
    logits = indexpool_kernels.indexpool_logits(
        q_out,
        w_out,
        pages,
        torch.tensor([0], dtype=torch.int64, device=device),
        q_pos,
        index_buf,
        index_page_size,
        num_groups=4,
        kv_page_size=kv_page_size,
    )
    assert torch.isfinite(logits[0, :3]).all()
    assert logits[0, 3].item() == float("-inf")

    values, picked = torch.topk(logits, 2, dim=-1, sorted=False)
    expanded = indexpool_kernels.indexpool_expand(
        picked,
        values,
        q_pos,
        pages,
        torch.tensor([0], dtype=torch.int64, device=device),
        None,
        topk=16,
        kv_page_size=kv_page_size,
        logical_only=True,
    )
    valid = expanded[0][expanded[0] >= 0].cpu().tolist()
    assert len(valid) == 10
    assert valid[-2:] == [12, 13]

    win = indexpool_kernels.window_indices(
        torch.tensor([130], dtype=torch.int64, device=device),
        pages,
        torch.tensor([0], dtype=torch.int64, device=device),
        None,
        window=4,
        topk=8,
        kv_page_size=kv_page_size,
        logical_only=True,
    )
    assert win[0].cpu().tolist() == [127, 128, 129, 130, -1, -1, -1, -1]


@torch.no_grad()
def test_ascend_sparse_attn_sink_npu():
    torch.manual_seed(7)
    device = torch.device("npu")
    t, h, s, d = 4, 8, 16, 64
    q = torch.randn(t, h, d, dtype=torch.float32, device=device)
    k = torch.randn(t, s, d, dtype=torch.float32, device=device)
    v = torch.randn(t, s, d, dtype=torch.float32, device=device)
    sink = torch.randn(h, dtype=torch.float32, device=device)
    scores = torch.einsum("thd,tsd->ths", q, k) * (1.0 / math.sqrt(d))
    smax = scores.max(dim=-1, keepdim=True).values
    exp_s = torch.exp(scores - smax)
    ssum = exp_s.sum(dim=-1, keepdim=True)
    base_out = torch.einsum("ths,tsd->thd", exp_s / ssum, v)

    actual = _apply_sparse_attn_sink(base_out, smax, ssum, sink, h)
    scores_sink = torch.cat([scores, sink.view(1, h, 1).expand(t, h, 1)], dim=-1)
    ref_out = torch.einsum(
        "ths,tsd->thd", torch.softmax(scores_sink, dim=-1)[..., :s], v
    )
    torch.testing.assert_close(actual.cpu(), ref_out.cpu(), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
