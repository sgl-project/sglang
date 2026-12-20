"""XPU DeepSeek-V4.1 prefill CP on MXFP8 rows: the copied workspace rows must
dequantize exactly like the paged cache, and the paged MXFP8 sparse kernel on them
must match the bf16 sparse-prefill kernel on the dequantized workspace."""

import sys

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU required")

DEVICE = "xpu"
D = 512
ROW = 528
SCALE_GROUP = 32


def _paged_v41_cache(num_pages, page_size):
    """A V41_NEW paged cache of valid MXFP8 rows, pages padded like the pool."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    page_bytes = KVLayout.V41_NEW.page_bytes(page_size)
    cache = torch.zeros(num_pages, page_bytes, dtype=torch.uint8, device=DEVICE)
    kv = torch.randn(num_pages, page_size, D // SCALE_GROUP, SCALE_GROUP, device=DEVICE)
    scale = torch.pow(2, (kv.abs().amax(-1) / 448).clamp_min(1e-4).log2().ceil())
    data = (kv / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    rows = cache[:, : page_size * ROW].view(num_pages, page_size, ROW)
    rows[..., :D].copy_(data.view(num_pages, page_size, D).view(torch.uint8))
    rows[..., D:].copy_(scale.to(torch.float8_e8m0fnu).view(torch.uint8))
    return cache


@pytest.mark.parametrize("page_size", [64, 256])
@pytest.mark.parametrize("num_tokens", [1, 37, 1000])
def test_gather_rows_dequantize_like_the_cache(page_size, num_tokens):
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_dsv4,
        gather_k_cache_rows_v41_fp8,
    )

    torch.manual_seed(0)
    cache = _paged_v41_cache(num_pages=24, page_size=page_size)
    ids = torch.randint(
        0, 24 * page_size, (num_tokens,), device=DEVICE, dtype=torch.int32
    )
    padded = -(-num_tokens // 64) * 64
    ws = torch.zeros(padded, ROW, dtype=torch.uint8, device=DEVICE)
    gather_k_cache_rows_v41_fp8(
        cache, ids, page_size=page_size, out=ws[:num_tokens], layout="v41_new"
    )

    ref = dequantize_k_cache_paged_dsv4(
        cache, ids, page_size=page_size, layout="v41_new"
    )
    out = dequantize_k_cache_paged_dsv4(
        ws.view(-1, 64 * ROW),
        torch.arange(num_tokens, device=DEVICE, dtype=torch.int32),
        page_size=64,
        layout="v41_new",
    )
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("num_q,width", [(96, 256), (512, 640)])
def test_fp8_kernel_matches_bf16_workspace(num_q, width):
    from sgl_kernel import (
        flash_mla_features,
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
    )

    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_dsv4,
    )

    if not flash_mla_features().fp8_paged_prefill:
        pytest.skip("sgl_kernel has no paged MXFP8 sparse prefill")
    torch.manual_seed(1)
    n_rows = 2048
    ws = _paged_v41_cache(num_pages=n_rows // 64, page_size=64)
    kv_bf16 = dequantize_k_cache_paged_dsv4(
        ws,
        torch.arange(n_rows, device=DEVICE, dtype=torch.int32),
        page_size=64,
        layout="v41_new",
    )
    q = torch.randn(num_q, 64, D, device=DEVICE, dtype=torch.bfloat16) * 0.5
    sink = torch.randn(64, device=DEVICE, dtype=torch.float32) * 0.25
    lens = torch.randint(1, width + 1, (num_q,), device=DEVICE, dtype=torch.int32)
    idx = torch.randint(0, n_rows, (num_q, width), device=DEVICE, dtype=torch.int32)
    idx = torch.where(torch.arange(width, device=DEVICE)[None] < lens[:, None], idx, -1)
    scale = D**-0.5

    ref = flash_mla_sparse_fwd(
        q=q,
        kv=kv_bf16,
        indices=idx.unsqueeze(1),
        sm_scale=scale,
        d_v=D,
        attn_sink=sink,
        topk_length=lens,
    )[0]
    out = flash_mla_with_kvcache(
        q=q.unsqueeze(1),
        k_cache=ws.view(-1, 64 * ROW).view(torch.float8_e4m3fn).view(-1, 64, 1, ROW),
        head_dim_v=D,
        block_table=None,
        cache_seqlens=None,
        softmax_scale=scale,
        is_fp8_kvcache=True,
        indices=idx.unsqueeze(1),
        topk_length=lens,
        attn_sink=sink,
        is_prefill=True,
    )[0].squeeze(1)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
