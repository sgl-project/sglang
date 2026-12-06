"""SM12x sparse MLA over the V4.1 KV records (MXFP8 main cache, FP4 compressed cache)."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_v41,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12):
    pytest.skip("SM12x sparse MLA requires CUDA SM12x", allow_module_level=True)

from sglang.kernels.ops.attention.flash_mla_sm120 import (  # noqa: E402
    flash_mla_with_kvcache_sm120,
    flashinfer_supports_dsv41_kv,
)

if not flashinfer_supports_dsv41_kv():
    pytest.skip("FlashInfer lacks the DSV4_1 sparse MLA", allow_module_level=True)

PAGE = 256
SCALE = 512**-0.5
# Measured 3.4-3.9% on RTX PRO 6000 (q rounded to fp8 for the MMA); reading the pages
# with the interleaved layout instead gives order-1 error.
ERR_BOUND = 0.06


def _pool(layout: KVLayout, pages: int, page_size: int) -> torch.Tensor:
    """A pool's padded pages holding O(1) values, viewed as the DSV4 backend passes them."""
    buf = torch.zeros(
        pages, layout.page_bytes(page_size), dtype=torch.uint8, device="cuda"
    )
    data_end = page_size * layout.data_bytes
    scales = buf[:, data_end : data_end + page_size * layout.scale_bytes]
    if layout.encoding is KVLayout.V41:
        data = torch.randn(pages, data_end, device="cuda").to(torch.float8_e4m3fn)
        buf[:, :data_end] = data.view(torch.uint8)
        scales.copy_(
            torch.randint(126, 129, scales.shape, dtype=torch.uint8, device="cuda")
        )
    else:
        buf[:, :data_end] = torch.randint(
            0, 256, (pages, data_end), dtype=torch.uint8, device="cuda"
        )
        e4m3 = torch.empty(scales.shape, device="cuda").uniform_(0.1, 0.4)
        scales.copy_(e4m3.to(torch.float8_e4m3fn).view(torch.uint8))
    rows = page_size * layout.bytes_per_token
    return buf, buf[:, :rows].view(pages, page_size, 1, layout.bytes_per_token)


def _reference(q, caches, sink):
    keys, masks = [], []
    for buf, layout, page_size, idx, lens in caches:
        flat = idx.clamp(min=0).reshape(-1)
        k = dequantize_k_cache_paged_v41(buf, flat, page_size, layout=layout)
        keys.append(k.view(idx.shape[0], idx.shape[1], 512).float())
        pos = torch.arange(idx.shape[1], device="cuda").view(1, -1)
        masks.append((idx >= 0) & (pos < lens.view(-1, 1)))
    k, mask = torch.cat(keys, 1), torch.cat(masks, 1)
    s = torch.einsum("thd,tkd->thk", q.float(), k) * SCALE
    s = s.masked_fill(~mask.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse.unsqueeze(-1)).nan_to_num(0.0)
    out = torch.einsum("thk,tkd->thd", p, k) * torch.sigmoid(lse - sink).unsqueeze(-1)
    return out.nan_to_num(0.0)


@pytest.mark.parametrize("tokens", [6, 64, 160])
@pytest.mark.parametrize("extra", ["none", "c1", "c2"])
def test_v41_records_match_dequantized_attention(tokens, extra):
    torch.manual_seed(0)
    heads = 8
    swa_buf, swa = _pool(KVLayout.V41, 32, PAGE)
    q = torch.randn(tokens, heads, 512, device="cuda").to(torch.bfloat16)
    sink = torch.randn(heads, device="cuda")
    start = torch.randint(
        0, 32 * PAGE - 128, (tokens, 1), device="cuda", dtype=torch.int32
    )
    idx = start + torch.arange(128, device="cuda", dtype=torch.int32)
    lens = torch.full((tokens,), 128, dtype=torch.int32, device="cuda")
    # The last row is a padded graph row: no valid slot anywhere.
    idx[-1], lens[-1] = -1, 0
    caches = [(swa_buf, KVLayout.V41, PAGE, idx, lens)]
    kwargs = dict(kv_layout=KVLayout.V41)
    if extra != "none":
        page = PAGE if extra == "c1" else PAGE // 2
        ext_buf, ext = _pool(KVLayout.V41_FP4, 32, page)
        eidx = torch.randint(
            0, 32 * page, (tokens, 512), dtype=torch.int32, device="cuda"
        )
        elen = torch.randint(256, 513, (tokens,), dtype=torch.int32, device="cuda")
        eidx[-1], elen[-1] = -1, 0
        caches.append((ext_buf, KVLayout.V41_FP4, page, eidx, elen))
        kwargs.update(
            extra_k_cache=ext,
            extra_indices_in_kvcache=eidx.unsqueeze(1),
            extra_topk_length=elen,
            extra_kv_layout=KVLayout.V41_FP4,
        )
    out = flash_mla_with_kvcache_sm120(
        q=q.unsqueeze(1),
        k_cache=swa,
        head_dim_v=512,
        softmax_scale=SCALE,
        indices=idx.unsqueeze(1),
        topk_length=lens,
        attn_sink=sink,
        **kwargs,
    )[0].squeeze(1)
    ref = _reference(q, caches, sink)
    assert torch.all(out[-1] == 0)
    err = ((out[:-1].float() - ref[:-1]).norm() / ref[:-1].norm()).item()
    # FlashInfer runs the MMA in fp8; a misread page or scale layout is O(1).
    assert err < ERR_BOUND, err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
