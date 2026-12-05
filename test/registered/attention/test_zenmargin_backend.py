"""ZenMargin attention backend: KV pool geometry and in-place token writes.

Skipped without the `zen_margin` package (https://github.com/wrencanfly/ZenMargin) or an SM120 GPU.
"""

import math

import pytest
import torch

from sglang.srt.layers.attention.zenmargin_backend import ZENMARGIN_BYTES_PER_TOKEN_HEAD
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

zm_ref = pytest.importorskip("zen_margin.reference")

PAGE = 64


def test_pool_page_half_is_one_limb_record():
    """The pool stores ZenMargin records as bytes: the K half of a page (64 tokens x 144 bytes per KV head)
    must be exactly one limb record, or the backend's [num_pages, H, REC] views read the wrong bytes."""
    assert zm_ref.STAGE == PAGE
    assert PAGE * (ZENMARGIN_BYTES_PER_TOKEN_HEAD // 2) == zm_ref.REC


def _sm120():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(not _sm120(), reason="ZenMargin kernels are built for sm_120a")
def test_in_place_writes_match_one_shot_packing():
    """Chunked prefill with a prefix that is not page-aligned, then token-by-token decoding, written in place
    into pages that start out as garbage (reused pool pages): attention must stay finite and match the cache
    packed in one shot from the same tokens (only re-quantised value blocks may differ, slightly)."""
    import zen_margin.paged as zp

    torch.manual_seed(0)
    dev = "cuda"
    H, G, D = 8, 4, 128
    T1, T2, TD = 1000, 1500, 40
    T = T1 + T2 + TD
    basis = torch.randn(16, D, device=dev)
    K = ((torch.randn(T, H, 16, device=dev) @ basis) * 0.6 + torch.randn(T, H, D, device=dev) * 0.4
         + torch.randn(1, H, D, device=dev) * 2.0).bfloat16()
    V = torch.randn(T, H, D, device=dev).bfloat16()
    q = torch.randn(T, H * G, D, device=dev).bfloat16()
    gk, gv, mu = zp.calibrate(K[:2048].transpose(0, 1).contiguous(), V[:2048].transpose(0, 1).contiguous())
    gk, gv = gk * 2, gv * 2

    n_pages = -(-T // PAGE)
    num_pages = n_pages + 16
    rec1 = torch.randint(0, 256, (num_pages, H, zm_ref.REC), device=dev, dtype=torch.uint8)
    rec2 = torch.randint(0, 256, (num_pages, H, zm_ref.REC), device=dev, dtype=torch.uint8)
    pages = torch.randperm(num_pages, device=dev)[:n_pages].int()
    page_table = torch.zeros(1, n_pages + 8, device=dev, dtype=torch.int32)
    page_table[0, :n_pages] = pages

    for P, n in ((0, T1), (T1, T2)):
        zp.append_kv(K[P:P + n], V[P:P + n], zp.extend_jobs([P], [n], page_table), rec1, rec2, gk, gv, mu)
    for t in range(T1 + T2, T):
        kv = torch.tensor([t + 1], device=dev, dtype=torch.int32)
        zp.append_kv(K[t:t + 1], V[t:t + 1], zp.decode_jobs(kv, page_table), rec1, rec2, gk, gv, mu)

    one1 = torch.zeros_like(rec1)
    one2 = torch.zeros_like(rec2)
    kb = torch.zeros(n_pages * PAGE, H, D, device=dev, dtype=torch.bfloat16)
    vb = torch.zeros_like(kb)
    kb[:T], vb[:T] = K, V
    zp.pack_pages(kb.view(n_pages, PAGE, H, D), vb.view(n_pages, PAGE, H, D), pages, one1, one2, gk, gv, mu)

    out = zp.prefill_paged(q, [0, T], [0], [pages], rec1, rec2, gk, gv)
    ref = zp.prefill_paged(q, [0, T], [0], [pages], one1, one2, gk, gv)
    assert torch.isfinite(out.float()).all()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.01, rel

    kv = torch.tensor([T], device=dev, dtype=torch.int32)
    od = zp.decode_paged(q[-1:], kv, page_table, T, rec1, rec2, gk, gv)
    rd = zp.decode_paged(q[-1:], kv, page_table, T, one1, one2, gk, gv)
    assert torch.isfinite(od.float()).all()
    assert ((od.float() - rd.float()).norm() / rd.float().norm()).item() < 0.01
    assert math.isfinite(float(od.float().abs().max()))
