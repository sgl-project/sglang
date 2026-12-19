"""SM90 NVFP4 page writer and gather (sglang.kernels.ops.kvcache.sm90_nvfp4_pages).

- the reference quantizer is bit-exact with SGLang's NVFP4 KV reference (quant_ref_utils.nvfp4_kv_quantize);
- the CUDA writer produces exactly the bytes of the reference packer: ragged shuffled slots, strided K / V views of a
  fused projection, int32 and int64 slots, skipped negative slots, prefill writes (whole V words) and one-token decode
  appends onto partly written pages (atomic V words);
- the gather returns exactly the reference dequantization.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache import sm90_nvfp4_pages as layout
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.quant_ref_utils import nvfp4_kv_quantize

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"
)

PAGE = layout.PAGE_SIZE
D = layout.HEAD_DIM


def _values(n, h, dev, seed):
    """bf16 rows mixing normal values, exact e2m1 midpoints, tiny, huge, zero and signed-zero groups."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n, h, D, generator=g)
    x[:, :, 16:32] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 2) * (
        1 - 2 * (torch.arange(16) % 2)
    )
    x[:, :, 32:48] = 0.0
    x[:, :, 48:64] = -0.0
    x[:, :, 64:80] = 1e-5 * torch.randn(n, h, 16, generator=g)
    x[:, :, 80:96] = 3e4 * torch.randn(n, h, 16, generator=g)
    return x.to(torch.bfloat16).to(dev)


def _slots(lens, extra_pages=3, seed=0, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    npg = [(L + PAGE - 1) // PAGE for L in lens]
    num_pages = sum(npg) + extra_pages
    perm = torch.randperm(num_pages, generator=g)
    out, k = [], 0
    for n, L in zip(npg, lens):
        ids = perm[k : k + n]
        k += n
        pos = torch.arange(L)
        out.append(ids[pos // PAGE] * PAGE + pos % PAGE)
    return num_pages, torch.cat(out).to(device)


def _reference_pages(num_pages, h, slots, key, value, k_scale, v_scale, base=None):
    """Reference bytes: start from ``base`` (or a 0xFF pool), place the quantized tokens, repack."""
    dev = key.device
    if base is None:
        base = torch.full(
            (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
        )
    kc, ks, vc, vs = (t.clone() for t in layout.unpack_pages(base))
    keep = slots >= 0
    s = slots[keep].long()
    p, o = s // PAGE, s % PAGE
    kc[p, :, o], ks[p, :, o] = layout.quantize(key[keep], k_scale)
    vc[p, :, o], vs[p, :, o] = layout.quantize(value[keep], v_scale)
    return layout.pack_pages(kc, ks, vc, vs)


@requires_cuda
@pytest.mark.parametrize("global_scale", [1.0, 0.0037])
def test_quantize_matches_sglang_reference(global_scale):
    x = _values(64, 2, "cuda", 1).reshape(-1, D)
    codes, sf = layout.quantize(x, global_scale)
    payload, ref_sf = nvfp4_kv_quantize(x, torch.tensor([global_scale], device="cuda"))
    ref_codes = torch.stack([payload & 15, payload >> 4], -1).reshape(codes.shape)
    assert torch.equal(sf, ref_sf)
    assert torch.equal(codes, ref_codes)


@requires_cuda
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("lens", [[1], [64], [100, 3, 257], [16, 17, 1000]])
def test_store_matches_reference_packer(idx_dtype, lens):
    dev, h = "cuda", 4
    num_pages, slots = _slots(lens, device=dev)
    n = slots.numel()
    # K and V as strided views of a fused [tokens, 3 h, 128] projection
    qkv = torch.cat(
        [_values(n, h, dev, 2), _values(n, h, dev, 3), _values(n, h, dev, 4)], 1
    )
    key, value = qkv[:, h : 2 * h], qkv[:, 2 * h :]
    ks, vs = 0.0021, 1.0
    slots = slots.to(idx_dtype)
    slots[n // 3] = -1  # a padding token is skipped
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    layout.store_pages(key, value, slots, pages, ks, vs)
    ref = _reference_pages(num_pages, h, slots.long(), key, value, ks, vs)
    assert torch.equal(pages, ref)


@requires_cuda
def test_store_k_and_v_with_different_strides():
    """A rotated K is a contiguous copy while V stays a view of the fused projection."""
    dev, h = "cuda", 2
    num_pages, slots = _slots([70, 9], device=dev)
    n = slots.numel()
    qkv = torch.cat(
        [_values(n, h, dev, 9), _values(n, h, dev, 10), _values(n, h, dev, 11)], 1
    )
    key, value = qkv[:, h : 2 * h].contiguous(), qkv[:, 2 * h :]
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    layout.store_pages(key, value, slots, pages, 0.004, 0.03)
    assert torch.equal(
        pages, _reference_pages(num_pages, h, slots.long(), key, value, 0.004, 0.03)
    )


@requires_cuda
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_store_subtracts_k_mean(idx_dtype):
    """With a static K mean the writer stores e2m1(K - mean) in fp32 (V unchanged): a large per-channel bias, as in
    the first layer of Qwen2-family models, plus the edge-value rows of _values."""
    dev, h = "cuda", 4
    num_pages, slots = _slots([100, 3, 257], device=dev)
    n = slots.numel()
    qkv = torch.cat(
        [_values(n, h, dev, 12), _values(n, h, dev, 13), _values(n, h, dev, 14)], 1
    )
    key, value = qkv[:, h : 2 * h], qkv[:, 2 * h :]
    g = torch.Generator(device="cpu").manual_seed(15)
    mean = torch.randn(h, D, generator=g)
    mean[:, ::17] *= 300.0
    mean = mean.to(dev)
    key = key + mean.to(torch.bfloat16)  # K carries the bias
    slots = slots.to(idx_dtype)
    slots[7] = -1
    ks, vs = 0.003, 0.02
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    layout.store_pages(key, value, slots, pages, ks, vs, k_mean=mean)
    ref = _reference_pages(
        num_pages, h, slots.long(), key.float() - mean, value, ks, vs
    )
    assert torch.equal(pages, ref)
    with pytest.raises(Exception):  # mean per KV head and channel
        layout.store_pages(key, value, slots, pages, ks, vs, k_mean=mean[:1])
    with pytest.raises(Exception):  # fp32 mean
        layout.store_pages(key, value, slots, pages, ks, vs, k_mean=mean.half())


@requires_cuda
def test_decode_appends_one_token_at_a_time():
    """Each decode step writes one token per request into partly filled pages (V words shared with earlier tokens)."""
    dev, h, ks, vs = "cuda", 2, 0.01, 0.02
    num_pages, slots = _slots([37, 130], device=dev)
    key, value = _values(slots.numel(), h, dev, 5), _values(slots.numel(), h, dev, 6)
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    prefill = [0, 37]  # first 20 tokens of each request in one prefill call
    first = torch.cat([slots[a : a + 20] for a in prefill])
    layout.store_pages(
        torch.cat([key[a : a + 20] for a in prefill]),
        torch.cat([value[a : a + 20] for a in prefill]),
        first,
        pages,
        ks,
        vs,
    )
    for step in range(20, 37):  # then one token per request per call
        idx = torch.tensor([step, 37 + step], device=dev)
        layout.store_pages(key[idx], value[idx], slots[idx], pages, ks, vs)
    written = torch.cat([slots[:37], slots[37 : 37 + 37]])
    wk = torch.cat([key[:37], key[37:74]])
    wv = torch.cat([value[:37], value[37:74]])
    assert torch.equal(
        pages, _reference_pages(num_pages, h, written.long(), wk, wv, ks, vs)
    )


@requires_cuda
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_gather_matches_reference_dequant(idx_dtype):
    dev, h, ks, vs = "cuda", 3, 0.005, 0.7
    num_pages, slots = _slots([200, 64, 5], device=dev)
    key, value = _values(slots.numel(), h, dev, 7), _values(slots.numel(), h, dev, 8)
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    layout.store_pages(key, value, slots, pages, ks, vs)
    pick = slots[
        torch.randperm(slots.numel(), generator=torch.Generator().manual_seed(0))[
            :150
        ].to(dev)
    ]
    k, v = layout.gather_pages(pages, pick.to(idx_dtype), ks, vs)
    kc, ksf, vc, vsf = layout.unpack_pages(pages)
    p, o = pick.long() // PAGE, pick.long() % PAGE
    assert torch.equal(
        k, layout.dequantize(kc[p, :, o], ksf[p, :, o], ks).to(torch.bfloat16)
    )
    assert torch.equal(
        v, layout.dequantize(vc[p, :, o], vsf[p, :, o], vs).to(torch.bfloat16)
    )


@requires_cuda
def test_gather_into_given_rows():
    """out_rows scatters each slot's row into a caller-owned buffer and leaves the other rows alone."""
    dev, h, ks, vs = "cuda", 2, 0.01, 0.05
    num_pages, slots = _slots([90, 30], device=dev)
    key, value = _values(slots.numel(), h, dev, 12), _values(slots.numel(), h, dev, 13)
    pages = torch.full(
        (num_pages, h, layout.PAGE_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    layout.store_pages(key, value, slots, pages, ks, vs)
    want_k, want_v = layout.gather_pages(pages, slots, ks, vs)
    rows = torch.randperm(200, generator=torch.Generator().manual_seed(1))[
        : slots.numel()
    ].to(dev)
    kc = torch.full((200, h, D), 7.0, dtype=torch.bfloat16, device=dev)
    vc = torch.full_like(kc, 7.0)
    layout.gather_pages(pages, slots, ks, vs, out=(kc, vc), out_rows=rows)
    assert torch.equal(kc[rows], want_k) and torch.equal(vc[rows], want_v)
    untouched = torch.ones(200, dtype=torch.bool, device=dev)
    untouched[rows] = False
    assert kc[untouched].eq(7.0).all() and vc[untouched].eq(7.0).all()


@requires_cuda
def test_store_rejects_bad_inputs():
    dev, h = "cuda", 2
    pages = torch.zeros(2, h, layout.PAGE_BYTES, dtype=torch.uint8, device=dev)
    k = torch.randn(3, h, D, device=dev, dtype=torch.bfloat16)
    slots = torch.arange(3, device=dev)
    with pytest.raises(Exception):  # fp16 K
        layout.store_pages(k.half(), k.half(), slots, pages)
    with pytest.raises(Exception):  # page width
        layout.store_pages(k, k, slots, pages[..., :8704].contiguous())
    with pytest.raises(Exception):  # global scale
        layout.store_pages(k, k, slots, pages, 0.0, 1.0)
    with pytest.raises(ValueError):  # slot dtype
        layout.store_pages(k, k, slots.float(), pages)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
