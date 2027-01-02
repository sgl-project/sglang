import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4,
    store_compressed_kv_fp4_pair,
)
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    qwen_sparse_fp4_kv_gather_paged_triton,
    qwen_sparse_kv_extraction_compact_triton,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEADS, DIM = 2, 256


def _kv(tokens: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    x = torch.randn(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    x *= torch.logspace(-5, 3, DIM, device="cuda").to(torch.bfloat16)
    x[0, 0, :16] = 0
    x[-1, 1, 16:32] *= 1e-3
    return x


def _store(x: torch.Tensor, slots: int):
    loc = torch.randperm(slots, device="cuda")[: x.shape[0]]
    codes = torch.zeros(slots, HEADS, DIM // 2, device="cuda", dtype=torch.uint8)
    scales = torch.zeros(slots, HEADS, DIM // 16, device="cuda", dtype=torch.uint8)
    store_compressed_kv_fp4(x, loc, codes, scales)
    return loc, codes, scales


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("tokens", [2, 514])
def test_store_matches_v41_fp4_cache(tokens: int):
    x = _kv(tokens, tokens)
    loc, codes, scales = _store(x, 2 * tokens + 7)
    out = dequantize_compressed_kv_fp4(codes[loc], scales[loc])

    assert torch.equal(out, fake_quant_compressed_kv(x))
    pages = x.reshape(1, -1, tq.KV_DIM)
    ref = tq.dequantize_k_cache_v41_fp4(
        tq.quantize_k_cache_v41_fp4(pages), pages.shape[1]
    )
    assert torch.equal(out.reshape(-1), ref.reshape(-1))


def _random_fp4(shape, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (*shape, DIM // 2), generator=g, device="cuda")
    scales = torch.randint(0, 127, (*shape, DIM // 16), generator=g, device="cuda")
    return codes.to(torch.uint8), scales.to(torch.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(0, HEADS), (7, HEADS), (3, 5, HEADS)])
def test_dequant_cuda_matches_cpu(shape, dtype):
    codes, scales = _random_fp4(shape, 0)
    out = dequantize_compressed_kv_fp4(codes, scales.view(torch.float8_e4m3fn), dtype)
    ref = dequantize_compressed_kv_fp4(codes.cpu(), scales.cpu(), dtype)
    assert out.dtype == dtype and out.shape == (*shape, DIM)
    assert torch.equal(out.cpu(), ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dequant_captures_and_replays_in_cuda_graph():
    codes, scales = _random_fp4((33, HEADS), 1)
    dequantize_compressed_kv_fp4(codes, scales)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dequantize_compressed_kv_fp4(codes, scales)
    new_codes, new_scales = _random_fp4((33, HEADS), 2)
    codes.copy_(new_codes)
    scales.copy_(new_scales)
    graph.replay()
    torch.cuda.synchronize()
    ref = dequantize_compressed_kv_fp4(new_codes.cpu(), new_scales.cpu())
    assert torch.equal(out.cpu(), ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_store_pair_matches_single_stores():
    k, v = _kv(37, 7), _kv(37, 8)
    loc = torch.randperm(80, device="cuda")[:37]
    bufs = [
        torch.zeros(80, HEADS, d, device="cuda", dtype=torch.uint8)
        for d in (DIM // 2, DIM // 16, DIM // 2, DIM // 16) * 2
    ]
    store_compressed_kv_fp4(k, loc, bufs[0], bufs[1])
    store_compressed_kv_fp4(v, loc, bufs[2], bufs[3])
    store_compressed_kv_fp4_pair(k, v, loc, *bufs[4:])
    for a, b in zip(bufs[:4], bufs[4:]):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_store_pair_matches_mx_block16_quantizer():
    k, v = _kv(37, 7), _kv(74, 8)[::2]
    # Scale one isolates midpoint ties and the sign of values rounding to zero.
    k[1, 0, :10] = k.new_tensor([6, 0.25, -0.125, -0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    loc = torch.randperm(79, device="cuda")[:37]
    loc[0] = -1
    bufs = [
        torch.zeros(80, HEADS, d, device="cuda", dtype=torch.uint8)
        for d in (DIM // 2, DIM // 16) * 2
    ]
    store_compressed_kv_fp4_pair(k, v, loc, *bufs, mx_block16=True)
    for x, codes, scales in ((k, *bufs[:2]), (v, *bufs[2:])):
        packed, sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(x.float())
        assert torch.equal(codes[loc], packed)
        assert torch.equal(scales[loc].flatten(1), sf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("zero_fill_cols", [0, 128])
def test_qsa_gather_dequantizes_fp4(zero_fill_cols: int):
    batch, topk, slots, ctx = 3, 100, 1024, 300
    k, v = _kv(slots, 1), _kv(slots, 2)
    loc = torch.arange(slots, device="cuda")
    codes_k = torch.zeros(slots, HEADS, DIM // 2, device="cuda", dtype=torch.uint8)
    codes_v, sf_k, sf_v = (
        torch.zeros_like(codes_k),
        torch.zeros(slots, HEADS, DIM // 16, device="cuda", dtype=torch.uint8),
        torch.zeros(slots, HEADS, DIM // 16, device="cuda", dtype=torch.uint8),
    )
    store_compressed_kv_fp4(k, loc, codes_k, sf_k)
    store_compressed_kv_fp4(v, loc, codes_v, sf_v)
    k_ref, v_ref = fake_quant_compressed_kv(k), fake_quant_compressed_kv(v)

    req_to_token = torch.randperm(slots, device="cuda")[: batch * ctx]
    req_to_token = req_to_token.view(batch, ctx).to(torch.int32)
    req_indices = torch.arange(batch, device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([ctx, 57, 211], device="cuda", dtype=torch.int32)
    indices = torch.full((batch, topk), -1, device="cuda", dtype=torch.int32)
    counts = []
    for b in range(batch):
        n = min(int(seq_lens[b]), topk)
        indices[b, :n] = torch.randperm(int(seq_lens[b]), device="cuda")[:n].int()
        counts.append(n)
    if zero_fill_cols:
        cu_k = (
            torch.arange(batch + 1, device="cuda", dtype=torch.int32) * zero_fill_cols
        )
        rows = batch * zero_fill_cols
    else:
        cu_k = torch.tensor([0] + counts, device="cuda").cumsum(0).int()
        rows = sum(counts)

    def gather(kk, vv, **scales):
        out_k = torch.full((rows, HEADS, DIM), 7.0, device="cuda", dtype=torch.bfloat16)
        out_v = out_k.clone()
        qwen_sparse_kv_extraction_compact_triton(
            kk,
            vv,
            req_to_token,
            req_indices,
            indices,
            seq_lens,
            cu_k,
            out_k,
            out_v,
            batch,
            topk,
            zero_fill_cols=zero_fill_cols,
            **scales,
        )
        return out_k, out_v

    ref = gather(k_ref, v_ref)
    got = gather(codes_k, codes_v, k_scales=sf_k, v_scales=sf_v)
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_prefill_pack_dequantizes_fp4():
    slots, lens = 512, [33, 200]
    k, v = _kv(slots, 3), _kv(slots, 4)
    loc = torch.arange(slots, device="cuda")
    codes_k, codes_v = (
        torch.zeros(slots, HEADS, DIM // 2, device="cuda", dtype=torch.uint8)
        for _ in range(2)
    )
    sf_k, sf_v = (
        torch.zeros(slots, HEADS, DIM // 16, device="cuda", dtype=torch.uint8)
        for _ in range(2)
    )
    store_compressed_kv_fp4(k, loc, codes_k, sf_k)
    store_compressed_kv_fp4(v, loc, codes_v, sf_v)
    req_to_token = torch.randperm(slots, device="cuda")[:400].view(2, 200).int()
    common = dict(
        req_to_token=req_to_token,
        req_indices=torch.arange(2, device="cuda", dtype=torch.int32),
        cu_k=torch.tensor([0, lens[0], sum(lens)], device="cuda", dtype=torch.int32),
        total_k=sum(lens),
        max_k=max(lens),
        output_dtype=torch.bfloat16,
    )
    ref = pack_qsa_prefill_kv(
        k=fake_quant_compressed_kv(k), v=fake_quant_compressed_kv(v), **common
    )
    got = pack_qsa_prefill_kv(
        k=codes_k, v=codes_v, k_scales=sf_k, v_scales=sf_v, **common
    )
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


def _paged_fp4_case(kv=_kv, batch=3, topk=100, ctx=300, page=64):
    slots = 1024
    k, v = kv(slots, 5), kv(slots, 6)
    loc = torch.arange(slots, device="cuda")
    codes = [
        torch.zeros(slots, HEADS, DIM // 2, device="cuda", dtype=torch.uint8)
        for _ in range(2)
    ]
    scales = [
        torch.zeros(slots, HEADS, DIM // 16, device="cuda", dtype=torch.uint8)
        for _ in range(2)
    ]
    store_compressed_kv_fp4(k, loc, codes[0], scales[0])
    store_compressed_kv_fp4(v, loc, codes[1], scales[1])
    req_to_token = torch.randperm(slots, device="cuda")[: batch * ctx]
    req_to_token = req_to_token.view(batch, ctx).to(torch.int32)
    seq_lens = torch.tensor([ctx, 57, 1], device="cuda", dtype=torch.int32)[:batch]
    indices = torch.full((batch, topk), -1, device="cuda", dtype=torch.int32)
    for b in range(batch):
        n = min(int(seq_lens[b]), topk)
        indices[b, :n] = torch.randperm(int(seq_lens[b]), device="cuda")[:n].int()
    stride = (topk + page - 1) // page * page
    rows = batch * stride
    out = [
        torch.full((rows, HEADS, d), 0x77, device="cuda", dtype=torch.uint8)
        for d in (DIM // 2, DIM // 2, DIM // 16, DIM // 16)
    ]
    q = torch.randn(batch, 4 * HEADS, DIM + 64, device="cuda", dtype=torch.bfloat16)
    q = q[..., :DIM] * 200
    out_q = torch.empty(q.shape, device="cuda", dtype=torch.float8_e4m3fn)
    counts = torch.full((batch,), -7, device="cuda", dtype=torch.int32)
    qwen_sparse_fp4_kv_gather_paged_triton(
        *codes,
        *scales,
        req_to_token,
        torch.arange(batch, device="cuda", dtype=torch.int32),
        indices,
        seq_lens,
        *out,
        q,
        out_q,
        counts,
        batch,
        topk,
        stride,
        page,
    )
    assert torch.equal(
        out_q.view(torch.uint8),
        q.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8),
    )
    assert torch.equal(counts, (indices >= 0).sum(1).int())
    selected = torch.zeros(rows, dtype=torch.long, device="cuda")
    valid = torch.zeros(rows, dtype=torch.bool, device="cuda")
    for b in range(batch):
        n = int((indices[b] >= 0).sum())
        selected[b * stride : b * stride + n] = req_to_token[b, indices[b, :n]].long()
        valid[b * stride : b * stride + n] = True
    return (
        codes,
        scales,
        out,
        selected,
        valid,
        seq_lens,
        indices,
        stride,
        page,
        q,
        out_q,
        counts,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_fp4_gather_writes_genmha_paged_layout():
    codes, scales, out, selected, valid, *_, page, _, _, _ = _paged_fp4_case()
    pages = out[0].shape[0] // page

    def hnd(x):
        x = torch.where(valid[:, None, None], x[selected], 0)
        return x.view(pages, page, HEADS, -1).transpose(1, 2).reshape(-1)

    v_scales = hnd(scales[1]).view(pages, HEADS, page // 4, 4, DIM // 16)
    expected = (
        hnd(codes[0]),
        hnd(codes[1]),
        hnd(scales[0]),
        v_scales.transpose(-1, -2).reshape(-1),
    )
    for got, ref in zip(out, expected):
        assert torch.equal(got.view(-1), ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="TRT-LLM GenMHA FP4 KV decode needs SM100/SM103",
)
def test_qsa_fp4_native_decode_matches_dequantized_decode():
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    def unit_kv(tokens, seed):
        torch.manual_seed(seed)
        return torch.randn(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)

    codes, scales, out, selected, valid, seq_lens, indices, stride, page, *_, counts = (
        _paged_fp4_case(unit_kv)
    )
    batch = seq_lens.numel()
    torch.manual_seed(0)
    q = torch.randn(batch, 4 * HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    tables = torch.arange(batch * stride // page, device="cuda", dtype=torch.int32)
    tables = tables.view(batch, -1)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")

    def paged(x):
        return x.view(-1, HEADS, page, x.shape[-1])

    fp8 = torch.float8_e4m3fn
    got = trtllm_batch_decode_with_kv_cache(
        q.to(fp8),
        (paged(out[0]), paged(out[1])),
        workspace,
        tables,
        counts,
        stride,
        bmm1_scale=DIM**-0.5,
        bmm2_scale=1.0,
        out_dtype=fp8,
        kv_cache_sf=(paged(out[2]).view(fp8), paged(out[3]).view(fp8)),
    ).to(torch.bfloat16)

    def dequant(c, s):
        x = dequantize_compressed_kv_fp4(c[selected], s[selected])
        x = torch.where(valid[:, None, None], x, 0)
        return x.view(-1, page, HEADS, DIM).transpose(1, 2)

    ref = trtllm_batch_decode_with_kv_cache(
        q,
        (dequant(codes[0], scales[0]), dequant(codes[1], scales[1])),
        workspace,
        tables,
        counts,
        stride,
        bmm1_scale=DIM**-0.5,
        bmm2_scale=1.0,
    )
    for b in range(batch):
        err = (got[b].float() - ref[b].float()).norm() / ref[b].float().norm()
        assert err < 0.06, (b, err.item())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
