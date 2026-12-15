"""Check the SM120 adapters against independent, dequantized attention."""

import inspect

import pytest
import torch

from sglang.srt.utils import is_sm120
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not is_sm120(), reason="SM120 only")


@pytest.mark.parametrize("rows", [2, 128])
def test_qsa_slot_map(rows):
    from flashinfer.sparse import qsa_sparse_paged_attention

    from sglang.srt.layers.attention.qsa.sparse_attn import flashinfer_fp4_qsa

    if "seq_lens" not in inspect.signature(qsa_sparse_paged_attention).parameters:
        pytest.skip("FlashInfer with length-masked QSA required")
    torch.manual_seed(12)
    q = torch.randn(rows, 12, 256, device="cuda", dtype=torch.bfloat16)
    codes = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )

    def cache():
        x = torch.randint(256, (128, 1, 128), dtype=torch.uint8, device="cuda")
        sf = torch.rand((128, 1, 16), device="cuda").to(torch.float8_e4m3fn)
        values = codes[torch.stack((x % 16, x // 16), -1).long()].flatten(-2)
        return (
            x,
            sf.view(torch.uint8),
            values * sf.float().repeat_interleave(16, dim=-1),
        )

    k, ks, keys = cache()
    v, vs, values = cache()
    slots = torch.randperm(128, device="cuda", dtype=torch.int32).view(2, 64)
    req = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
    ids = torch.arange(64, device="cuda", dtype=torch.int32).repeat(rows, 1)
    ids[:, 5] = -1
    lengths = req * 47

    def run():
        return flashinfer_fp4_qsa(
            q, (k, v, (ks, vs)), slots, req, ids, lengths, rows > 2
        )

    actual = run()
    indices = slots[req[:, None], ids.long()]
    logits = q.float() @ keys[indices, 0].transpose(1, 2) / 16
    logits.masked_fill_(((ids < 0) | (ids >= lengths[:, None]))[:, None], -torch.inf)
    ref = torch.softmax(logits, -1).nan_to_num() @ values[indices, 0]
    torch.testing.assert_close(actual.float(), ref, atol=0.03, rtol=0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = run()
    lengths.fill_(32)
    graph.replay()
    torch.testing.assert_close(replay, run(), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [2, 128])
def test_v41_mixed_pages(rows):
    from sglang.kernels.ops.attention.flash_mla_sm120 import (
        flash_mla_with_kvcache_sm120,
    )
    from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
        dequantize_k_cache_v41,
        dequantize_k_cache_v41_fp4,
        quantize_k_cache_v41,
        quantize_k_cache_v41_fp4,
    )

    torch.manual_seed(3)

    def rand(*dims):
        return torch.randn(*dims, dtype=torch.bfloat16, device="cuda")

    q = rand(rows, 1, 8, 512)
    swa = quantize_k_cache_v41(rand(2, 256, 512))
    extra = quantize_k_cache_v41_fp4(rand(8, 128, 512))
    sink = torch.randn(8, device="cuda")
    ids = torch.randint(512, (rows, 128), device="cuda", dtype=torch.int32)
    ext = torch.randint(1024, (rows, 512), device="cuda", dtype=torch.int32)
    lengths = torch.full((rows,), 128, device="cuda", dtype=torch.int32)
    counts = torch.full_like(lengths, 503)
    counts[0] = 0
    lengths[0] = 0
    ext[:, 2] = -1

    def run():
        return flash_mla_with_kvcache_sm120(
            q=q,
            k_cache=swa.view(2, 256, 1, 528),
            head_dim_v=512,
            indices=ids[:, None],
            topk_length=lengths,
            attn_sink=sink,
            extra_k_cache=extra.view(8, 128, 1, 288),
            extra_indices_in_kvcache=ext[:, None],
            extra_topk_length=counts,
        )[0][:, 0]

    actual = run()
    kv = torch.cat(
        [
            dequantize_k_cache_v41(swa, 256).view(-1, 512)[ids],
            dequantize_k_cache_v41_fp4(extra, 128).view(-1, 512)[ext],
        ],
        dim=1,
    ).float()
    valid = torch.cat(
        [
            torch.arange(128, device="cuda") < lengths[:, None],
            (torch.arange(512, device="cuda") < counts[:, None]) & (ext >= 0),
        ],
        dim=1,
    )
    logits = q[:, 0].float() @ kv.transpose(1, 2) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    prob = torch.cat([logits, sink[None, :, None].expand(rows, -1, 1)], dim=2).softmax(
        -1
    )
    torch.testing.assert_close(
        actual.float(), prob[:, :, :-1] @ kv, atol=0.01, rtol=0.01
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = run()
    counts.fill_(10)
    graph.replay()
    torch.testing.assert_close(replay, run(), atol=0, rtol=0)
