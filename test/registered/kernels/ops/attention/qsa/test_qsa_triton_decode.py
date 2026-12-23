"""QSA decode-side sparse attention through the Triton packed decode fallback.

Covers routing for non-Blackwell CUDA GPUs (including ``--attention-backend triton``
and pre-Hopper devices without ``flash_attn``), numerical parity for BF16/FP8 KV
caches, and CUDA graph capture/replay.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    _has_flash_attn_varlen,
    _should_use_triton_packed_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

TOPK = 2051  # 512 blocks x compress ratio 4, plus the 3-token uncompressed tail
Q_HEADS, KV_HEADS, HEAD_DIM = 24, 2, 256
POOL_SLOTS = 1 << 15
MAX_CONTEXT = 8192


@pytest.fixture(autouse=True)
def _clear_caches():
    _has_flash_attn_varlen.cache_clear()
    qsa_backend_module._resolve_trtllm_sparse_decode.cache_clear()
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
    yield
    _has_flash_attn_varlen.cache_clear()
    qsa_backend_module._resolve_trtllm_sparse_decode.cache_clear()
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()


def test_triton_packed_decode_routing(monkeypatch):
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(qsa_backend_module, "is_hip", lambda: False)
    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: False)

    # Explicit `--attention-backend triton` selects Triton even when FA2 exists.
    monkeypatch.setitem(sys.modules, "flash_attn", ModuleType("flash_attn"))
    sys.modules["flash_attn"].flash_attn_varlen_func = lambda *a, **kw: None
    _has_flash_attn_varlen.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    assert _should_use_triton_packed_decode("triton", cuda_dev) is True
    assert _should_use_triton_packed_decode("fa3", cuda_dev) is False

    # Without FA2, pre-Hopper CUDA (< 9.0) falls back to Triton instead of FA4 CuTe.
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    _has_flash_attn_varlen.cache_clear()
    assert _should_use_triton_packed_decode(None, cuda_dev) is True
    assert _should_use_triton_packed_decode("flashinfer", cuda_dev) is True

    # Hopper+ without FA2 still uses the CuTe fallback unless triton is requested.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    assert _should_use_triton_packed_decode(None, cuda_dev) is False
    assert _should_use_triton_packed_decode("triton", cuda_dev) is True

    # SM121 stays on its specialized kernel even if triton is requested.
    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: True)
    assert _should_use_triton_packed_decode("triton", cuda_dev) is False


def _make_backend(k_pool, v_pool, req_to_token, graph_rows=0, decode_backend="triton"):
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    layer_kv = SimpleNamespace(key=lambda: k_pool, value=lambda: v_pool)
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda layer_id: layer_kv)
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.qsa_profile = None
    backend.forward_metadata = None
    backend._cuda_graph_max_tokens = graph_rows
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    backend._fa3_page_tables = {}
    backend._requested_decode_backend = decode_backend
    return backend


def _metadata(seq_lens, row_req, is_cuda_graph=False):
    rows = seq_lens.numel()
    device = seq_lens.device
    return SimpleNamespace(
        sequence_lengths=seq_lens,
        row_req_pool_indices=row_req,
        is_cuda_graph=is_cuda_graph,
        topk_valid_counts=torch.zeros(rows, dtype=torch.int32, device=device),
        fa2_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32, device=device),
        fa2_cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device=device),
    )


def _layer():
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
    )


def _pool(seed, dtype=torch.bfloat16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape = (POOL_SLOTS, KV_HEADS, HEAD_DIM)
    k = torch.randn(shape, generator=gen, device="cuda").to(dtype)
    v = torch.randn(shape, generator=gen, device="cuda").to(dtype)
    return k, v


def _req_to_token(num_reqs, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randperm(POOL_SLOTS, generator=gen, device="cuda")[
            : num_reqs * MAX_CONTEXT // 4
        ]
        .repeat(4)
        .reshape(num_reqs, MAX_CONTEXT)
        .to(torch.int32)
    )


def _decode_rows(contexts, seed):
    gen = torch.Generator().manual_seed(seed)
    indices, seq_lens, row_req = [], [], []
    for req, context in enumerate(contexts):
        row = torch.full((TOPK,), -1, dtype=torch.int32)
        if context > 0:
            n = min(context, TOPK)
            row[:n] = torch.randperm(context, generator=gen)[:n].sort().values
        indices.append(row)
        seq_lens.append(max(context, 1))
        row_req.append(req + 1)
    return (
        torch.stack(indices).cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req, dtype=torch.int32, device="cuda"),
    )


def _reference(q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, scale):
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = Q_HEADS // KV_HEADS
    for row in range(indices.shape[0]):
        pos = indices[row].long()
        pos = pos[(pos >= 0) & (pos < seq_lens[row])]
        if pos.numel() == 0:
            continue
        slots = req_to_token[row_req[row].long(), pos].long()
        k = k_pool[slots].float().repeat_interleave(group, dim=1)
        v = v_pool[slots].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), k) * scale
        out[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), v)
    return out


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_triton_packed_decode_matches_reference(monkeypatch, kv_dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if kv_dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 KV cache requires SM89+")

    monkeypatch.setattr(
        qsa_backend_module, "_resolve_trtllm_sparse_decode", lambda: None
    )
    monkeypatch.setattr(qsa_backend_module, "_resolve_fa3_sparse_decode", lambda: None)

    contexts = [0, 7, 900, TOPK, 5000]
    k_pool, v_pool = _pool(seed=1, dtype=kv_dtype)
    req_to_token = _req_to_token(len(contexts) + 1, seed=2)
    indices, seq_lens, row_req = _decode_rows(contexts, seed=3)
    q = (torch.randn(len(contexts), Q_HEADS, HEAD_DIM, device="cuda") * 4).bfloat16()

    backend = _make_backend(k_pool, v_pool, req_to_token)
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=False)
    out = backend._forward_paged_attention(
        q, _layer(), SimpleNamespace(req_pool_indices=None), indices
    ).view(q.shape)
    assert torch.isfinite(out).all()

    ref = _reference(
        q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=2e-2)


def test_triton_packed_decode_cuda_graph_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    monkeypatch.setattr(
        qsa_backend_module, "_resolve_trtllm_sparse_decode", lambda: None
    )
    monkeypatch.setattr(qsa_backend_module, "_resolve_fa3_sparse_decode", lambda: None)

    contexts = [17, 500, 1500, 3000]
    k_pool, v_pool = _pool(seed=9)
    req_to_token = _req_to_token(len(contexts) + 1, seed=10)
    indices, seq_lens, row_req = _decode_rows(contexts, seed=11)
    q = torch.randn(len(contexts), Q_HEADS, HEAD_DIM, device="cuda").bfloat16()

    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=8)
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=True)
    layer, batch = _layer(), SimpleNamespace(req_pool_indices=None)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend._forward_paged_attention(q, layer, batch, indices)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend._forward_paged_attention(q, layer, batch, indices)

    new_indices, new_seq_lens, new_row_req = _decode_rows([3, 2051, 600, 7000], seed=12)
    indices.copy_(new_indices)
    seq_lens.copy_(new_seq_lens)
    row_req.copy_(new_row_req.flip(0))
    req_to_token.copy_(_req_to_token(len(contexts) + 1, seed=13))
    q.copy_(torch.randn(len(contexts), Q_HEADS, HEAD_DIM, device="cuda").bfloat16())
    graph.replay()
    torch.cuda.synchronize()

    eager_backend = _make_backend(k_pool, v_pool, req_to_token)
    eager_backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=False)
    eager = eager_backend._forward_paged_attention(q, layer, batch, indices)
    torch.testing.assert_close(
        captured.view(q.shape), eager.view(q.shape), rtol=0, atol=0
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
