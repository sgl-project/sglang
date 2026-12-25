"""SM90 QSA split-K sparse decode over unscaled FP8 (int16-pair) and BF16 KV pools."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qsa import sparse_attn as qsa_sparse_attn_module
from sglang.srt.layers.attention.qsa.sparse_attn import (
    _can_use_fp8_pair_splitk,
    sparse_gqa_decode_splitk_triton,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mem_cache_utils import routed

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not is_sm90_supported(), reason="SM90-only path")

TOPK = 2051
DRAFT_TOPK = TOPK + 4
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
POOL_SLOTS = 1 << 16
MAX_CONTEXT = 40000


@pytest.fixture(autouse=True)
def _fresh_resolver():
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
    yield
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()


def _pool(
    seed: int, dtype: torch.dtype, kv_heads: int = KV_HEADS, head_dim: int = HEAD_DIM
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(POOL_SLOTS, kv_heads, head_dim, generator=gen, device="cuda") * 0.5
    v = torch.randn(POOL_SLOTS, kv_heads, head_dim, generator=gen, device="cuda") * 0.5
    return k.to(dtype), v.to(dtype)


def _req_to_token(num_reqs: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, POOL_SLOTS, (num_reqs, MAX_CONTEXT), generator=gen, dtype=torch.int32
    ).cuda()


def _decode_rows(contexts, rows_per_req: int, seed: int, topk: int = TOPK):
    gen = torch.Generator().manual_seed(seed)
    indices_list, seq_lens_list, row_req_list = [], [], []
    for req, ctx in enumerate(contexts):
        for r in range(rows_per_req):
            sl = max(1, ctx - (rows_per_req - 1 - r))
            row = torch.full((topk,), -1, dtype=torch.int32)
            n_valid = min(sl, topk)
            if n_valid > 0:
                if sl <= topk:
                    row[:n_valid] = torch.arange(n_valid, dtype=torch.int32)
                else:
                    row[:n_valid] = torch.randint(
                        0, sl, (n_valid,), generator=gen, dtype=torch.int32
                    )
            indices_list.append(row)
            seq_lens_list.append(sl)
            row_req_list.append(req)
    return (
        torch.stack(indices_list).cuda(),
        torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req_list, dtype=torch.int32, device="cuda"),
    )


def _reference(q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, scale):
    rows, num_q_heads, _ = q.shape
    num_kv_heads = k_pool.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q)
    for r in range(rows):
        sl = int(seq_lens[r].item())
        sel = indices[r]
        valid = (sel >= 0) & (sel < sl)
        pos = sel[valid].long()
        if pos.numel() == 0:
            continue
        slots = req_to_token[int(row_req[r].item()), pos].long()
        k = k_pool[slots].float().permute(1, 0, 2).repeat_interleave(group, dim=0)
        v = v_pool[slots].float().permute(1, 0, 2).repeat_interleave(group, dim=0)
        scores = torch.matmul(q[r].float().unsqueeze(1), k.transpose(-1, -2)) * scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.matmul(probs, v).squeeze(1).to(q.dtype)
    return out


def _make_backend(k_pool, v_pool, req_to_token, graph_rows: int = 0):
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.token_to_kv_pool = routed(
        SimpleNamespace(
            get_key_buffer=lambda _: k_pool, get_value_buffer=lambda _: v_pool
        )
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.qsa_profile = None
    backend.forward_metadata = None
    backend._cuda_graph_max_tokens = graph_rows
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    backend._fa3_page_tables = {}
    return backend


def _metadata(seq_lens, row_req, *, is_cuda_graph: bool = False):
    rows = seq_lens.shape[0]
    return SimpleNamespace(
        sequence_lengths=seq_lens,
        row_req_pool_indices=row_req,
        is_cuda_graph=is_cuda_graph,
        topk_valid_counts=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        fa2_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32, device="cuda"),
        fa2_cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
    )


def _run_backend(backend, q, indices, seq_lens, row_req):
    backend.forward_metadata = _metadata(seq_lens, row_req)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=q.shape[1],
        head_dim=q.shape[2],
        scaling=q.shape[2] ** -0.5,
    )
    batch = SimpleNamespace(req_pool_indices=None)
    return backend._forward_paged_attention(q, layer, batch, indices).view(q.shape)


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,q_heads,kv_heads,head_dim,topk",
    [
        (1, 16, 2, 256, TOPK),
        (7, 16, 2, 256, TOPK),
        (32, 16, 2, 256, DRAFT_TOPK),
        (140, 16, 2, 256, TOPK),  # exercises NUM_SPLITS == 1 direct-store path
        (4, 8, 1, 128, 512),
        (4, 32, 2, 256, 512),
    ],
)
def test_sm90_splitk_matches_reference(
    kv_dtype, rows, q_heads, kv_heads, head_dim, topk
):
    k_pool, v_pool = _pool(seed=1, dtype=kv_dtype, kv_heads=kv_heads, head_dim=head_dim)
    num_reqs = min(rows, 8)
    req_to_token = _req_to_token(num_reqs, seed=2)
    contexts = [17, 512, 2051, 4096, 12000, 30000, 3, 2600][:num_reqs]
    indices, seq_lens, row_req = _decode_rows(
        contexts, max(1, (rows + num_reqs - 1) // num_reqs), seed=3, topk=topk
    )
    indices, seq_lens, row_req = indices[:rows], seq_lens[:rows], row_req[:rows]
    gen = torch.Generator(device="cuda").manual_seed(4)
    q = (
        torch.randn(rows, q_heads, head_dim, generator=gen, device="cuda") * 4
    ).bfloat16()

    if kv_dtype == torch.float8_e4m3fn:
        assert _can_use_fp8_pair_splitk(q, k_pool, v_pool)

    got = sparse_gqa_decode_splitk_triton(
        q, k_pool, v_pool, req_to_token, row_req, indices, seq_lens, head_dim**-0.5
    )
    # Check a representative slice for large batches so reference stays fast
    check_rows = min(rows, 8)
    ref = _reference(
        q[:check_rows],
        k_pool,
        v_pool,
        req_to_token,
        indices[:check_rows],
        seq_lens[:check_rows],
        row_req[:check_rows],
        head_dim**-0.5,
    )
    torch.testing.assert_close(
        got[:check_rows].float(), ref.float(), rtol=2e-2, atol=2e-2
    )
    if rows > check_rows:
        ref_tail = _reference(
            q[-4:],
            k_pool,
            v_pool,
            req_to_token,
            indices[-4:],
            seq_lens[-4:],
            row_req[-4:],
            head_dim**-0.5,
        )
        torch.testing.assert_close(
            got[-4:].float(), ref_tail.float(), rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float16])
def test_sm90_splitk_edge_cases(kv_dtype, q_dtype):
    k_pool, v_pool = _pool(seed=10, dtype=kv_dtype)
    req_to_token = _req_to_token(4, seed=11)
    # Row 0: all -1 padding; Row 1: seq_len == 0; Row 2: non-contiguous -1 gaps; Row 3: out-of-range indices
    indices = torch.full((4, 256), -1, dtype=torch.int32, device="cuda")
    indices[2, ::3] = torch.arange(0, 256, 3, dtype=torch.int32, device="cuda")
    indices[3, :10] = torch.tensor(
        [0, 5, 50, 99, 100, 150, -1, 3, 2, 1], dtype=torch.int32, device="cuda"
    )
    seq_lens = torch.tensor([100, 0, 200, 100], dtype=torch.int32, device="cuda")
    row_req = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    q = torch.randn(4, Q_HEADS, HEAD_DIM, device="cuda", dtype=q_dtype)

    got = sparse_gqa_decode_splitk_triton(
        q, k_pool, v_pool, req_to_token, row_req, indices, seq_lens, HEAD_DIM**-0.5
    )
    ref = _reference(
        q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    assert not torch.isnan(got).any()
    torch.testing.assert_close(got[0], torch.zeros_like(got[0]), rtol=0, atol=0)
    torch.testing.assert_close(got[1], torch.zeros_like(got[1]), rtol=0, atol=0)
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)

    # Empty batch and empty topk
    empty_out = sparse_gqa_decode_splitk_triton(
        q[:0],
        k_pool,
        v_pool,
        req_to_token,
        row_req[:0],
        indices[:0],
        seq_lens[:0],
        HEAD_DIM**-0.5,
    )
    assert empty_out.shape == (0, Q_HEADS, HEAD_DIM)
    zero_topk_out = sparse_gqa_decode_splitk_triton(
        q,
        k_pool,
        v_pool,
        req_to_token,
        row_req,
        indices[:, :0],
        seq_lens,
        HEAD_DIM**-0.5,
    )
    torch.testing.assert_close(zero_topk_out, torch.zeros_like(q), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows", [32, 160]
)  # 32 uses split-K combine, 160 uses NUM_SPLITS==1
def test_sm90_fp8_splitk_cuda_graph_replay(rows):
    k_pool, v_pool = _pool(seed=20, dtype=torch.float8_e4m3fn)
    req_to_token = _req_to_token(8, seed=21)
    indices, seq_lens, row_req = _decode_rows([1000] * 8, rows // 8, seed=22)
    q = torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=rows)
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=True)
    layer = SimpleNamespace(
        layer_id=0, tp_q_head_num=Q_HEADS, head_dim=HEAD_DIM, scaling=HEAD_DIM**-0.5
    )
    batch = SimpleNamespace(req_pool_indices=None)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend._forward_paged_attention(q, layer, batch, indices)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend._forward_paged_attention(q, layer, batch, indices)

    new_indices, new_seq_lens, new_row_req = _decode_rows(
        [3, 2051, 600, 30000, 17, 1500, 2600, 900], rows // 8, seed=23
    )
    indices.copy_(new_indices)
    seq_lens.copy_(new_seq_lens)
    row_req.copy_(new_row_req.flip(0))
    req_to_token.copy_(_req_to_token(8, seed=24))
    q.copy_(torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()

    eager = _run_backend(
        _make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req
    )
    torch.testing.assert_close(captured.view(q.shape), eager, rtol=0, atol=0)


def test_sm90_fp8_splitk_batch_invariant(monkeypatch):
    monkeypatch.setattr(
        qsa_sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: True
    )
    k_pool, v_pool = _pool(seed=30, dtype=torch.float8_e4m3fn)
    req_to_token = _req_to_token(4, seed=31)
    indices, seq_lens, row_req = _decode_rows([500, 3000, 12000, 25000], 16, seed=32)
    q = torch.randn(64, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    out_1 = sparse_gqa_decode_splitk_triton(
        q[:1],
        k_pool,
        v_pool,
        req_to_token,
        row_req[:1],
        indices[:1],
        seq_lens[:1],
        HEAD_DIM**-0.5,
    )
    out_16 = sparse_gqa_decode_splitk_triton(
        q[:16],
        k_pool,
        v_pool,
        req_to_token,
        row_req[:16],
        indices[:16],
        seq_lens[:16],
        HEAD_DIM**-0.5,
    )
    out_64 = sparse_gqa_decode_splitk_triton(
        q, k_pool, v_pool, req_to_token, row_req, indices, seq_lens, HEAD_DIM**-0.5
    )
    torch.testing.assert_close(out_1[0], out_16[0], rtol=0, atol=0)
    torch.testing.assert_close(out_1[0], out_64[0], rtol=0, atol=0)


def test_sm90_backend_dispatch_fp8_and_bf16_without_fa3(monkeypatch):
    calls = {"fa3": 0, "splitk": 0, "packed": 0}

    def spy(name, key):
        original = getattr(qsa_backend_module, name)

        def wrapper(*args, **kwargs):
            calls[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(qsa_backend_module, name, wrapper)

    spy("qwen_sparse_fa3_page_table_triton", "fa3")
    spy("sparse_gqa_decode_splitk_triton", "splitk")
    spy("qwen_sparse_kv_extraction_compact_triton", "packed")

    req_to_token = _req_to_token(2, seed=40)
    indices, seq_lens, row_req = _decode_rows([500, 3000], 1, seed=41)
    q = torch.randn(2, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    # Unscaled FP8 KV on SM90 -> split-K Triton
    k_fp8, v_fp8 = _pool(seed=42, dtype=torch.float8_e4m3fn)
    out_fp8 = _run_backend(
        _make_backend(k_fp8, v_fp8, req_to_token), q, indices, seq_lens, row_req
    )
    assert calls == {"fa3": 0, "splitk": 1, "packed": 0}
    ref_fp8 = _reference(
        q, k_fp8, v_fp8, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    torch.testing.assert_close(out_fp8.float(), ref_fp8.float(), rtol=2e-2, atol=2e-2)

    # BF16 KV on SM90 when sgl_fa3 is unavailable (e.g. aarch64) -> split-K Triton
    monkeypatch.setattr(qsa_backend_module, "_resolve_fa3_sparse_decode", lambda: None)
    k_bf16, v_bf16 = _pool(seed=43, dtype=torch.bfloat16)
    out_bf16 = _run_backend(
        _make_backend(k_bf16, v_bf16, req_to_token), q, indices, seq_lens, row_req
    )
    assert calls == {"fa3": 0, "splitk": 2, "packed": 0}
    ref_bf16 = _reference(
        q, k_bf16, v_bf16, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    torch.testing.assert_close(out_bf16.float(), ref_bf16.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
