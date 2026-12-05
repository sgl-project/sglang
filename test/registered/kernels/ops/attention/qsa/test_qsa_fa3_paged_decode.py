"""QSA decode-side sparse attention through FA3 paged attention on SM90.

The FA3 path must attend exactly the valid entries of each top-k row (the same set
the packed varlen path attends when they are contiguous), survive CUDA graph replay
with new inputs, and be taken only on SM90 with a bf16 KV pool.
"""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa3_page_table_triton,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not is_sm90_supported(), reason="SM90-only path")

TOPK = 2051  # 512 blocks x compress ratio 4, plus the 3-token uncompressed tail
DRAFT_TOPK = TOPK + 4  # MTP draft decode: frozen selection + steps + 1 drafted slots
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
POOL_SLOTS = 1 << 16
MAX_CONTEXT = 40000


@pytest.fixture(autouse=True)
def _fresh_resolver():
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
    yield
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()


def _make_backend(k_pool, v_pool, req_to_token, graph_rows=0):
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
    return backend


def _metadata(seq_lens, row_req, is_cuda_graph=False):
    rows = seq_lens.numel()
    device = seq_lens.device
    return SimpleNamespace(
        sequence_lengths=seq_lens,
        row_req_pool_indices=row_req,
        is_cuda_graph=is_cuda_graph,
        fa2_valid_counts=torch.zeros(rows, dtype=torch.int32, device=device),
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
            : num_reqs * MAX_CONTEXT // 8
        ]
        .repeat(8)
        .reshape(num_reqs, MAX_CONTEXT)
        .to(torch.int32)
    )


def _selection(context, width, gen):
    """Valid-first row of a QSA selection: sorted positions below ``context``, -1 after."""
    row = torch.full((width,), -1, dtype=torch.int32)
    n = min(context, TOPK)
    row[:n] = torch.randperm(context, generator=gen)[:n].sort().values
    return row


def _decode_rows(contexts, rows_per_req, seed):
    """Decode (1 row per request) or verify (4 causal rows per request) layout."""
    gen = torch.Generator().manual_seed(seed)
    indices, seq_lens, row_req = [], [], []
    for req, context in enumerate(contexts):
        for r in range(rows_per_req):
            length = context - rows_per_req + 1 + r
            indices.append(_selection(length, TOPK, gen))
            seq_lens.append(length)
            row_req.append(req + 1)
    return (
        torch.stack(indices).cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req, dtype=torch.int32, device="cuda"),
    )


def _draft_decode_rows(contexts, seed):
    """MTP draft decode rows: the draft-extend selection of the capture position
    (valid first, then -1) followed by the drafted positions, -1 past the query."""
    gen = torch.Generator().manual_seed(seed)
    indices, seq_lens, row_req = [], [], []
    for req, context in enumerate(contexts):
        row = _selection(context, DRAFT_TOPK, gen)
        drafted = 2  # tokens drafted since the capture, including the query
        row[TOPK : TOPK + drafted] = torch.arange(context, context + drafted)
        indices.append(row)
        seq_lens.append(context + drafted)
        row_req.append(req + 1)
    return (
        torch.stack(indices).cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req, dtype=torch.int32, device="cuda"),
    )


def _reference(q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, scale):
    """fp32 attention of each row over its valid entries."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    group = Q_HEADS // KV_HEADS
    for row in range(indices.shape[0]):
        pos = indices[row].long()
        pos = pos[(pos >= 0) & (pos < seq_lens[row])]
        slots = req_to_token[row_req[row].long(), pos].long()
        k = k_pool[slots].float().repeat_interleave(group, dim=1)
        v = v_pool[slots].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), k) * scale
        out[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), v)
    return out


def _run(backend, q, indices, seq_lens, row_req, is_cuda_graph=False):
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph)
    batch = SimpleNamespace(req_pool_indices=None)
    out = backend._forward_paged_attention(q, _layer(), batch, indices)
    return out.view(q.shape)


def _check(out, ref):
    torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize(
    "layout,contexts",
    [
        ("decode", [7, 900, 2051, 2052, 5000, 33000]),
        ("verify", [9, 1100, 2054, 32768]),
        ("draft_decode", [40, 1500, 2049, 30000]),
    ],
)
def test_fa3_paged_matches_reference(layout, contexts):
    k_pool, v_pool = _pool(seed=1)
    req_to_token = _req_to_token(len(contexts) + 1, seed=2)
    if layout == "draft_decode":
        indices, seq_lens, row_req = _draft_decode_rows(contexts, seed=3)
    else:
        rows_per_req = 4 if layout == "verify" else 1
        indices, seq_lens, row_req = _decode_rows(contexts, rows_per_req, seed=3)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda")
    q = (q * 4).bfloat16()  # sharp softmax, so a dropped key shows
    backend = _make_backend(k_pool, v_pool, req_to_token)
    out = _run(backend, q, indices, seq_lens, row_req)
    ref = _reference(
        q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    _check(out, ref)


def test_fa3_paged_matches_packed_path_on_contiguous_rows():
    """Where the packed path is correct (valid entries first), both paths agree."""
    k_pool, v_pool = _pool(seed=4)
    contexts = [3, 700, 2051, 4097, 31000, 1200, 64, 2500]
    req_to_token = _req_to_token(len(contexts) + 1, seed=5)
    indices, seq_lens, row_req = _decode_rows(contexts, 4, seed=6)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    fa3 = _run(
        _make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req
    )
    with envs.SGLANG_ENABLE_QSA_FA3_PAGED_DECODE.override(False):
        qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
        packed = _run(
            _make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req
        )
    torch.testing.assert_close(fa3, packed, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("topk", [TOPK, DRAFT_TOPK])
def test_fa3_page_table_compacts_valid_entries(topk):
    gen = torch.Generator().manual_seed(7)
    rows, num_reqs = 37, 5
    req_to_token = _req_to_token(num_reqs, seed=8)
    seq_lens = torch.randint(1, 3000, (rows,), generator=gen, dtype=torch.int32)
    indices = torch.randint(-1, 3500, (rows, topk), generator=gen, dtype=torch.int32)
    indices[0] = -1  # a padding row with nothing to attend
    indices[1, :] = torch.arange(topk) % 3  # every entry valid
    row_req = torch.randint(0, num_reqs, (rows,), generator=gen, dtype=torch.int32)
    indices, seq_lens, row_req = indices.cuda(), seq_lens.cuda(), row_req.cuda()
    width = 2112
    page_table = torch.full((rows, width), -7, dtype=torch.int32, device="cuda")
    cache_seqlens = torch.full((rows,), -7, dtype=torch.int32, device="cuda")
    qwen_sparse_fa3_page_table_triton(
        req_to_token=req_to_token,
        req_indices=row_req,
        indices=indices,
        seq_lens=seq_lens,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
    )
    for row in range(rows):
        pos = indices[row].long()
        pos = pos[(pos >= 0) & (pos < seq_lens[row])]
        expected = torch.zeros(width, dtype=torch.int32, device="cuda")
        expected[: pos.numel()] = req_to_token[row_req[row].long(), pos]
        assert cache_seqlens[row].item() == pos.numel()
        torch.testing.assert_close(page_table[row], expected, rtol=0, atol=0)


def test_fa3_paged_graph_replay_matches_eager():
    """A captured call must read the indices, lengths and request table of each replay."""
    k_pool, v_pool = _pool(seed=9)
    req_to_token = _req_to_token(9, seed=10)
    indices, seq_lens, row_req = _decode_rows([1000] * 8, 4, seed=11)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    rows = indices.shape[0]
    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=64)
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

    new_indices, new_seq_lens, new_row_req = _decode_rows(
        [3, 2051, 600, 30000, 17, 1500, 2600, 900], 4, seed=12
    )
    indices.copy_(new_indices)
    seq_lens.copy_(new_seq_lens)
    row_req.copy_(new_row_req.flip(0))
    req_to_token.copy_(_req_to_token(9, seed=13))
    q.copy_(torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda").bfloat16())
    graph.replay()
    torch.cuda.synchronize()
    eager_backend = _make_backend(k_pool, v_pool, req_to_token)
    eager = _run(eager_backend, q, indices, seq_lens, row_req)
    torch.testing.assert_close(captured.view(q.shape), eager, rtol=0, atol=0)


def _spy_paths(monkeypatch):
    calls = {"fa3": 0, "packed": 0}

    def spy(name, key):
        original = getattr(qsa_backend_module, name)

        def wrapper(*args, **kwargs):
            calls[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(qsa_backend_module, name, wrapper)

    spy("qwen_sparse_fa3_page_table_triton", "fa3")
    spy("qwen_sparse_kv_extraction_compact_triton", "packed")
    return calls


@pytest.mark.parametrize(
    "case,expected",
    [
        ("bf16", "fa3"),
        ("fp8_kv", "packed"),
        ("env_off", "packed"),
        ("not_sm90", "packed"),
    ],
)
def test_fa3_paged_gate(monkeypatch, case, expected):
    calls = _spy_paths(monkeypatch)
    kv_dtype = torch.float8_e4m3fn if case == "fp8_kv" else torch.bfloat16
    if case == "not_sm90":
        monkeypatch.setattr(qsa_backend_module, "is_sm90_supported", lambda: False)
    k_pool, v_pool = _pool(seed=14, dtype=kv_dtype)
    req_to_token = _req_to_token(3, seed=15)
    indices, seq_lens, row_req = _decode_rows([500, 3000], 1, seed=16)
    q = torch.randn(2, Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    # The bf16 case keeps the default, so turning the path off by default fails it.
    switch = (
        envs.SGLANG_ENABLE_QSA_FA3_PAGED_DECODE.override(False)
        if case == "env_off"
        else nullcontext()
    )
    with switch:
        _run(_make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req)
    assert calls[expected] == 1 and sum(calls.values()) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
