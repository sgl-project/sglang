"""ROCm coverage for the QSA packed-varlen decode fallback, the FlyDSL sparse
prefill and indexer scoring.

On HIP there is neither flash_attn (FA2) nor the FA4 CuTe kernels, so
``_resolve_flash_attn_varlen_func`` resolves to aiter's FA2-compatible varlen
kernel. With SGLANG_ROCM_QSA_FLYDSL_PREFILL on gfx950, QSA extend attention runs
on aiter's FlyDSL sparse prefill (ROCm/aiter#7556). Tests with fake modules are
device-independent; the others run the real kernels and only execute on ROCm.
The last one checks the grouped verify scoring of the indexer on gfx950.
"""

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.mem_cache_utils import routed

# backend-specific: gfx950 grouped scoring needs an MI35x runner.
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _fake_aiter(varlen_func):
    module = ModuleType("aiter")
    module.flash_attn_varlen_func = varlen_func
    return module


@pytest.mark.parametrize("returns_tuple", [False, True], ids=["tensor", "tuple"])
def test_qsa_hip_resolves_aiter_varlen_kernel(monkeypatch, returns_tuple):
    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    sentinel = object()
    calls = []

    def aiter_varlen(*args, **kwargs):
        calls.append(kwargs)
        return (sentinel, None) if returns_tuple else sentinel

    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: False)
    monkeypatch.setattr("sglang.srt.utils.is_hip", lambda: True)
    monkeypatch.setitem(sys.modules, "aiter", _fake_aiter(aiter_varlen))

    try:
        func = resolver()
        assert func(q=1, causal=True) is sentinel
        assert calls == [{"q": 1, "causal": True}]
    finally:
        resolver.cache_clear()


def test_qsa_hip_without_aiter_falls_through_to_flash_attn(monkeypatch):
    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    fa2_func = object()
    flash_attn = ModuleType("flash_attn")
    flash_attn.flash_attn_varlen_func = fa2_func

    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: False)
    monkeypatch.setattr("sglang.srt.utils.is_hip", lambda: True)
    monkeypatch.setitem(sys.modules, "aiter", None)  # makes `import aiter` fail
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)

    try:
        assert resolver() is fa2_func
    finally:
        resolver.cache_clear()


def test_qsa_hip_aiter_varlen_matches_torch_reference():
    if not (is_hip() and torch.cuda.is_available()):
        pytest.skip("ROCm-only kernel")
    pytest.importorskip("aiter")

    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    torch.manual_seed(2028)
    device = torch.device("cuda")
    # Qwen3.8-Flash-Next full-attention shape: 24 query heads, 2 KV heads, d=256.
    batch, topk = 3, 2048
    num_q_heads, num_kv_heads, head_dim = 24, 2, 256
    valid_counts = torch.tensor([5, topk, 700], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    cu_seqlens_k[1:] = torch.cumsum(valid_counts, 0)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    q = torch.randn(batch, num_q_heads, head_dim, device=device, dtype=torch.bfloat16)
    packed_k = torch.randn(
        int(valid_counts.sum()),
        num_kv_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    packed_v = torch.randn_like(packed_k)
    scale = head_dim**-0.5

    try:
        # Mirrors the decode call in QwenSparseAttnBackend._forward_paged_attention.
        out = resolver()(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=scale,
            causal=True,
        )
    finally:
        resolver.cache_clear()

    assert out.shape == (batch, num_q_heads, head_dim)
    repeats = num_q_heads // num_kv_heads
    for row in range(batch):
        start, end = int(cu_seqlens_k[row]), int(cu_seqlens_k[row + 1])
        keys = packed_k[start:end].float().repeat_interleave(repeats, dim=1)
        values = packed_v[start:end].float().repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys) * scale
        expected = torch.einsum("hk,khd->hd", scores.softmax(dim=-1), values)
        torch.testing.assert_close(out[row].float(), expected, atol=2e-2, rtol=2e-2)


def test_qsa_flydsl_prefill_needs_the_aiter_api(monkeypatch):
    # An aiter.ops.qsa from before ROCm/aiter#7556 has the op but not its caller API.
    old_qsa = ModuleType("aiter.ops.qsa")
    old_qsa.qsa_sparse_prefill = object()
    monkeypatch.setitem(sys.modules, "aiter", ModuleType("aiter"))
    monkeypatch.setitem(sys.modules, "aiter.ops", ModuleType("aiter.ops"))
    monkeypatch.setitem(sys.modules, "aiter.ops.qsa", old_qsa)
    monkeypatch.setattr(qsa_backend_module, "is_gfx95_supported", lambda: True)
    monkeypatch.setenv("SGLANG_ROCM_QSA_FLYDSL_PREFILL", "1")
    resolver = qsa_backend_module._resolve_flydsl_sparse_prefill
    resolver.cache_clear()
    try:
        assert resolver() is None
    finally:
        resolver.cache_clear()


@pytest.mark.parametrize(
    "query_lens, prefix_lens",
    [((1536,), (0,)), ((1536, 700), (3000, 0)), ((800,), (3000,))],
    ids=["no-prefix", "prefix", "few-rows"],
)
def test_qsa_extend_flydsl_sparse_prefill_matches_reference(
    monkeypatch, query_lens, prefix_lens
):
    if not (is_hip() and torch.cuda.is_available() and is_gfx95_supported()):
        pytest.skip("gfx950-only kernel")
    qsa = pytest.importorskip("aiter.ops.qsa")
    if not hasattr(qsa, "qsa_sparse_prefill_problem"):
        pytest.skip("aiter without ROCm/aiter#7556")

    torch.manual_seed(7556)
    device = torch.device("cuda")
    # Qwen3.8-Flash-Next: 24 query heads, 2 KV heads, d=256, 512 blocks of 4 tokens.
    heads, kv_heads, dim, ratio, token_topk = 24, 2, 256, 4, 2048
    block_topk = token_topk // ratio
    scale = dim**-0.5
    lengths = [n + p for n, p in zip(query_lens, prefix_lens)]
    rows = sum(query_lens)
    # Each request's K/V on random 64-token pages of a BF16 pool (page 0 unused).
    page_counts = [math.ceil(n / 64) for n in lengths]
    pages = torch.randperm(sum(page_counts), device=device, dtype=torch.int32) + 1
    req_to_token = torch.zeros(
        len(lengths) + 1, max(lengths), dtype=torch.int32, device=device
    )
    for r, (n, own) in enumerate(zip(lengths, pages.split(page_counts))):
        slots = own[:, None] * 64 + torch.arange(64, device=device, dtype=torch.int32)
        req_to_token[r + 1, :n] = slots.flatten()[:n]
    pool_k = torch.randn(
        (sum(page_counts) + 1) * 64,
        kv_heads,
        dim,
        device=device,
        dtype=torch.bfloat16,
    )
    pool_v = torch.randn_like(pool_k)
    requests = torch.repeat_interleave(
        torch.arange(len(lengths), device=device),
        torch.tensor(query_lens, device=device),
    )
    positions = torch.cat(
        [p + torch.arange(n, device=device) for n, p in zip(query_lens, prefix_lens)]
    )
    new_slots = req_to_token[requests + 1, positions].long()
    new_k, new_v = pool_k[new_slots], pool_v[new_slots]
    q = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)

    # Random top-512 blocks among each row's complete ones, expanded by SGLang.
    visible_blocks = ((positions + 1) // ratio)[:, None]
    columns = torch.arange(max(lengths) // ratio, device=device)
    scores = torch.rand(rows, columns.numel(), device=device)
    scores = scores.masked_fill(columns >= visible_blocks, -1.0)
    take = min(block_topk, columns.numel())
    blocks = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    blocks[:, :take] = scores.topk(take, dim=1).indices.int()
    blocks[torch.arange(block_topk, device=device) >= visible_blocks] = -1
    indices = expand_qsa_block_indices(
        blocks,
        positions,
        torch.tensor(lengths, device=device)[requests],
        ratio,
        token_topk,
    )

    class Pool:
        qsa_compressed_dtype = torch.bfloat16

        def set_kv_buffer(self, layer, loc, k, v):
            pool_k[loc] = k.view_as(new_k)
            pool_v[loc] = v.view_as(new_v)

        def get_key_buffer(self, layer_id):
            return pool_k

        def get_value_buffer(self, layer_id):
            return pool_v

    backend = qsa_backend_module.QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(Pool())
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    layer = SimpleNamespace(
        tp_q_head_num=heads, head_dim=dim, layer_id=0, scaling=scale
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=None,
        extend_seq_lens_cpu=list(query_lens),
        seq_lens_cpu=lengths,
        extend_seq_lens=torch.tensor(query_lens, dtype=torch.int32, device=device),
        req_pool_indices=torch.arange(1, len(lengths) + 1, device=device),
        out_cache_loc=new_slots,
    )
    returned = []
    op = qsa.qsa_sparse_prefill

    def spy(q, k, v, *args, **kwargs):
        # K/V are the pool itself, not a packed copy.
        for tensor, pool in ((k, pool_k), (v, pool_v)):
            assert tensor.data_ptr() == pool.data_ptr() and tensor.shape == pool.shape
        returned.append(op(q, k, v, *args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(qsa, "qsa_sparse_prefill", spy)

    def extend(flag, save_kv_cache=True):
        monkeypatch.setenv("SGLANG_ROCM_QSA_FLYDSL_PREFILL", flag)
        qsa_backend_module._resolve_flydsl_sparse_prefill.cache_clear()
        # The extend has to store the new K/V before it reads the pool.
        pool_k[new_slots] = pool_v[new_slots] = 0
        try:
            out = backend.forward_extend(
                q.reshape(rows, -1),
                new_k,
                new_v,
                layer,
                batch,
                save_kv_cache=save_kv_cache,
                topk_indices=indices,
            )
        finally:
            qsa_backend_module._resolve_flydsl_sparse_prefill.cache_clear()
        return out.view(rows, heads, dim).float()

    flydsl = extend("1")
    assert len(returned) == 1 and torch.equal(flydsl, returned[0].float())
    triton = extend("0")
    assert len(returned) == 1
    # Prefill graph runs, K/V that are not stored, few rows, short contexts,
    # batch-invariant mode and calls the op refuses keep Triton.
    with prefill_graph_scope(full_graph=False):
        extend("1")
    extend("1", save_kv_cache=False)
    for name, value in (
        ("_FLYDSL_PREFILL_MIN_ROWS", rows + 1),
        ("_FLYDSL_PREFILL_MIN_CONTEXT", max(lengths) + 1),
        ("is_batch_invariant_mode_enabled", lambda: True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(qsa_backend_module, name, value)
            extend("1")
    assert len(returned) == 1
    # The start-up warm-up runs the op on this pool and leaves its K/V alone.
    before = pool_k.clone(), pool_v.clone()
    indexer = SimpleNamespace(
        index_n_heads=8, index_head_dim=128, token_topk=token_topk, compress_ratio=ratio
    )
    prefill, warmed = qsa_backend_module._flydsl_sparse_prefill, []
    with (
        monkeypatch.context() as patch,
        get_parallel().override(attn_cp_size=1),
    ):
        patch.setenv("SGLANG_ROCM_QSA_FLYDSL_PREFILL", "1")
        patch.setattr(
            qsa_backend_module,
            "_flydsl_sparse_prefill",
            lambda *args: warmed.append(prefill(*args)) or warmed[-1],
        )
        for name in (
            "precompile_qsa_mqa_prefill_relative",
            "precompile_sparse_gqa_paged_prefill",
        ):
            patch.setattr(qsa_backend_module, name, lambda *args: None)
        backend.precompile_prefill_kernels(layer, indexer, torch.bfloat16)
    qsa_backend_module._resolve_flydsl_sparse_prefill.cache_clear()
    assert warmed and all(out is not None for out in warmed)
    assert torch.equal(pool_k, before[0]) and torch.equal(pool_v, before[1])
    returned.clear()
    monkeypatch.setattr(qsa, "qsa_sparse_prefill_problem", lambda *a, **kw: "no")
    extend("1")
    assert not returned

    # float32 attention of sampled rows over the tokens their indices select.
    sampled = torch.linspace(0, rows - 1, 64, device=device).long().unique()
    expected = []
    for row in sampled.tolist():
        selected = indices[row][indices[row] >= 0].long()
        kv_slots = req_to_token[requests[row] + 1, selected].long()
        k, v = pool_k[kv_slots].float(), pool_v[kv_slots].float()
        q_row = q[row].float().view(kv_heads, heads // kv_heads, dim)
        p = torch.softmax(torch.einsum("hgd,nhd->hgn", q_row, k) * scale, dim=-1)
        expected.append(torch.einsum("hgn,nhd->hgd", p, v).reshape(heads, dim))
    expected = torch.stack(expected)
    assert (flydsl[sampled] - expected).abs().max() <= 1e-2
    assert (flydsl - triton).abs().max() <= 5e-2


@pytest.mark.parametrize("requests", [1, 7, 16, 32])
@pytest.mark.parametrize("min_scored_len", [0, 512])
@pytest.mark.parametrize("padded_heads", [8, 16])
def test_qsa_gfx950_grouped_verify_scoring_is_bitwise(
    requests, min_scored_len, padded_heads, monkeypatch
):
    """The indexer scores the four verify rows of a request from one key load on
    gfx950; every written logit must equal the per-row kernel's bit for bit."""
    from sglang.srt.layers.attention.qsa import mqa
    from sglang.srt.utils import is_gfx95_supported

    if not (mqa.HAS_TILELANG and is_gfx95_supported()):
        pytest.skip("gfx950 TileLang-only path")
    torch.manual_seed(requests)
    device = torch.device("cuda")
    rows, max_pages, page_size = 4 * requests, 256, 16
    max_model_len = max_pages * page_size
    # Verify rows of a request share its pages and end one token apart.
    lens = torch.randint(1, max_model_len - 3, (requests,))
    # Ensure even a one-request case compares scored rows.
    lens[0] = max(1, min_scored_len - 1)
    lens = (lens.repeat_interleave(4) + torch.arange(4).repeat(requests)).to(
        device, torch.int32
    )
    page_table = torch.randint(0, 1024, (requests, max_pages), dtype=torch.int32)
    page_table = page_table.repeat_interleave(4, dim=0).to(device)
    cache = torch.randn(1024, page_size, 1, 128, device=device).to(torch.bfloat16)
    # The indexer projects 4 heads, zero-padded to the kernel's head alignment.
    q = torch.zeros(rows, padded_heads, 128, device=device, dtype=torch.bfloat16)
    q[:, :4] = torch.randn(rows, 4, 128, device=device).to(torch.bfloat16)

    args = (q, cache, page_table, lens, max_model_len)
    ref = mqa.tilelang_qsa_mqa_decode(*args, min_scored_len=min_scored_len)
    grouped_kernel = mqa._tilelang_qsa_mqa_decode_grouped_kernel
    launches = 0

    def track_grouped_kernel(**kwargs):
        kernel = grouped_kernel(**kwargs)

        def launch(*args):
            nonlocal launches
            kernel(*args)
            launches += 1

        return launch

    monkeypatch.setattr(
        mqa, "_tilelang_qsa_mqa_decode_grouped_kernel", track_grouped_kernel
    )
    out = mqa.tilelang_qsa_mqa_decode(
        *args, min_scored_len=min_scored_len, rows_per_request=4, num_query_heads=4
    )
    assert launches == 1
    for row in range(rows):
        length = int(lens[row])
        if length <= min_scored_len:
            continue
        assert torch.equal(
            out[row, :length].view(torch.int32), ref[row, :length].view(torch.int32)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
