"""FlashInfer prims-ts QToken sparse decode for QSA (Qwen4-Exp).

``--qsa-decode-backend prims_ts`` against the QSA Torch
reference: the adapter eagerly and under CUDA-graph replay, and one decode step
through the backend.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_sparse_attention_reference,
)
from sglang.srt.layers.attention.qsa.prims_ts import (
    PRIMS_TS_DEVICE_CAPABILITIES,
    PrimsTSSparseDecode,
    resolve_prims_ts,
)
from sglang.srt.utils import is_cuda, is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEADS, KV_HEADS, DIM, RATIO, PAGE, BLOCK_TOPK, BUDGET = 3, 1, 256, 4, 64, 512, 2048
SCALE = DIM**-0.5
LENGTH = 8192
LENS = [1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 2047, 2048, 2049, 2052, 4096, 8191]
OPT_IN = dict(qsa_decode_backend="prims_ts")

# Hardware only: on an SM100, SM103 or SM107 GPU a missing prims-ts import fails
# these tests instead of skipping them.
needs_sparse = pytest.mark.skipif(
    not (
        is_cuda()
        and is_sm100_supported()
        and torch.cuda.get_device_capability() in PRIMS_TS_DEVICE_CAPABILITIES
    ),
    reason="needs an SM100, SM103 or SM107 GPU",
)


def make_problem(lens, seed, heads=HEADS, kv_heads=KV_HEADS):
    """Page-aligned pool with shuffled physical pages, block ids and queries."""
    torch.manual_seed(seed)
    rows = len(lens)
    pages = -(-LENGTH // PAGE)
    # Physical page 0 is the pool's padding page; requests get pages 1.. shuffled.
    page_table = (
        (torch.randperm(rows * pages, device="cuda") + 1).view(rows, pages).int()
    )
    req_to_token = (
        page_table.long()[:, :, None] * PAGE + torch.arange(PAGE, device="cuda")
    ).view(rows, pages * PAGE)
    slots = (rows * pages + 1) * PAGE
    k_cache = torch.randn(slots, kv_heads, DIM, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn(slots, kv_heads, DIM, device="cuda", dtype=torch.bfloat16)
    seq_lens = torch.tensor(lens, device="cuda", dtype=torch.int32)
    blocks = torch.full((rows, BLOCK_TOPK), -1, device="cuda", dtype=torch.int32)
    for row, n in enumerate(lens):
        chosen = torch.randperm(n // RATIO, device="cuda")[:BLOCK_TOPK]
        blocks[row, : chosen.numel()] = chosen.int()
    q = torch.randn(rows, heads, DIM, device="cuda", dtype=torch.bfloat16)
    return q, k_cache, v_cache, page_table, req_to_token, seq_lens, blocks


def reference(q, k_cache, v_cache, req_to_token, seq_lens, blocks):
    """Expand the blocks as the default path does, then the Torch reference."""
    logical = expand_qsa_block_indices(blocks, seq_lens - 1, seq_lens, RATIO, BUDGET)
    physical = req_to_token.gather(1, logical.clamp_min(0).long())
    physical = torch.where(logical >= 0, physical, torch.full_like(physical, -1))
    return qsa_sparse_attention_reference(q, k_cache, v_cache, physical, SCALE)


def make_sparse(max_context_len, heads=HEADS, kv_heads=KV_HEADS):
    return PrimsTSSparseDecode(
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=DIM,
        page_size=PAGE,
        compress_ratio=RATIO,
        block_topk=BLOCK_TOPK,
        max_context_len=max_context_len,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )


def assert_matches(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@needs_sparse
# LENGTH: the table is already full width and passes through. 4 * LENGTH: it is
# narrower than the planned context and is copied, like an eager batch table.
# (6, 2) is the TP4 per-rank geometry: only with more than one KV head does the
# pool's [slots, Hkv, D] order differ from the kernel's HND view.
@pytest.mark.parametrize(
    "max_context_len,heads,kv_heads",
    [(LENGTH, HEADS, KV_HEADS), (4 * LENGTH, HEADS, KV_HEADS), (LENGTH, 6, 2)],
)
def test_matches_reference(max_context_len, heads, kv_heads):
    q, k, v, page_table, req_to_token, seq_lens, blocks = make_problem(
        LENS, 1, heads, kv_heads
    )
    rows = len(LENS)
    sparse = make_sparse(max_context_len, heads, kv_heads)
    out = sparse.forward(
        q=q.view(rows, -1),
        k_buffer=k,
        v_buffer=v,
        page_table=page_table,
        block_ids=blocks,
        seq_lens=seq_lens,
        sm_scale=SCALE,
        layer_id=0,
        exact_rows=True,
    )
    assert out.shape == (rows, heads * DIM)
    assert_matches(
        out.view(rows, heads, DIM), reference(q, k, v, req_to_token, seq_lens, blocks)
    )


@needs_sparse
def test_eager_batches_pad_to_plan_rows():
    sparse = make_sparse(LENGTH)
    for rows in (20, 18):
        lens = (LENS + [100, 200, 300, 1000])[:rows]
        q, k, v, page_table, req_to_token, seq_lens, blocks = make_problem(lens, rows)
        out = sparse.forward(
            q=q.view(rows, -1),
            k_buffer=k,
            v_buffer=v,
            page_table=page_table,
            block_ids=blocks,
            seq_lens=seq_lens,
            sm_scale=SCALE,
            layer_id=0,
        )
        assert out.shape == (rows, HEADS * DIM)
        assert_matches(
            out.view(rows, HEADS, DIM),
            reference(q, k, v, req_to_token, seq_lens, blocks),
        )
    # Both batches shared one padded plan; the shrunken batch's tail rows went inactive.
    assert len(sparse._plans) == 1


@needs_sparse
def test_cuda_graph_replay_follows_live_inputs():
    rows = len(LENS)
    q, k, v, page_table, req_to_token, seq_lens, blocks = make_problem(LENS, 2)
    sparse = make_sparse(LENGTH)
    inputs = dict(
        q=q.view(rows, -1),
        k_buffer=k,
        v_buffer=v,
        page_table=page_table,
        block_ids=blocks,
        seq_lens=seq_lens,
        sm_scale=SCALE,
        layer_id=0,
        exact_rows=True,
    )
    # The eager run plans, compiles and binds the tensor ABI; capture reuses it.
    sparse.forward(**inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = sparse.forward(**inputs)
    graph.replay()
    torch.cuda.synchronize()
    assert_matches(
        captured.view(rows, HEADS, DIM),
        reference(q, k, v, req_to_token, seq_lens, blocks),
    )
    # The next decode step: new queries, one more token per request, new block ids.
    q.copy_(torch.randn_like(q))
    seq_lens.copy_((seq_lens + 1).clamp_max(LENGTH))
    for row, n in enumerate(seq_lens.tolist()):
        blocks[row] = -1
        chosen = torch.randperm(n // RATIO, device="cuda")[:BLOCK_TOPK]
        blocks[row, : chosen.numel()] = chosen.int()
    graph.replay()
    torch.cuda.synchronize()
    assert_matches(
        captured.view(rows, HEADS, DIM),
        reference(q, k, v, req_to_token, seq_lens, blocks),
    )


@needs_sparse
def test_layers_keep_their_own_kv_eagerly_and_in_one_graph():
    """Each layer's wrapper binds its own K/V while the layers of a batch size
    share one workspace, eagerly and inside one CUDA graph."""
    lens = LENS[:8]
    rows = len(lens)
    q, k0, v0, page_table, req_to_token, seq_lens, blocks = make_problem(lens, 3)
    caches = [(k0, v0), (torch.randn_like(k0), torch.randn_like(v0))]
    outs = [torch.empty_like(q).view(rows, -1) for _ in caches]
    sparse = make_sparse(LENGTH)

    def run_layers():
        for layer_id, (k, v) in enumerate(caches):
            out = sparse.forward(
                q=q.view(rows, -1),
                k_buffer=k,
                v_buffer=v,
                page_table=page_table,
                block_ids=blocks,
                seq_lens=seq_lens,
                sm_scale=SCALE,
                layer_id=layer_id,
                exact_rows=True,
            )
            outs[layer_id].copy_(out)

    def check():
        torch.cuda.synchronize()
        for (k, v), out in zip(caches, outs):
            assert_matches(
                out.view(rows, HEADS, DIM),
                reference(q, k, v, req_to_token, seq_lens, blocks),
            )

    run_layers()
    run_layers()
    check()
    assert set(sparse._plans) == {(rows, 0), (rows, 1)}
    assert len(sparse._workspaces) == 1
    # Both layers in one graph, as a decode graph runs them, then a new step.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_layers()
    q.copy_(torch.randn_like(q))
    graph.replay()
    check()


@needs_sparse
def test_graph_padding_rows_stay_finite():
    """CUDA-graph padding rows carry length 1, request slot 0 and no block ids."""
    lens = LENS[:7] + [1]
    rows = len(lens)
    q, k, v, page_table, req_to_token, seq_lens, blocks = make_problem(lens, 4)
    page_table[-1] = 0
    req_to_token[-1] = torch.arange(req_to_token.shape[1], device="cuda") % PAGE
    blocks[-1] = -1
    sparse = make_sparse(LENGTH)
    out = sparse.forward(
        q=q.view(rows, -1),
        k_buffer=k,
        v_buffer=v,
        page_table=page_table,
        block_ids=blocks,
        seq_lens=seq_lens,
        sm_scale=SCALE,
        layer_id=0,
        exact_rows=True,
    )
    assert torch.isfinite(out).all()
    assert_matches(
        out.view(rows, HEADS, DIM), reference(q, k, v, req_to_token, seq_lens, blocks)
    )


def backend_step(seed, graph_metadata=False, pool_kwargs=None, **server_args):
    """One decode step through ``QwenSparseAttnBackend``.

    The backend's constructor runs over a real BF16 MHA pool under the published
    ``server_args``, and every request appends one token whose K/V is not in the
    pool yet. Returns the backend, the pool, the ``forward_decode`` arguments, the
    block ids and the Torch reference over the pool as the step must leave it.
    """
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_context

    q, k, v, page_table, req_to_token, seq_lens, blocks = make_problem(LENS, seed)
    rows = len(LENS)
    pool = MHATokenToKVPool(
        size=k.shape[0] - PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        head_num=KV_HEADS,
        head_dim=DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
        # Pin the flat layout so SGLANG_USE_HND_KVCACHE cannot change the pool.
        kv_cache_layout="nhd",
        **(pool_kwargs or {}),
    )
    # A post-capture pool is only a reservation until finalize backs it.
    if not pool.post_capture_active:
        pool.get_key_buffer(0).copy_(k)
        pool.get_value_buffer(0).copy_(v)
    runner = SimpleNamespace(
        is_draft_worker=False,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, row_width=LENGTH),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                indexer_n_heads=8,
                indexer_kv_heads=1,
                indexer_head_dim=128,
                indexer_budget=BUDGET,
                indexer_compress_ratio=RATIO,
            )
        ),
    )
    with get_context().override_server_args(**server_args):
        backend = QwenSparseAttnBackend(runner)
    # Eager metadata carries the batch's decode table, CUDA-graph metadata the
    # captured full-width one; the other mode's table is None, as in serving.
    metadata = SimpleNamespace(
        sequence_lengths=seq_lens,
        is_cuda_graph=graph_metadata,
        indexer_metadata=SimpleNamespace(
            graph_compressed_page_table=page_table if graph_metadata else None,
            decode_page_table=None if graph_metadata else page_table,
        ),
    )
    backend._resolve_metadata = lambda forward_batch: metadata
    loc = req_to_token.gather(1, (seq_lens.long() - 1)[:, None]).squeeze(1)
    new_k = torch.randn(rows, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    new_v = torch.randn_like(new_k)
    step = dict(
        q=q.view(rows, -1),
        k=new_k,
        v=new_v,
        layer=SimpleNamespace(
            layer_id=0, tp_q_head_num=HEADS, head_dim=DIM, scaling=SCALE
        ),
        forward_batch=SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.arange(rows, device="cuda", dtype=torch.int32),
            out_cache_loc=loc,
        ),
    )
    k[loc], v[loc] = new_k, new_v
    expected = reference(q, k, v, req_to_token, seq_lens, blocks)
    return backend, pool, step, blocks, expected


@needs_sparse
@pytest.mark.parametrize("graph_metadata", [False, True], ids=["eager", "graph"])
def test_backend_decode_matches_reference(graph_metadata):
    """With the flag published, ``forward_decode`` stores the step's K/V and then
    attends over the pool with prims-ts. Any mismatch falls back to the default
    kernel, which returns the same numbers, so the plan check is what shows that
    prims-ts ran."""
    backend, _, step, blocks, expected = backend_step(5, graph_metadata, **OPT_IN)
    out = backend.forward_decode(**step, topk_indices=blocks)
    sparse = backend._prims_ts
    assert sparse is not None and sparse._plans, "prims-ts did not run"
    assert_matches(out.view(len(LENS), HEADS, DIM), expected)


@needs_sparse
@pytest.mark.parametrize(
    "server_args,width,draft_worker",
    [
        ({}, BLOCK_TOPK, False),
        (OPT_IN, BUDGET + RATIO - 1, False),
        (OPT_IN, BLOCK_TOPK, True),
    ],
    ids=["flag-unset", "expanded-token-ids", "draft-worker"],
)
def test_backend_keeps_default_path(server_args, width, draft_worker):
    """Without the flag, for token ids the indexer already expanded and on a
    speculative draft worker, the hook returns None before it writes to the pool,
    so the default dispatch runs."""
    backend, pool, step, _, _ = backend_step(6, **server_args)
    backend.runner.is_draft_worker = draft_worker
    stored = pool.get_key_buffer(0).clone()
    indices = torch.full((len(LENS), width), -1, device="cuda", dtype=torch.int32)
    assert backend._try_prims_ts_decode(**step, indices=indices) is None
    assert torch.equal(pool.get_key_buffer(0), stored)


@needs_sparse
@pytest.mark.parametrize("mode", ["post-capture", "memory-saver"])
def test_backend_declines_pool_backed_without_zero_fill(mode):
    """The kernel reads the open block's unwritten slots, so a pool whose memory is
    mapped without a fill keeps the default path: post-capture KV sizing, and the
    memory saver, which backs the pool again on resume."""
    post_capture = dict(post_capture_active=True) if mode == "post-capture" else None
    backend, pool, step, blocks, _ = backend_step(7, pool_kwargs=post_capture, **OPT_IN)
    if mode == "memory-saver":
        # The saver's own adapter allocates through an LD_PRELOAD hook that a test
        # process does not have, so only what the backend reads from it is set.
        pool.memory_saver_adapter = SimpleNamespace(enabled=True)
    assert backend._try_prims_ts_decode(**step, indices=blocks) is None
    assert backend._prims_ts is None


@needs_sparse
def test_backend_declines_other_compute_capability(monkeypatch):
    """prims-ts compiles for compute capability 10.0, 10.3 and 10.7 only, so any
    other major-10 device keeps the default path before the step writes to the
    pool, instead of raising while FlashInfer plans."""
    backend, pool, step, blocks, _ = backend_step(8, **OPT_IN)
    stored = pool.get_key_buffer(0).clone()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 1))
    resolve_prims_ts.cache_clear()
    try:
        assert backend._try_prims_ts_decode(**step, indices=blocks) is None
    finally:
        resolve_prims_ts.cache_clear()
    assert backend._prims_ts is None
    assert torch.equal(pool.get_key_buffer(0), stored)


@needs_sparse
def test_backend_declines_quantized_pool_before_reading_it(monkeypatch):
    """A quantized pool, such as the FP4 cache Qwen4 uses by default on Blackwell,
    keeps the default path, and the hook declines before it reads K or V: on such a
    pool ``key()`` and ``value()`` dequantize the whole layer."""
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        FP4E4M3Block16KVCacheMethod,
    )

    fp4 = dict(quant_method=FP4E4M3Block16KVCacheMethod())
    backend, pool, step, blocks, _ = backend_step(9, pool_kwargs=fp4, **OPT_IN)

    def dequantize(*args, **kwargs):
        raise AssertionError("the hook dequantized the pool")

    monkeypatch.setattr(pool.quant_method, "dequantize_kv_tensor", dequantize)
    assert backend._try_prims_ts_decode(**step, indices=blocks) is None
    assert backend._prims_ts_resolved and backend._prims_ts is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
