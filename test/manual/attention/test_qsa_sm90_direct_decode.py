from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_sm90_direct_decode_replay():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    from sglang.srt.layers.attention.qsa.sm90_direct_decode import scratch, skip

    torch.manual_seed(414)
    b, width = 128, 2051
    q = torch.randn((b, 3, 256), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((4096, 1, 256), device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    req = torch.arange(b, device="cuda", dtype=torch.int32)
    mapping = torch.randperm(4096, device="cuda", dtype=torch.int32).expand(b, -1)
    ix = torch.empty((b, width), device="cuda", dtype=torch.int32)
    lens = torch.empty_like(req)
    col = torch.arange(width, device="cuda", dtype=torch.int32)
    buf = scratch(q, width, (64, 1, 2))
    lens.fill_(2049)
    ix.copy_(torch.where(col < 2049, col, -1).expand_as(ix))
    for _ in range(3):
        skip(q, k, v, mapping, req, ix, lens, buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = skip(q, k, v, mapping, req, ix, lens, buf)
    for lengths in ([2049] * b, [65, 2049] * (b // 2), [1, 64, 65, 129] * (b // 4)):
        lens.copy_(torch.tensor(lengths, dtype=lens.dtype, device=q.device))
        ix.copy_(torch.where(col < lens[:, None], col, -1))
        buf[0].fill_(float("nan"))
        graph.replay()
        for i, n in enumerate(lengths):
            slots = mapping[i, :n].long()
            probs = torch.softmax(q[i].float() @ k[slots, 0].float().T / 16, dim=-1)
            torch.testing.assert_close(
                y[i].float(), probs @ v[slots, 0].float(), atol=0.015, rtol=0.02
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_workspace_lifetime_across_eager_and_graph_decode(monkeypatch):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setenv("SGLANG_ENABLE_QSA_SM90_DIRECT_DECODE", "1")
    backend = QwenSparseAttnBackend()
    n, width = 256, 2051
    q = torch.zeros((n, 3, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q[:1, :1])
    v = torch.ones_like(k)
    kv = SimpleNamespace(key=lambda: k, value=lambda: v)
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: kv)
    )
    backend.req_to_token = torch.zeros((n, 1), device=q.device, dtype=torch.int32)
    req = torch.arange(n, device=q.device, dtype=torch.int32)
    lens = torch.ones_like(req)
    idx = torch.full((n, width), -1, device=q.device, dtype=torch.int32)
    idx[:, 0] = 0
    layer = SimpleNamespace(layer_id=0, scaling=0.0625)

    def forward(b, graph_bucket):
        backend.forward_metadata = SimpleNamespace(
            sequence_lengths=lens[:b],
            row_req_pool_indices=req[:b],
            is_cuda_graph=graph_bucket,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, spec_info=None)
        return backend._forward_paged_attention(q[:b], layer, batch, idx[:b])

    graphs = []
    for b in (16, 64, 128):
        forward(b, True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = forward(b, True)
        graphs.append((g, out))

    cache = backend._sm90_direct_scratch
    assert len(cache) == 3
    pointers = {key: tuple(t.data_ptr() for t in buf) for key, buf in cache.items()}
    for b in range(1, n + 1):
        forward(b, False)
        assert len(cache) == 3
    assert pointers == {
        key: tuple(t.data_ptr() for t in buf) for key, buf in cache.items()
    }

    # Eager decode at a captured size must not alias the graph's live output.
    eager_out = forward(16, False)
    assert eager_out.data_ptr() != graphs[0][1].data_ptr()
    _, ns, capacity, p, s = backend._sm90_eager_partials
    assert (ns, capacity) == (33, n)
    assert p.shape == (n, 3, ns, 256) and s.shape == (n, 3, ns, 2)
    # A second eager call must not overwrite the still-live first result.
    v.fill_(3)
    second = forward(16, False)
    torch.testing.assert_close(second, torch.full_like(second, 3), atol=0, rtol=0)
    torch.testing.assert_close(eager_out, torch.ones_like(eager_out), atol=0, rtol=0)
    # Never reuse partials across unsynchronized streams or different split widths.
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        # Same shape and width: the stream alone must invalidate this entry.
        foreign = forward(16, False)
        owner, ns, capacity, other_p, _ = backend._sm90_eager_partials
        assert owner == (q.device, other.cuda_stream) and (ns, capacity) == (33, 16)
        assert other_p.data_ptr() != p.data_ptr()
        idx = idx[:, :64].contiguous()
        narrow = forward(16, False)
        owner, ns, capacity, new_p, _ = backend._sm90_eager_partials
        assert owner == (q.device, other.cuda_stream) and (ns, capacity) == (1, 16)
        assert new_p.data_ptr() != other_p.data_ptr()
    torch.cuda.current_stream().wait_stream(other)
    for result in (foreign, narrow):
        torch.testing.assert_close(result, torch.full_like(result, 3), atol=0, rtol=0)
    # Change the value after capture: stale outputs from warmup cannot pass.
    v.fill_(2)
    for g, out in graphs:
        g.replay()
        torch.testing.assert_close(out, torch.full_like(out, 2), atol=0, rtol=0)
