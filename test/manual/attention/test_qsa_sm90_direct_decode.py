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
